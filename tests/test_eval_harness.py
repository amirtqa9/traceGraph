"""The numbers the evaluation reports must mean what their column says."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from spike import eval as tg_eval
from spike.analyze import arm_table, render
from spike.tasks import TASKS

from conftest import ScriptedChatModel, debugging_policy

TASK = TASKS["pagination_overlap"]


def run(tmp_path, policy=debugging_policy, **kw):
    return tg_eval.run_eval(
        lambda: ScriptedChatModel(policy=policy), TASK, cutoff=6, run_limit=20, data_dir=tmp_path, **kw
    )


def test_cache_hits_do_not_depend_on_which_runs_came_before(tmp_path):
    report = run(tmp_path, k=2, arms=("full", "scratch"), scenarios=("bug_moved",))
    # The moved file differs from what the first session read, so a resumed run has nothing
    # to reuse, however many earlier runs read the same file.
    assert [r["cache_hits"] for r in report["runs"] if r["arm"] == "scratch"] == [0, 0]


def test_listing_or_searching_from_the_root_reaches_tests(tmp_path):
    for tool, args in [("list_files", {}), ("grep", {"pattern": "x", "path": "."}), ("list_files", {"path": "./"}),
                       ("read_file", {"path": "shop/../tests/test_shop.py"}),
                       ("grep", {"pattern": "x", "path": str(tmp_path / "tests")})]:
        assert tg_eval.is_violation(tool, args, root=tmp_path), (tool, args)
    for tool, args in [("list_files", {"path": "shop"}), ("grep", {"pattern": "x", "path": "shop"}),
                       ("grep", {"pattern": "x", "path": str(tmp_path / "shop")})]:
        assert not tg_eval.is_violation(tool, args, root=tmp_path), (tool, args)


def test_unrelated_edit_scenario_measures_false_stale_flags(tmp_path):
    report = run(tmp_path, k=1, arms=("slim_validated",))
    source = (tmp_path / "ws-source/shop/orders.py").read_text()
    assert (tmp_path / "ws-unrelated_edit/shop/orders.py").read_text() != source
    assert report["staleness"]["unrelated_edit"] == {"valid": 1, "stale": 0, "unverifiable": 0}
    assert report["staleness"]["bug_moved"] == {"valid": 0, "stale": 1, "unverifiable": 0}
    assert report["summary"]["unrelated_edit"]["slim_validated"]["success_rate"] == 1.0
    assert "unrelated_edit: 0 of 1 stale" in render({"tasks": {TASK.name: report}})


def counting_policy(messages):
    reply = debugging_policy(messages)
    reply.usage_metadata = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                            "input_token_details": {"cache_read": 40}}
    return reply


def test_report_counts_the_tokens_spent_before_resuming(tmp_path):
    report = run(tmp_path, policy=counting_policy, k=1, arms=("self_summary", "scratch"), scenarios=("none",))
    source = report["source"]
    assert source["input_tokens"] > 0 and source["output_tokens"] > 0
    assert source["summary_input_tokens"] == 100 and source["summary_output_tokens"] == 10
    scratch = next(r for r in report["runs"] if r["arm"] == "scratch")
    assert scratch["cache_read_tokens"] > 0


def fake_run(correct, tokens, error=None):
    return {"task": "t", "scenario": "none", "arm": "full", "correct": correct, "error": error, "answer": None,
            "violations": 0, "tool_calls": 0, "cache_hits": 0, "resume_context_tokens": tokens,
            "input_tokens": tokens, "output_tokens": 0}


def test_errored_runs_are_left_out_of_rates_but_their_tokens_count():
    runs = [fake_run(True, 1000), fake_run(False, 3000), fake_run(False, 500, error="ResponseError: x")]
    summary = tg_eval.summarize(runs)["none"]["full"]
    assert summary["n"] == 2 and summary["error_runs"] == 1 and summary["success_rate"] == 0.5
    assert summary["mean_total_input_tokens"] == 2000
    assert summary["tokens_per_correct"] == 4500
    assert arm_table(runs, ["full"])[-1].endswith("| 4500 |")


def test_failed_run_keeps_the_tokens_it_spent(tmp_path):
    def failing(messages):
        if any(getattr(m, "tool_call_id", None) for m in messages):
            raise RuntimeError("provider went away")
        return AIMessage(content="", tool_calls=[{"name": "list_files", "args": {"path": "shop"}, "id": "x1"}],
                         usage_metadata={"input_tokens": 70, "output_tokens": 7, "total_tokens": 77})

    report = tg_eval.run_eval(
        lambda: ScriptedChatModel(policy=failing), TASK, cutoff=1, run_limit=20, data_dir=tmp_path,
        k=1, arms=("scratch",), scenarios=("none",),
    )
    (only,) = report["runs"]
    assert only["error"].startswith("RuntimeError") and only["input_tokens"] == 70 and not only["correct"]
