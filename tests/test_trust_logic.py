"""What a finding may rest on, and what the resume brief says about it."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from spike.agent import build_agent, components
from tracegraph.cas import BlobStore
from tracegraph.events import PENDING, ActionEvent, EventLog
from tracegraph.findings import FindingsLedger
from tracegraph.resources import FilesystemAdapter, ResourceRegistry
from tracegraph.resume import slim_brief, strip_reasoning
from tracegraph.tasks import TaskRegistry, TaskSpec
from tracegraph.validator import Validator

from conftest import ScriptedChatModel, call


class Workspace:
    """A one-file project with hand-written tool events, so each case controls their order."""

    def __init__(self, tmp_path):
        store = InMemoryStore()
        self.root = tmp_path / "ws"
        self.root.mkdir()
        self.blobs = BlobStore(tmp_path / "blobs")
        self.events = EventLog(store, "p")
        self.ledger = FindingsLedger(store, "p", self.events)
        self.tasks = TaskRegistry(store, "p")
        self.tasks.pin(TaskSpec("t1", "fix the bug"))
        self.registry = ResourceRegistry(FilesystemAdapter(self.root))
        self.validator = Validator(self.registry)
        self.clock = 0

    def save(self, text):
        (self.root / "a.py").write_text(text)

    def event(self, kind="read", status="success"):
        """Record a read or write of a.py as it is on disk now."""
        self.clock += 1
        state = self.registry.snapshot(["fs:a.py"])
        event = ActionEvent(
            event_id=f"ev_{self.clock:012d}", project_id="p", thread_id="t1", checkpoint_id=None, step=self.clock,
            tool_call_id=str(self.clock), tool=f"{kind}_file", kind=kind, args={"path": "a.py"},
            output_ref=self.blobs.put(b""), status=status, recorded_at=self.clock,
            read_set=state if kind == "read" else {}, write_set=state if kind == "write" else {},
        )
        self.events.put(event)
        return event.event_id

    def finding(self, text, cited, kind="fact", supersedes=None):
        return self.ledger.add(thread_id="t1", text=text, kind=kind, method="m", cited=cited, supersedes=supersedes)

    def status(self, finding):
        return self.validator.finding(finding).status

    def brief(self):
        return slim_brief(self.tasks, self.ledger, "t1", validator=self.validator, events=self.events)


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path)
    w.save("v1")
    return w


def test_unsourced_finding_cannot_replace_a_sourced_one(ws):
    good = ws.finding("the bug is in f", [ws.event()])
    ws.finding("actually it is in g", [], supersedes=good.finding_id)
    assert "the bug is in f" in ws.brief()


def test_sourced_finding_still_replaces(ws):
    old = ws.finding("the bug is in f", [ws.event()])
    ws.finding("actually it is in g", [ws.event()], supersedes=old.finding_id)
    brief = ws.brief()
    assert "actually it is in g" in brief and "the bug is in f" not in brief


def test_stale_todo_is_flagged(ws):
    ws.finding("change f", [ws.event()], kind="todo")
    ws.save("v2")
    todos = ws.brief().split("## Open TODOs")[1].split("## Startup")[0]
    assert "STALE" in todos and "changed since: a.py" in todos


@pytest.mark.parametrize("status", ["error", PENDING])
def test_failed_or_unfinished_call_is_not_evidence(ws, status):
    event_id = ws.event(status=status)
    finding = ws.finding("f is fine", [event_id])
    assert not finding.sourced and finding.rejected_sources == (event_id,)


def test_citing_an_unsourced_finding_is_not_evidence(ws):
    empty = ws.finding("f is fine", [])
    assert not ws.finding("so the bug is elsewhere", [empty.finding_id]).sourced


def test_finding_about_a_write_is_checked_against_the_written_file(ws):
    before = ws.event()
    ws.save("v2")
    wrote = ws.event(kind="write")
    fixed = ws.finding("fixed f", [before, wrote])
    only_write = ws.finding("wrote the fix", [wrote])
    assert ws.status(fixed) == ws.status(only_write) == "valid"
    assert ws.validator.event(ws.events.get(wrote)).status == "valid"
    ws.save("v3")
    assert ws.status(fixed) == ws.status(only_write) == "stale"


def test_read_made_before_a_write_goes_stale(ws):
    bug = ws.finding("f has an off-by-one", [ws.event()])
    ws.save("v2")
    ws.event(kind="write")
    assert ws.status(bug) == "stale"


def test_a_newer_read_does_not_refresh_an_older_one(ws):
    old = ws.event()
    ws.save("v2")  # changed by someone else: no write event
    new = ws.event()
    assert ws.status(ws.finding("cites both reads", [old, new])) == "stale"
    assert ws.status(ws.finding("cites the new read", [new])) == "valid"


@pytest.mark.parametrize("order", [1, -1])
def test_finding_built_on_a_stale_finding_stays_stale_in_any_citation_order(ws, order):
    base = ws.finding("based on v1", [ws.event()])
    ws.save("v2")
    derived = ws.finding("builds on it", [base.finding_id, ws.event()][::order])
    assert ws.status(derived) == "stale"


def test_call_to_a_nonexistent_tool_is_not_a_side_effect(tmp_path):
    store = InMemoryStore()
    tg = components(store, project_id="p", data_dir=tmp_path / "data")
    (tmp_path / "ws").mkdir()
    steps = iter([call("repo_browser.open_file", path="a.py"), AIMessage("done")])
    agent = build_agent(ScriptedChatModel(policy=lambda m: next(steps)), tmp_path / "ws", tg,
                        checkpointer=InMemorySaver(), store=store)
    tg.tasks.pin(TaskSpec("t1", "look around"))
    agent.invoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t1"}})

    (event,) = tg.events.for_thread("t1")  # still on record as a failed attempt
    assert event.status == "error" and event.kind == "read"
    assert "Side effects" not in slim_brief(tg.tasks, tg.ledger, "t1", events=tg.events)


def test_strip_reasoning_drops_reasoning_kept_outside_the_content():
    # Where langchain-ollama puts it, and from where it sends it back to the model.
    message = AIMessage("hi", additional_kwargs={"reasoning_content": "secret plan", "other": 1})
    (stripped,) = strip_reasoning([message])
    assert stripped.additional_kwargs == {"other": 1} and stripped.content == "hi"
    assert message.additional_kwargs["reasoning_content"] == "secret plan"  # original untouched
