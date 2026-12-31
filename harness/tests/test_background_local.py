"""AHP-1834 — background calls in a pulled agent's local run.

As on Soleon: every configured subagent, workflow, spawn_worker and
integration helper call answers at once with an id, the agent keeps working,
and the finished result reaches it (locally: on its next tool result); it can
wait for, stop, or start any other tool in the background; its SubagentStop
hook holds the answer while a call is open; nothing outlives the server.
"""
from __future__ import annotations

import io
import json
import sys
import threading
import time

from _local_emulation_fixtures import BIN, SLUG

sys.path.insert(0, str(BIN))
import soleon_agent_tools_mcp as shim  # noqa: E402
import soleon_background as bgm  # noqa: E402

DELEGATES = {
    "subagent_research": {"kind": "subagent", "name": "Researcher", "offered": True,
                          "description": "Researcher.", "system": "Search the web.", "model": "sonnet",
                          "external": []},
}

RESULT = json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "3 checked sources"})


class _Proc:
    """A headless helper run that finishes when released (or is killed)."""

    def __init__(self, gate, started):
        self.gate, self.killed, self.returncode = gate, False, None
        started.append(self)

    def wait(self, timeout=None):
        deadline = time.monotonic() + (timeout or 30)
        while not self.gate.is_set() and not self.killed and time.monotonic() < deadline:
            time.sleep(0.01)
        self.returncode = -9 if self.killed else 0
        return self.returncode

    @property
    def stdout(self):
        self.wait()
        if not self.killed:
            yield RESULT + "\n"

    @property
    def stderr(self):
        return io.StringIO("")

    def communicate(self, timeout=None):
        self.wait(timeout)
        return ("" if self.killed else RESULT), ""

    def kill(self):
        self.killed = True


def _server(tmp_path, *, gate=None, started=None, tools=(), grace_s=0.2):
    (tmp_path / "config.json").write_text(json.dumps({"loop": {"tokenBudgetEnabled": False}}))
    (tmp_path / "delegates.json").write_text(json.dumps({"schemaVersion": 1, "delegates": DELEGATES}))
    gate = gate or threading.Event()
    started = [] if started is None else started
    runner = shim.LocalDelegateRunner(
        delegates=shim.load_delegates(str(tmp_path)), slug=SLUG, tools_path=str(tmp_path / "tools.json"),
        server_url="https://mcp-dev.oppizi.com/mcp", model="sonnet", binary="/opt/claude",
        popen=lambda cmd, **kw: _Proc(gate, started))
    background = bgm.BackgroundCalls(str(tmp_path), grace_s=grace_s)
    server = shim.AgentToolsServer(SLUG, list(tools), client=None, delegate_runner=runner,
                                   delegate_ids=["subagent_research"], background=background,
                                   agent_dir=str(tmp_path))
    return server, background, gate, started


def _text(out):
    return "\n".join(p.get("text", "") for p in out.get("content") or [])


def _until(cond, timeout=5):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.01)
    return cond()


def test_a_helper_answers_at_once_and_its_result_rides_on_the_next_tool_call(tmp_path):
    server, bg, gate, started = _server(tmp_path)
    out = server.call("subagent_research", {"task": "find sources"})
    # The platform loop's own words (maverick/agent/background.py started_text).
    assert _text(out) == ("Started in the background as bg_1. Carry on with other work. Its result will arrive "
                          "by itself after it finishes, added to the result of your next tool call. Call wait_for_background "
                          "only when you have nothing else to do, or stop_background if you no longer need it.")
    assert _until(lambda: len(started) == 1)
    # The agent keeps working: another call answers while the helper runs.
    busy = server.call(bgm.WAIT_TOOL, {"timeout_s": 0.05})
    assert "Still running after" in _text(busy) and "3 checked sources" not in _text(busy)
    gate.set()
    assert _until(lambda: bg._calls["bg_1"].done)
    after = server.call(bgm.WAIT_TOOL, {})
    assert _text(after).startswith("Finished: bg_1. Each result follows below.")
    # The result is under the same line the platform puts before it.
    assert "[Background call bg_1 (subagent_research) finished. Its result:]" in _text(after)
    assert "3 checked sources" in _text(after)
    bg.close()


def test_wait_returns_the_result_when_the_call_finishes(tmp_path):
    server, bg, gate, _ = _server(tmp_path)
    server.call("subagent_research", {"task": "x"})
    threading.Timer(0.1, gate.set).start()
    out = server.call(bgm.WAIT_TOOL, {"ids": ["bg_1"]})
    assert "Finished" in _text(out) and "3 checked sources" in _text(out)
    bg.close()


def test_two_waits_made_together_both_end_when_the_call_finishes(tmp_path):
    # As on the platform. The first one's answer took the result, and the second sat its whole five minutes.
    background, gate, answers = bgm.BackgroundCalls(str(tmp_path)), threading.Event(), []
    background.start("t", lambda: (gate.wait(5), {"content": [{"type": "text", "text": "ok"}]})[1])

    def one_wait():
        answers.append(background.wait(timeout_s=20))
        background.take_finished()

    waits = [threading.Thread(target=one_wait) for _ in range(2)]
    for w in waits:
        w.start()
    time.sleep(0.1)
    gate.set()
    for w in waits:
        w.join(8)
    assert len(answers) == 2 and all(a.startswith("Finished") for a in answers)
    assert background.wait(timeout_s=20) == "No background calls are running."


def test_cancel_ends_the_helper_process_and_nothing_comes_back(tmp_path):
    server, bg, gate, started = _server(tmp_path)
    server.call("subagent_research", {"task": "x"})
    assert _until(lambda: len(started) == 1)
    out = server.call(bgm.STOP_TOOL, {"id": "bg_1", "mode": "cancel"})
    assert "is cancelled" in _text(out) and started[0].killed
    assert _until(lambda: bg._calls["bg_1"].done)
    assert "3 checked sources" not in _text(server.call(bgm.WAIT_TOOL, {}))
    bg.close()


def test_interrupt_gives_a_helper_its_grace_then_reports_it_had_nothing(tmp_path):
    """The platform asks a helper to wrap up and waits up to 30 s; a headless run cannot be asked, so it gets
    the same time to finish by itself, and is then ended with the platform's answer for a helper that had
    nothing to hand over."""
    server, bg, gate, started = _server(tmp_path)
    server.call("subagent_research", {"task": "x"})
    assert _until(lambda: len(started) == 1)
    out = server.call(bgm.STOP_TOOL, {"id": "bg_1", "mode": "interrupt"})
    assert started[0].killed
    # What it had follows at once, on this very answer (the step's delivery).
    assert _text(out).startswith(
        "bg_1 (subagent_research) is stopped. What it had so far follows below.")
    assert "[subagent_research was stopped and had nothing to report]" in _text(out)
    bg.close()


def test_interrupt_keeps_what_a_helper_finishing_within_its_grace_returns(tmp_path):
    server, bg, gate, started = _server(tmp_path, grace_s=5)
    server.call("subagent_research", {"task": "x"})
    assert _until(lambda: len(started) == 1)
    threading.Timer(0.1, gate.set).start()
    out = server.call(bgm.STOP_TOOL, {"id": "bg_1", "mode": "interrupt"})
    assert not started[0].killed and "is stopped" in _text(out)
    assert "3 checked sources" in _text(out) and "nothing to report" not in _text(out)
    bg.close()


def test_the_background_tools_carry_the_platforms_definitions():
    """maverick/agent/background.py, word for word (a pull's agentTools carries the same)."""
    by = {t["name"]: t for t in bgm.TOOLS}
    assert by[bgm.WAIT_TOOL]["description"].endswith(
        "It waits at most 5 minutes, and returns early if the person sends a new message. Each finished "
        "call's result follows in this call's answer.")
    assert "(it gets 30 seconds); any other tool is simply ended." in by[bgm.STOP_TOOL]["description"]
    assert "the result arrives by itself after it finishes" in by[bgm.RUN_TOOL]["description"]
    assert by[bgm.RUN_TOOL]["inputSchema"]["properties"]["tool"]["description"] == \
        "The tool's name, exactly as you would call it."


def test_a_copy_of_the_delivered_entry_is_an_ordinary_wait(tmp_path):
    """The platform shows a finished call as a wait for its id, so a copy of that entry is a wait the agent
    may make, never an error (maverick/agent/background.py delivery_call)."""
    server, bg, gate, _ = _server(tmp_path)
    server.call("subagent_research", {"task": "x"})
    gate.set()
    assert _until(lambda: bg._calls["bg_1"].done)
    first = server.call(bgm.WAIT_TOOL, {"ids": ["bg_1"]})
    assert "3 checked sources" in _text(first)
    copy = server.call(bgm.WAIT_TOOL, {"ids": ["bg_1"]})
    assert not copy.get("isError") and _text(copy) == "Finished; the results were already given to you."
    bg.close()


def test_at_most_eight_run_at_once(tmp_path):
    server, bg, gate, started = _server(tmp_path)
    for i in range(9):
        assert "Started in the background" in _text(server.call("subagent_research", {"task": str(i)}))
    assert _until(lambda: len(started) == 8)
    time.sleep(0.1)
    assert len(started) == 8  # the ninth waits for a place
    gate.set()
    assert _until(lambda: len(started) == 9)
    bg.close()


def test_run_in_background_refuses_an_unknown_tool(tmp_path):
    server, bg, _, _ = _server(tmp_path)
    out = server.call(bgm.RUN_TOOL, {"tool": "delete_everything", "arguments": {}})
    assert out.get("isError") and "is not one of your tools" in _text(out)
    bg.close()


def test_run_in_background_takes_the_prefixed_name_claude_code_calls_the_tool_by(tmp_path):
    """The routing section tells the agent this server's tools are `mcp__soleon-agent-tools__<name>`, and
    run_in_background's own description says "exactly as you would call it". Refusing the prefixed name made
    the agent write its first background build out twice (flyer-builder r42/r43, 2026-11-25)."""
    code_tool = {"name": "write_and_run_code", "description": "Run code.", "kind": "external",
                 "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}}}
    server, bg, _, _ = _server(tmp_path, tools=[code_tool])
    ran = []
    server._call = lambda n, a: (ran.append((n, a)), {"content": [{"type": "text", "text": "built"}]})[1]
    out = server.call(bgm.RUN_TOOL, {"tool": "mcp__soleon-agent-tools__write_and_run_code",
                                     "arguments": {"code": "print(1)"}})
    assert not out.get("isError") and _text(out).startswith("Started in the background as bg_1")
    assert _until(lambda: bg._calls["bg_1"].done)
    assert ran == [("write_and_run_code", {"code": "print(1)"})]
    # Another server's prefix is not this server's tool.
    other = server.call(bgm.RUN_TOOL, {"tool": "mcp__soleon-workspace__read_file", "arguments": {}})
    assert other.get("isError") and "is not one of your tools" in _text(other)
    bg.close()


def test_the_open_calls_are_written_for_the_stop_hook_and_removed_on_close(tmp_path):
    server, bg, gate, _ = _server(tmp_path)
    server.call("subagent_research", {"task": "x"})
    state = json.loads((tmp_path / bgm.OPEN_FILE).read_text())
    assert [c["id"] for c in state["open"]] == ["bg_1"]
    bg.close()
    assert not (tmp_path / bgm.OPEN_FILE).exists()


def test_the_stop_hook_holds_the_answer_twice_then_asks_for_a_cancel(tmp_path):
    (tmp_path / bgm.OPEN_FILE).write_text(json.dumps({"open": [{"id": "bg_1", "name": "subagent_research",
                                                                 "done": False, "seconds": 12}]}))
    first = bgm.hold_answer(tmp_path)
    assert first and first.startswith("[Background calls] Your answer was NOT sent: ")
    assert "bg_1 (subagent_research, running for 12 s)" in first
    assert bgm.hold_answer(tmp_path)
    assert bgm.hold_answer(tmp_path) is None
    assert (tmp_path / bgm.CANCEL_FILE).exists()
    assert bgm.hold_answer(tmp_path / "nothing-here") is None


def test_the_cancel_request_from_the_hook_cancels_every_call(tmp_path):
    server, bg, gate, started = _server(tmp_path)
    server.call("subagent_research", {"task": "x"})
    assert _until(lambda: len(started) == 1)
    (tmp_path / bgm.CANCEL_FILE).write_text("cancel")
    assert _until(lambda: started[0].killed, timeout=5)
    bg.close()


def test_the_subagent_stop_hook_blocks_while_a_call_is_open(tmp_path, monkeypatch, capsys):
    import soleon_turn_hooks as hooks
    agent_dir = tmp_path / ".soleon" / "agents" / SLUG
    agent_dir.mkdir(parents=True)
    (agent_dir / bgm.OPEN_FILE).write_text(json.dumps({"open": [{"id": "bg_1", "name": "x", "done": True,
                                                                  "seconds": 3}]}))
    monkeypatch.setattr(hooks, "agent_dir_of", lambda hook: agent_dir)
    assert hooks.stop({"agent_type": SLUG}) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "block" and "bg_1 (x, finished)" in out["reason"]


def test_a_helpers_own_server_has_no_background_calls(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    server = shim.AgentToolsServer(SLUG, [], client=None, agent_dir=str(tmp_path))
    assert not any(t["name"] in bgm.TOOL_NAMES for t in server.published)
