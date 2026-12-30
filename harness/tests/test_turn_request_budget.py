"""A local turn carries what a Soleon turn has (2026-12-12, flyer-builder on Pluto):

* fix 6 — results as long as Soleon's own read (128,000 characters) pass whole: every tool the agent's
  servers list raises Claude Code's limit for its own results (`_meta["anthropic/maxResultSizeChars"]`);
* fix 7 — the turn's working budget is Soleon's own for the request when the turn start answers it;
* fix 8 — every platform tool call sends the person's request (`request`), where the server takes it.
"""
from __future__ import annotations

import json
import sys
import threading
import time

import pytest

from _local_emulation_fixtures import BIN, SLUG, TOOLS

sys.path.insert(0, str(BIN))
import soleon_agent_tools_mcp as shim  # noqa: E402
import soleon_message_budget as budget  # noqa: E402
import soleon_turn_hooks as hooks  # noqa: E402
import soleon_workspace_mcp as ws_mod  # noqa: E402

TAKES_REQUEST = {"type": "object", "properties": {"slug": {}, "request": {"type": "string"}}}
PLAIN = {"type": "object", "properties": {"slug": {}}}


# --- fix 6: result size --------------------------------------------------------------------------------------

def test_pages_are_as_long_as_soleons_own_read():
    assert shim.RESULT_PAGE_CHARS == 128_000 and ws_mod._READ_MAX_CHARS == 128_000
    assert shim.RESULT_META_CHARS >= shim.RESULT_PAGE_CHARS + 10_000  # a page and its notes pass whole
    assert shim.RESULT_META_CHARS <= 500_000  # Claude Code's own ceiling for the annotation


def test_every_tool_the_agents_server_lists_raises_claude_codes_limit():
    server = shim.AgentToolsServer(SLUG, TOOLS, client=_Client(), include_members=True)
    listed = server.listed()
    assert listed and all(t["_meta"][shim.RESULT_SIZE_META_KEY] == shim.RESULT_META_CHARS for t in listed)
    assert shim.RESULT_SIZE_META_KEY == "anthropic/maxResultSizeChars"


def test_every_tool_the_workspace_server_lists_raises_claude_codes_limit(tmp_path):
    ws = ws_mod.Workspace(str(tmp_path))
    listed = ws_mod.handle_message(ws, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert listed and all(t["_meta"]["anthropic/maxResultSizeChars"] == ws_mod.RESULT_META_CHARS for t in listed)


def test_a_32k_skill_file_is_read_in_one_part(tmp_path):
    """flyer-builder's 6-build.md (32,407 bytes) took two reads locally and one on Soleon."""
    (tmp_path / "6-build.md").write_text("".join("line {} of the build skill\n".format(i) for i in range(1300)),
                                         encoding="utf-8")
    ws = ws_mod.Workspace(str(tmp_path))
    text = ws_mod.call_tool(ws, "read_file", {"path": "6-build.md"})["content"][0]["text"]
    assert "Use offset=" not in text and "line 1299 of the build skill" in text


# --- fix 7: the turn's working budget --------------------------------------------------------------------------

@pytest.mark.parametrize("result, want", [
    ({"budget": {"perMessageBudget": 2_200_000, "complexity": "complex", "complexityFraction": 0.75,
                 "workingBudget": 990_000}}, 990_000),
    ({"workingBudget": 500_000}, 500_000),
    ({"note": None, "turnControlsNote": "x"}, None),  # today's answer: no budget, so none is used
    ({"budget": {"workingBudget": 0}}, None),
])
def test_the_turn_budget_comes_only_from_the_turn_starts_answer(result, want):
    assert hooks.turn_budget(result) == want


def _agent(tmp_path, budget_value=2_200_000, ceiling="thorough"):
    agent = tmp_path / ".soleon" / "agents" / SLUG
    agent.mkdir(parents=True)
    (agent / "config.json").write_text(json.dumps({"loop": {"tokenBudget": budget_value,
                                                            "effort": {"default": "balanced", "ceiling": ceiling}}}),
                                       encoding="utf-8")
    (agent / "pull.json").write_text(json.dumps({"slug": SLUG, "serverUrl": "https://x/mcp"}), encoding="utf-8")
    return agent


def test_the_message_budget_is_the_turns_working_budget_when_soleon_gave_it(tmp_path):
    agent = _agent(tmp_path)
    assert budget.budget_of(agent) == 2_200_000  # the most a Soleon turn of this agent may spend
    (agent / budget.TURN_FILE_NAME).write_text(json.dumps({"turn": "t1", "workingBudget": 990_000}),
                                               encoding="utf-8")
    assert budget.budget_of(agent) == 990_000
    # A budget that is off stays off.
    (agent / "config.json").write_text(json.dumps({"loop": {"tokenBudgetEnabled": False}}), encoding="utf-8")
    assert budget.budget_of(agent) == 0


def _start_hook(tmp_path, monkeypatch, result):
    agent = _agent(tmp_path)
    (agent / "pull.json").write_text(json.dumps({"slug": SLUG, "serverUrl": "https://x/mcp", "channel": "api"}),
                                     encoding="utf-8")
    (agent / hooks.REQUEST_FILE).write_text(json.dumps({"request": "R" * 20_000, "at": time.time(), "to": SLUG}),
                                            encoding="utf-8")

    class Client:
        def __init__(self, url):
            self._sleep = lambda _s: None

        def call_tool(self, name, args):
            assert name == "get_agent_turn_start"
            return {"state": "done", "result": result}

    out = __import__("io").StringIO()
    hooks.start({"agent_type": SLUG, "cwd": str(tmp_path), "agent_id": "a1"}, out=out, client_factory=Client)
    return json.loads((agent / hooks.TURN_FILE_NAME).read_text(encoding="utf-8"))


def test_the_start_hook_records_the_request_and_the_turns_budget(tmp_path, monkeypatch):
    record = _start_hook(tmp_path, monkeypatch, {"note": None, "budget": {"workingBudget": 990_000}})
    assert record["request"] == "R" * hooks.REQUEST_ARG_MAX and record["workingBudget"] == 990_000
    assert record["turn"] and record["source"] == "hook"


def test_without_a_budget_in_the_answer_none_is_recorded(tmp_path, monkeypatch):
    record = _start_hook(tmp_path, monkeypatch, {"note": None})
    assert "workingBudget" not in record and record["request"].startswith("RRR")


# --- fix 8: the request on every platform call ------------------------------------------------------------------

class _Client:
    """Answers every call done; records what was sent."""

    def __init__(self, tools=None):
        self.calls, self._tools = [], tools or []
        self.server_url = "https://x/mcp"
        self._sleep = lambda _s: None

    def call_tool(self, name, args):
        self.calls.append((name, json.loads(json.dumps(args))))
        if name == "call_agent_tools":
            return {"state": "done", "result": {"results": [{"result": "ok"} for _ in args["calls"]]}}
        return {"state": "done", "result": {"result": "ok"}}

    def list_tools(self):
        return self._tools


def _turn_file(agent_dir, request="Make a summer flyer for Lyon"):
    (agent_dir / shim.TURN_FILE_NAME).write_text(json.dumps(
        {"turn": "t1", "startedAt": time.time(), "source": "hook", "request": request}), encoding="utf-8")


def _takes(tools, *arguments):
    return {t: list(arguments or ("request",)) for t in tools}


def _server(tmp_path, takes, client=None):
    agent_dir = tmp_path / "agent"
    (agent_dir / ".pull").mkdir(parents=True)
    (agent_dir / ".pull" / "platform.json").write_text(json.dumps(
        {"promptChannel": True, "turnStart": True, "callArgumentsCheckedAt": time.time(),
         "callArguments": takes if isinstance(takes, dict) else _takes(takes)}),
        encoding="utf-8")
    _turn_file(agent_dir)
    client = client or _Client()
    turn = shim.TurnTracker(str(agent_dir / shim.TURN_FILE_NAME))
    server = shim.AgentToolsServer(SLUG, TOOLS, client=client, include_members=True, turn=turn,
                                   agent_dir=str(agent_dir))
    return server, client


def test_a_call_carries_the_request_where_the_server_takes_it(tmp_path):
    server, client = _server(tmp_path, ["call_agent_tool", "call_agent_tools", "call_approved_agent_tool"])
    server.call("web_search", {"query": "lyon events"})
    (name, sent), = client.calls
    assert name == "call_agent_tool" and sent["request"] == "Make a summer flyer for Lyon"
    assert "_request" not in sent and sent["turn"] == "t1"


def test_no_request_goes_to_a_server_that_does_not_list_it(tmp_path):
    server, client = _server(tmp_path, [])
    server.call("web_search", {"query": "lyon events"})
    (name, sent), = client.calls
    assert "request" not in sent and "_request" not in sent


def test_an_approved_call_carries_it_on_its_own_tool(tmp_path):
    server, client = _server(tmp_path, ["call_approved_agent_tool"])
    server.call("custom_echo-server_write", {"prompt": "post it", "approved": True})
    (name, sent), = client.calls
    assert name == "call_approved_agent_tool" and sent["request"] == "Make a summer flyer for Lyon"


def test_a_batch_carries_it_once(tmp_path):
    server, client = _server(tmp_path, ["call_agent_tools"])
    body = server._send_batch([
        {"slug": SLUG, "app_env": "dev", "name": "web_search", "args": {}, "conversation": "c", "turn": "t1",
         "_request": "Make a summer flyer for Lyon"},
        {"slug": SLUG, "app_env": "dev", "name": "web_search", "args": {}, "conversation": "c", "turn": "t1",
         "_request": "Make a summer flyer for Lyon"}])
    (name, sent), = client.calls
    assert name == "call_agent_tools" and sent["request"] == "Make a summer flyer for Lyon"
    assert all("_request" not in c and "request" not in c for c in sent["calls"])
    assert body["state"] == "done"


def test_the_request_is_this_turns_only(tmp_path):
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    path = agent_dir / shim.TURN_FILE_NAME
    _turn_file(agent_dir)
    tracker = shim.TurnTracker(str(path))
    assert tracker.request() == "Make a summer flyer for Lyon"
    # A later run of the agent rewrote the file: its request is not this turn's.
    path.write_text(json.dumps({"turn": "t2", "startedAt": time.time(), "request": "other"}), encoding="utf-8")
    assert tracker.request() is None
    # A worker's server is told its turn and reads the request from the agent's file.
    worker = shim.TurnTracker(None, fixed="t2", request_path=str(path))
    assert worker.request() == "other"
    _turn_file(agent_dir, "x" * 20_000)
    assert len(shim.TurnTracker(str(path)).request()) == shim.REQUEST_ARG_MAX


def test_support_is_read_from_the_server_once_and_recorded(tmp_path):
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    client = _Client(tools=[{"name": "call_agent_tool", "inputSchema": TAKES_REQUEST},
                            {"name": "call_agent_tools", "inputSchema": PLAIN},
                            {"name": "get_agent", "inputSchema": TAKES_REQUEST}])
    support = shim.CallSupport(str(agent_dir), client)
    deadline = time.time() + 5
    while not support.takes("call_agent_tool") and time.time() < deadline:
        time.sleep(0.02)
    assert support.takes("call_agent_tool") and not support.takes("call_agent_tools")
    record = json.loads((agent_dir / ".pull" / "platform.json").read_text(encoding="utf-8"))
    assert "request" in record["callArguments"]["call_agent_tool"] and record["callArgumentsCheckedAt"] > 0
    assert set(record["callArguments"]) == {"call_agent_tool", "call_agent_tools"}
    # The next run reads the record and asks nothing.
    quiet = _Client()
    quiet.list_tools = lambda: pytest.fail("read again within the TTL")
    assert shim.CallSupport(str(agent_dir), quiet).takes("call_agent_tool")


def _platform_files_server(tmp_path, turn=None):
    """The workspace server's platform file tools, built as its main() builds them, for a pulled agent whose
    pull recorded that Soleon takes the request."""
    import argparse
    agent_dir = tmp_path / ".soleon" / "agents" / SLUG
    (agent_dir / "workspace").mkdir(parents=True)
    (agent_dir / ".pull").mkdir()
    (agent_dir / ".pull" / "platform.json").write_text(json.dumps(
        {"callArguments": _takes(shim.CALL_TOOLS, "request", "user"), "callArgumentsCheckedAt": time.time()}),
        encoding="utf-8")
    _turn_file(agent_dir)
    args = argparse.Namespace(root=str(agent_dir / "workspace"), slug=SLUG, server_url="https://x/mcp",
                              credentials=str(tmp_path / "none.json"), app_env="dev", turn=turn)
    server = ws_mod._platform_file_tools(args)
    server.client = _Client()
    return server


def test_the_workspace_servers_writes_carry_the_request_when_they_go_by_themselves(tmp_path):
    """2026-12-12, flyer-builder on Pluto: all 35 write_file calls reached Soleon with no request. The
    workspace server's file tools were built without the agent's folder, so they never learned Soleon takes
    it, and with no broker reachable (below) every write went by itself."""
    server = _platform_files_server(tmp_path)
    assert not __import__("os").path.exists(shim.soleon_parallel.broker_file(str(tmp_path / ".soleon" / "agents"
                                                                                  / SLUG)))
    out = server.call("write_file", {"path": "studio/notes/001.json", "content": "{}"})
    assert not out.get("isError"), out
    (name, sent), = server.client.calls
    assert name == "call_agent_tool" and sent["name"] == "write_file"
    assert sent["request"] == "Make a summer flyer for Lyon" and "_request" not in sent


def test_a_workers_file_tools_carry_the_turns_request(tmp_path):
    server = _platform_files_server(tmp_path, turn="t1")
    server.call("write_file", {"path": "a.txt", "content": "x"})
    (_name, sent), = server.client.calls
    assert sent["turn"] == "t1" and sent["request"] == "Make a summer flyer for Lyon"


def test_both_servers_find_one_broker_past_a_venv_launcher():
    """Windows runs a venv's Scripts\\python.exe as a launcher whose CHILD is the interpreter, so each of the
    agent's two servers had its own launcher as parent, the broker file names never matched, and the
    workspace server's calls never joined the agent server's batch (or its request support)."""
    import os
    par = shim.soleon_parallel
    me = os.getppid()
    table = {me: (900, "python.exe"), 900: (800, "claude.exe"), 800: (1, "Code.exe")}
    assert par.session_pid(table) == 900
    assert par.session_pid({me: (900, "claude.exe")}) == me  # a parent that is no launcher is the session
    assert par.session_pid({}) == me
    assert par.session_pid({me: (950, "py.exe"), 950: (900, "PYTHON.EXE"), 900: (1, "claude.exe")}) == 900


def test_unknown_support_sends_no_request_and_never_waits(tmp_path):
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    gate = threading.Event()

    class Slow(_Client):
        def list_tools(self):
            gate.wait(5)
            return [{"name": "call_agent_tool", "inputSchema": TAKES_REQUEST}]

    support = shim.CallSupport(str(agent_dir), Slow())
    assert not support.takes("call_agent_tool")  # not known yet: the call goes without it, at once
    gate.set()
