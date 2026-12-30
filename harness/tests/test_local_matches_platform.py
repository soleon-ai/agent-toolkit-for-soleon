"""Three things a platform turn has and a local run now has too (Dan 2026-12-29):

* the end user an app's run serves has a folder of its own on Soleon (`SOLEON_USER`);
* the steps a script makes show while it runs (`live_steps`);
* Soleon's own check of the reply runs before the person sees it (`check_agent_reply`).
"""
from __future__ import annotations

import io
import json
import sys
import time

import pytest

from _local_emulation_fixtures import BIN, SERVER_URL, SLUG, make_pulled_dir

sys.path.insert(0, str(BIN))
import soleon_activity as activity  # noqa: E402
import soleon_agent_tools_mcp as shim  # noqa: E402
import soleon_local_run as local_run  # noqa: E402
import soleon_reply_check as reply  # noqa: E402
import soleon_turn_hooks as hooks  # noqa: E402
import soleon_workspace_mcp as ws_mod  # noqa: E402
from soleon_mcp_client import ToolError, await_control  # noqa: E402

CALL = "lc_" + "a" * 24
TOOLS = [{"name": n, "kind": "external", "description": "", "inputSchema": {"type": "object", "properties": {}}}
         for n in ("web_fetch", "write_and_run_code", "attach_file")]
EVERY = ["live_steps", "request", "user"]
STEP_1, STEP_2 = "1795000000001#0000000a", "1795000000002#0000000b"


class _Client:
    """Answers from a script per tool (the last answer repeats); records what was sent."""

    server_url = "https://x/mcp"

    def __init__(self, answers=None, tools=()):
        self.calls, self.slept = [], []
        self._answers, self._tools = answers or {}, tools
        self._sleep = self.slept.append

    def call_tool(self, name, args):
        self.calls.append((name, json.loads(json.dumps(args))))
        left = self._answers.get(name)
        if not left:
            return {"state": "done", "result": {"result": "ok"}}
        answer = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(answer, Exception):
            raise answer
        return json.loads(json.dumps(answer))

    def list_tools(self):
        return [{"name": t} for t in self._tools]


def _server(tmp_path, client, arguments=None):
    agent_dir = tmp_path / "agent"
    (agent_dir / ".pull").mkdir(parents=True, exist_ok=True)
    known = arguments or dict({t: EVERY for t in shim.CALL_TOOLS}, **{shim.RESULT_TOOL: ["steps_after"]})
    (agent_dir / ".pull" / "platform.json").write_text(json.dumps(
        {"callArguments": known, "callArgumentsCheckedAt": time.time()}), encoding="utf-8")
    return shim.AgentToolsServer(SLUG, TOOLS, client=client, include_members=True, agent_dir=str(agent_dir),
                                 poll_interval_s=1.5)


# --- the end user's own folder ----------------------------------------------------------------------------------

def test_an_apps_run_names_its_end_user_on_every_call(tmp_path, monkeypatch):
    monkeypatch.setenv(local_run.USER_ENV, "flyer-studio-d-1")
    client = _Client()
    server = _server(tmp_path, client)
    server.call("web_fetch", {"url": "https://a.example"})
    call = {"slug": SLUG, "app_env": "dev", "args": {}, "conversation": "c", "turn": "t", "user": "flyer-studio-d-1"}
    server._send_batch([dict(call, name="web_fetch"), dict(call, name="write_and_run_code")])
    assert [(n, a["user"]) for n, a in client.calls] == [("call_agent_tool", "flyer-studio-d-1"),
                                                         ("call_agent_tools", "flyer-studio-d-1")]
    assert all(set(c) == {"name", "args"} for c in client.calls[1][1]["calls"])


def test_without_an_end_user_nothing_is_named(tmp_path, monkeypatch):
    monkeypatch.delenv(local_run.USER_ENV, raising=False)
    client = _Client()
    _server(tmp_path, client).call("web_fetch", {"url": "https://a.example"})
    assert "user" not in client.calls[0][1]


def test_a_server_without_end_user_folders_refuses_instead_of_using_the_shared_one(tmp_path, monkeypatch):
    monkeypatch.setenv(local_run.USER_ENV, "u1")
    client = _Client()
    out = _server(tmp_path, client, {t: ["request"] for t in shim.CALL_TOOLS}).call("web_fetch", {"url": "x"})
    assert out["isError"] and "folder per end" in out["content"][0]["text"] and client.calls == []


def test_an_end_users_file_tools_never_touch_the_copy_on_this_computer(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "old.txt").write_text("another flyer's note", encoding="utf-8")

    class Platform:
        def call(self, name, args):
            text = "Error: File not found: " + args["path"] if name == "read_file" else "Created a.txt"
            return {"content": [{"type": "text", "text": text}], **({"isError": True} if name == "read_file" else {})}

    files = ws_mod.PlatformWorkspace(ws_mod.Workspace(str(root)), Platform(), own_folder=True)
    assert files.call("read_file", {"path": "old.txt"})["isError"]
    files.call("write_file", {"path": "a.txt", "content": "x"})
    assert not (root / "a.txt").exists()
    # The person's own draft folder keeps its copy here, as before.
    shared = ws_mod.PlatformWorkspace(ws_mod.Workspace(str(root)), Platform())
    assert "another flyer's note" in shared.call("read_file", {"path": "old.txt"})["content"][0]["text"]


def test_an_end_users_attach_file_goes_to_soleon(tmp_path, monkeypatch):
    client = _Client()
    server = _server(tmp_path, client)
    local = tmp_path / "agent" / "workspace"
    local.mkdir()
    (local / "front.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setenv(local_run.USER_ENV, "u1")
    server.call("attach_file", {"path": "front.svg"})
    assert client.calls[0][1]["name"] == "attach_file"


# --- the steps a running script makes ----------------------------------------------------------------------------

def _pending(*steps):
    return {"state": "pending", "call_id": CALL, **({"live_steps": list(steps)} if steps else {})}


def _step(sid, page, files=None):
    return {"id": sid, "tool": "web_fetch", "label": "Browsing\u2026", "detail": "Reading " + page,
            **({"savedFiles": files} if files else {})}


def test_steps_arrive_once_in_order_and_the_next_ones_are_asked_for_at_once():
    client = _Client({"get_agent_tool_result": [
        _pending(_step(STEP_2, "b.example")), _pending(), {"state": "done", "result": {"result": 1}}]})
    seen = []
    done = await_control(client, SLUG, _pending(_step(STEP_1, "a.example")), interval_s=1.5,
                         on_steps=lambda steps: seen.extend(s["id"] for s in steps))
    assert done["state"] == "done" and seen == [STEP_1, STEP_2]
    assert [a["steps_after"] for _n, a in client.calls] == [STEP_1, STEP_2, STEP_2]
    assert client.slept == [1.5]  # only after the answer that brought nothing


def test_a_call_nobody_watches_asks_for_no_steps():
    client = _Client({"get_agent_tool_result": [{"state": "done", "result": {}}]})
    await_control(client, SLUG, _pending(), interval_s=0)
    assert "steps_after" not in client.calls[0][1]


def _feed(tmp_path, monkeypatch):
    feed = activity.Feed({"feed": str(tmp_path / "run.jsonl"), "files": ["image/*"], "max_file_bytes": 1000},
                         opener=lambda _url: io.BytesIO(b"png"))
    monkeypatch.setattr(activity, "current", lambda: feed)
    return feed


def test_a_scripts_pages_show_while_it_runs_and_its_files_only_once(tmp_path, monkeypatch):
    feed = _feed(tmp_path, monkeypatch)
    page = {"path": "p.png", "contentType": "image/png", "size": 3, "url": "https://s3/p"}
    client = _Client({
        "call_agent_tool": [_pending(_step(STEP_1, "a.example", [page]))],
        "get_agent_tool_result": [{"state": "done", "result": {
            "result": "ok", "liveActivity": "steps_and_files",
            "savedFiles": [dict(page, liveStep=STEP_1), dict(page, path="out.png")]}}]})
    _server(tmp_path, client).call("write_and_run_code", {"code": "x"})
    feed.flush()
    assert client.calls[0][1]["live_steps"] is True
    lines = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(ln["tool"], ln.get("detail"), [f["path"] for f in ln["files"]]) for ln in lines] == [
        ("web_fetch", "Reading a.example", ["p.png"]), ("write_and_run_code", "Running code", ["out.png"])]
    assert lines[0]["label"] == "Browsing\u2026" and lines[0]["created_at"] == pytest.approx(1795000000.001)
    assert lines[0]["id"] != lines[1]["id"]


def test_no_steps_are_asked_of_a_server_that_does_not_list_them(tmp_path, monkeypatch):
    _feed(tmp_path, monkeypatch)
    client = _Client()
    _server(tmp_path, client, {t: ["request", "user"] for t in shim.CALL_TOOLS}).call("web_fetch", {"url": "x"})
    assert "live_steps" not in client.calls[0][1]


# --- the reply's check -------------------------------------------------------------------------------------------

AGENT = "a1"


def _rec(role, content, mid=None, **extra):
    return {"type": role, "message": {"role": role, "content": content, **({"id": mid} if mid else {})}, **extra}


def _use(tid, name, server="agent-tools", **args):
    return {"type": "tool_use", "id": tid, "name": "mcp__soleon-{}__{}".format(server, name), "input": args}


def _got(tid, *parts):
    return _rec("user", [{"type": "tool_result", "tool_use_id": tid, "content": list(parts)}])


def _t(text):
    return {"type": "text", "text": text}


FEEDBACK = _rec("user", "Stop hook feedback:\nBack that figure up.", isMeta=True)
RUN = [
    _rec("user", "First request"),
    _rec("assistant", [_use("t0", "web_fetch", url="u")], "m0"), _got("t0", _t("Open since 1996")),
    _rec("assistant", [_t("First answer")], "m1"),
    _rec("user", "Second request"),
    _rec("assistant", [_t("Looking.")], "m2"), _rec("assistant", [_use("t1", "read_file", "workspace", path="a")], "m2"),
    _got("t1", _t("12 cafes")), _rec("assistant", [_use("t2", "wait_for_background")], "m2"),
    {"type": "api-request-blob", "message": {"role": "assistant", "content": [_use("t2", "wait_for_background")]}},
    _got("t2", _t("Finished: bg_1."), _t("\n\n[Background call bg_1 (run_code_file) finished. Its result:]"),
         {"type": "image", "source": {"type": "base64", "data": "AAAA"}}),
    _rec("assistant", [_t("We have 13 cafes.")], "m3"), FEEDBACK, _rec("assistant", [_t("We have 12 cafes.")], "m4"),
]


def test_the_messages_are_this_turns_and_what_earlier_turns_read():
    out = reply.messages_of([r for r in RUN if local_run.is_message(r)])
    assert [(m["role"], m.get("name")) for m in out] == [
        ("tool", "web_fetch"), ("assistant", None), ("tool", "read_file"), ("tool", "wait_for_background")]
    assert out[0] == {"role": "tool", "name": "web_fetch", "tool_call_id": "t0", "content": "Open since 1996",
                      "earlier": True}
    assert out[1]["content"] == "Looking."  # one answer, though Claude Code wrote it as three records
    assert [c["function"] for c in out[1]["tool_calls"]] == [
        {"name": "read_file", "arguments": '{"path": "a"}'}, {"name": "wait_for_background", "arguments": "{}"}]
    assert out[3]["background"] == [{"id": "bg_1", "tool": "run_code_file"}]
    assert out[3]["content"][-1] == {"type": "image"}  # that it looked at a picture, never the picture


def test_copies_of_a_request_are_not_the_conversation(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in RUN), encoding="utf-8")
    turn = hooks.turn_from_transcript(hooks.load_transcript(str(path)), "We have 12 cafes.")
    assert turn["prompt"] == "Second request" and [s["name"] for s in turn["steps"]] == ["read_file"]


def _stop(tmp_path, client, records=RUN, draft="We have 12 cafes.", kept=True):
    agent_dir = make_pulled_dir(tmp_path)
    (agent_dir / "pull.json").write_text(json.dumps({"slug": SLUG, "serverUrl": SERVER_URL, "channel": "api"}),
                                         encoding="utf-8")
    (agent_dir / shim.TURN_FILE_NAME).write_text(json.dumps(
        {"turn": "t9", "agentId": AGENT, "startedAt": time.time()}), encoding="utf-8")
    if kept:
        reply.open_turn(agent_dir, turn="t9", request="Second request", history=[], channel="api", escalation=0.4)
    path = tmp_path / "agent.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    hook = {"cwd": str(tmp_path), "agent_type": SLUG, "agent_id": AGENT, "agent_transcript_path": str(path),
            "last_assistant_message": draft}
    assert hooks.stop(hook, client_factory=lambda _url: client) == 0
    return agent_dir


def _checked(**result):
    return {"check_agent_reply": [{"state": "done", "result": result}]}


def test_a_reply_soleon_sends_back_is_held_with_its_note(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv(local_run.USER_ENV, "u1")
    client = _Client(_checked(action="revise", note="Back that figure up.", answer="x", outcome="unsupported",
                              state={"retries": 1}))
    agent_dir = _stop(tmp_path, client)
    assert json.loads(capsys.readouterr().out) == {"decision": "block", "reason": "Back that figure up."}
    (name, args), = client.calls  # nothing is recorded: the turn goes on
    assert name == "check_agent_reply" and args["draft"] == "We have 12 cafes." and args["state"] == {"escalation": 0.4}
    assert args["user"] == "u1" and args["channel"] == "api" and args["turn"] == "t9"
    # The turn's next check carries on from this one.
    assert (agent_dir / shim.TURN_FILE_NAME).exists() and reply.load(agent_dir, "t9")["state"] == {"retries": 1}


def test_the_reply_soleon_would_deliver_reaches_the_app_and_the_record(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv(reply.REPLY_ENV, str(tmp_path / "out" / "reply.json"))
    client = _Client(_checked(action="send", answer="We have 12 cafes in all.", outcome="passed", state={}))
    agent_dir = _stop(tmp_path, client)
    record = next(a for n, a in client.calls if n == "record_agent_turn")
    assert record["response"] == "We have 12 cafes in all." and record["turn"] == "t9"
    assert json.loads((tmp_path / "out" / "reply.json").read_text(encoding="utf-8")) == {
        "answer": "We have 12 cafes in all.", "changed": True, "outcome": "passed", "turn": "t9"}
    assert "We have 12 cafes in all." in json.loads(capsys.readouterr().out)["systemMessage"]
    assert not (agent_dir / reply.CHECK_FILE).exists()


@pytest.mark.parametrize("client,why", [
    (_Client({"check_agent_reply": [ToolError("Unknown tool", {"error": "jsonrpc_error"})]}), "no check_agent_reply yet"),
    (_Client({"check_agent_reply": [ToolError("boom", {"error": "x"})]}, tools=("check_agent_reply",)), "boom"),
])
def test_a_check_that_did_not_run_is_said_and_the_reply_still_goes(tmp_path, capsys, client, why):
    _stop(tmp_path, client)
    said = json.loads(capsys.readouterr().out)["systemMessage"]
    assert "did not run" in said and why in said
    assert next(a for n, a in client.calls if n == "record_agent_turn")["response"] == "We have 12 cafes."


def test_a_turn_too_long_for_the_check_goes_whole_or_not_at_all(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(reply, "MESSAGES_MAX_CHARS", 10)
    client = _Client()
    _stop(tmp_path, client)
    assert "check_agent_reply" not in [n for n, _a in client.calls]
    assert "did not run" in json.loads(capsys.readouterr().out)["systemMessage"]
