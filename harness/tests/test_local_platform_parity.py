"""A pulled agent's local run shows the model what the platform's loop shows it.

The platform's loop reshapes every MCP tool's schema before its model sees it,
offers tools of its own (emit_plan, spawn_worker, the background tools), names
configured subagents by their display names, offers the approval tools only
while an approval waits, cuts a result too large to show and reads it back
with read_tool_result, and opens every user message with a "Sent at:" line in
the agent's time zone. Each is mirrored here (receipts: the Flyer Builder
local-vs-platform request comparison, 2026-11-29).
"""
from __future__ import annotations

import io
import json
import re
import sys
from datetime import datetime, timezone

from _local_emulation_fixtures import BIN, SLUG

sys.path.insert(0, str(BIN))
import soleon_agent_tools_mcp as shim  # noqa: E402
import soleon_platform_offer as offer  # noqa: E402
import soleon_turn_hooks as hooks  # noqa: E402

#: The pulled agentTools of flyer-builder (list_agent_tools, 2026-11-29), emit_plan's definition.
EMIT_PLAN = {"name": "emit_plan", "kind": "loop", "description": shim.EMIT_PLAN_TOOL["description"],
             "inputSchema": shim.EMIT_PLAN_TOOL["inputSchema"]}


class _Client:
    """A platform that answers every call at once with ``value``."""

    def __init__(self, value="ok"):
        self.calls, self.value = [], value

    @staticmethod
    def _sleep(_seconds):
        raise AssertionError("a terminal envelope must not be polled")

    def call_tool(self, name, args):
        self.calls.append((name, args))
        value = self.value(args) if callable(self.value) else self.value
        return {"state": "done", "result": {"result": value}}


def _text(out):
    return "\n".join(p.get("text", "") for p in out.get("content") or [])


def _own_server(tmp_path, tools, loop_tools=None, client=None):
    return shim.AgentToolsServer(SLUG, tools, client=client or _Client(), agent_dir=str(tmp_path),
                                 loop_tools={} if loop_tools is None else loop_tools)


# ---------------------------------------------------------------------------
# Schemas (maverick/agent/tools/mcp.py::_normalize_schema_for_openai)
# ---------------------------------------------------------------------------

def test_a_nullable_union_reaches_the_model_as_the_platform_shapes_it():
    raw = {"type": "object", "properties": {
        "filename": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "Filename"},
        "viewport": {"anyOf": [{"type": "object", "additionalProperties": True}, {"type": "null"}],
                     "default": None, "title": "Viewport"},
        "labels": {"type": ["array", "null"], "items": {"type": "object"}},
        "budget": {"oneOf": [{"type": "null"}, {"type": "object", "description": "the branch's words",
                                                "properties": {"n": {"type": "integer"}}, "required": ["n"]}],
                   "description": "the field's words"}}}
    out = offer.model_schema(raw)
    assert out["required"] == []
    assert out["properties"]["filename"] == {"default": None, "title": "Filename", "type": "string", "nullable": True}
    assert out["properties"]["viewport"] == {"default": None, "title": "Viewport", "type": "object",
                                             "additionalProperties": True, "nullable": True,
                                             "properties": {}, "required": []}
    assert out["properties"]["labels"] == {"type": "array", "nullable": True,
                                           "items": {"type": "object", "properties": {}, "required": []}}
    budget = out["properties"]["budget"]
    assert budget["description"] == "the field's words" and budget["nullable"] is True
    assert budget["required"] == ["n"] and "oneOf" not in budget
    # a union of two real types is left as it is
    keep = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert offer.model_schema({"type": "object", "properties": {"x": keep}})["properties"]["x"] == keep
    assert raw["properties"]["filename"]["anyOf"]  # the caller's schema is untouched


def test_every_published_tool_carries_the_reshaped_schema():
    tool = {"name": "web_search", "kind": "external", "description": "Search the web.",
            "inputSchema": {"type": "object", "properties": {
                "count": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None, "title": "Count"}}}}
    pub = shim.published_tools([tool])[0]
    assert pub["inputSchema"]["properties"]["count"] == {"default": None, "title": "Count", "type": "integer",
                                                         "nullable": True}
    assert pub["inputSchema"]["required"] == [] and pub["description"] == "Search the web."


def test_a_tool_is_published_under_the_name_the_platforms_model_sees(tmp_path):
    """modelName: the loop renames a tool for Bedrock; the call still goes out under the registered name."""
    tool = {"name": "mcp_google-sheets_read", "modelName": "mcp_google_sheets_read", "kind": "external",
            "description": "Read a sheet.", "inputSchema": {"type": "object", "properties": {}}}
    hidden = {"name": "subagent_only_surface", "modelName": None, "kind": "external", "description": "",
              "inputSchema": {"type": "object", "properties": {}}}
    client = _Client("rows")
    server = _own_server(tmp_path, [tool, hidden], client=client)
    names = {t["name"] for t in server.published}
    assert "mcp_google_sheets_read" in names and "mcp_google-sheets_read" not in names
    assert "subagent_only_surface" not in names  # the platform's model is not offered it
    assert _text(server.call("mcp_google_sheets_read", {})) == "rows"
    assert client.calls[0][1]["name"] == "mcp_google-sheets_read"
    # a helper's own server still serves the surface
    helper = shim.AgentToolsServer(SLUG, [tool, hidden], client=_Client())
    assert "subagent_only_surface" in {t["name"] for t in helper.published}


# ---------------------------------------------------------------------------
# emit_plan (tools/emit_plan.py + loop_affordances.PlanState)
# ---------------------------------------------------------------------------

def test_emit_plan_is_offered_exactly_when_the_platform_offers_it(tmp_path):
    with_plan = _own_server(tmp_path, [], loop_tools={"emit_plan": EMIT_PLAN})
    by = {t["name"]: t for t in with_plan.published}
    assert by["emit_plan"]["description"] == EMIT_PLAN["description"]
    assert by["emit_plan"]["inputSchema"] == EMIT_PLAN["inputSchema"]
    assert "emit_plan" not in {t["name"] for t in _own_server(tmp_path, [], loop_tools={}).published}
    # a helper's server never offers it
    assert "emit_plan" not in {t["name"] for t in shim.AgentToolsServer(SLUG, [], client=None).published}


def test_emit_plan_answers_in_the_platforms_words_and_calls_nothing(tmp_path):
    client = _Client()
    server = _own_server(tmp_path, [], loop_tools={"emit_plan": EMIT_PLAN}, client=client)
    out = server.call("emit_plan", {"items": [
        {"content": "Read the brief", "status": "completed"},
        {"content": " Build option A ", "status": "in_progress"},
        {"content": "Build option B"},
        {"content": "Old idea", "status": "cancelled"},
        {"content": "Typo status", "status": "doing"},
        {"content": "   "}, "not an item"]})
    assert not out.get("isError")
    assert _text(out) == ("Plan updated (1/5 complete):\n[x] Read the brief\n[~] Build option A\n[ ] Build option B\n"
                          "[-] Old idea\n[ ] Typo status")
    assert _text(server.call("emit_plan", {"items": []})) == "Plan updated (0/0 complete):\n(no plan)"
    assert client.calls == []


def test_the_loop_tools_carry_the_pulled_definitions(tmp_path):
    """spawn_worker and the background tools as the pull recorded them, when it carries agentTools."""
    tools_json = tmp_path / "tools.json"
    tools_json.write_text(json.dumps({"state": "done", "result": {"tools": [], "agentTools": [
        {"name": "wait_for_background", "kind": "loop", "description": "Platform wait.",
         "inputSchema": {"type": "object", "properties": {}}}]}}), encoding="utf-8")
    pulled = offer.load_agent_tools(str(tools_json))
    assert set(pulled) == {"wait_for_background"}
    import soleon_background as bgm
    bg = bgm.BackgroundCalls(str(tmp_path), watch=False)
    server = shim.AgentToolsServer(SLUG, [], client=None, agent_dir=str(tmp_path), background=bg, loop_tools=pulled)
    by = {t["name"]: t for t in server.published}
    assert by["wait_for_background"]["description"] == "Platform wait."
    assert by["stop_background"]["description"] == bgm.TOOLS[1]["description"]  # not in the pull: the copy here
    bg.close()
    assert offer.load_agent_tools(str(tmp_path / "missing.json")) == {}


def test_the_spawn_worker_copy_is_the_platforms_text():
    assert "`web_prompt` is already a parallel sub-agent" in shim.SPAWN_WORKER_TOOL["description"]
    assert "(full documents, email/message bodies, big exports)" in shim.SPAWN_WORKER_TOOL["description"]


# ---------------------------------------------------------------------------
# Configured subagents (delegation.model_names)
# ---------------------------------------------------------------------------

def test_delegates_are_named_as_the_platform_names_them():
    subs = [{"id": "subagent_c8ae38387637", "name": "Flyer Editor"}, {"id": "s2", "name": "Flyer  editor!"},
            {"id": "s3", "name": "***"}, {"id": "s4", "name": "x" * 80}]
    wfs = [{"id": "w1", "name": "Shortlist"}]
    names = offer.delegate_model_names(subs, wfs)
    assert names == {"subagent_c8ae38387637": "flyer_editor_subagent", "s2": "flyer_editor_2_subagent",
                     "s3": "s3", "s4": "x" * 55 + "_subagent", "w1": "shortlist_workflow"}
    assert all(len(n) <= 64 for n in names.values())


def test_a_delegate_is_published_and_run_under_its_platform_name(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"loop": {"tokenBudgetEnabled": False}}))
    delegates = {"subagent_c8ae38387637": {"kind": "subagent", "name": "Flyer Editor", "offered": True,
                                           "modelName": "flyer_editor_subagent", "description": "Flyer Editor.",
                                           "system": "Edit flyers.", "model": "sonnet", "external": []}}
    ran = []

    class _Runner(shim.LocalDelegateRunner):
        def run_delegate(self, delegate_id, task, *, turn=None):
            ran.append((delegate_id, task))
            return shim._text_result("edited")
    runner = _Runner(delegates=delegates, slug=SLUG, tools_path=str(tmp_path / "tools.json"),
                     server_url="https://mcp-dev.oppizi.com/mcp", model="sonnet", binary="/opt/claude")
    server = shim.AgentToolsServer(SLUG, [], client=None, delegate_runner=runner,
                                   delegate_ids=["subagent_c8ae38387637"], agent_dir=str(tmp_path))
    names = [t["name"] for t in server.published]
    assert "flyer_editor_subagent" in names and "subagent_c8ae38387637" not in names
    assert _text(server.call("flyer_editor_subagent", {"task": "bigger headline"})) == "edited"
    assert ran == [("subagent_c8ae38387637", "bigger headline")]


# ---------------------------------------------------------------------------
# Approval tools (backend_tools GROUPS "approval")
# ---------------------------------------------------------------------------

APPROVE = {"name": "approve_pending_action", "kind": "external", "approval": True, "description": "Approve.",
           "inputSchema": {"type": "object", "properties": {}}}
CANCEL = {"name": "cancel_pending_action", "kind": "external", "description": "Cancel.",
          "inputSchema": {"type": "object", "properties": {}}}
RUN = {"name": "write_and_run_code", "kind": "external", "description": "Run code.",
       "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}}}
ENVELOPE = ('<subagent-approval-prompt server="code" role="write" tool="write_and_run_code">\n'
            "Run the build?\n</subagent-approval-prompt>")


def test_the_approval_tools_are_offered_only_while_an_approval_waits(tmp_path):
    names = lambda s: {t["name"] for t in s.published}  # noqa: E731
    assert not names(_own_server(tmp_path, [APPROVE, CANCEL, RUN])) & offer.APPROVAL_TOOLS
    # a result carrying the broker's envelope: the approval now waits, and the platform's note follows it
    first = _own_server(tmp_path, [APPROVE, CANCEL, RUN], client=_Client(ENVELOPE))
    out = first.call("write_and_run_code", {"code": "build()"})
    assert ENVELOPE in _text(out) and _text(out).endswith(offer.APPROVAL_NOTE)
    assert offer.approval_pending(str(tmp_path))
    # the NEXT run (the person answered) is offered them, as the platform's next turn is
    second = _own_server(tmp_path, [APPROVE, CANCEL, RUN], client=_Client("Approved and ran."))
    assert names(second) >= offer.APPROVAL_TOOLS
    assert _text(second.call("approve_pending_action", {"approved": True})) == "Approved and ran."
    assert not offer.approval_pending(str(tmp_path))
    assert not names(_own_server(tmp_path, [APPROVE, CANCEL, RUN])) & offer.APPROVAL_TOOLS
    # never on a helper's server (consent is the person's, not delegated)
    offer.mark_approval_pending(str(tmp_path), True)
    helper = shim.AgentToolsServer(SLUG, [APPROVE, CANCEL, RUN], client=_Client(), agent_dir=str(tmp_path))
    assert not names(helper) & offer.APPROVAL_TOOLS


def test_the_approval_envelope_is_recognised_as_the_platform_recognises_it():
    assert offer.approval_request(ENVELOPE) == ENVELOPE
    wrapped = {"_status": "approval_required", "approval_request": ENVELOPE}
    assert offer.approval_request(wrapped) == ENVELOPE
    assert offer.approval_request(json.dumps(wrapped)) == ENVELOPE
    assert offer.approval_request("Run the build? <subagent-approval-prompt>") is None
    assert offer.approval_request({"_status": "done"}) is None


# ---------------------------------------------------------------------------
# A result too large to show (mcp_server's offload note + read_tool_result)
# ---------------------------------------------------------------------------

READER = {"name": "read_tool_result", "kind": "external", "description": "Read the rest.",
          "inputSchema": {"type": "object", "properties": {"result_id": {"type": "string"}}}}
FETCH = {"name": "web_fetch", "kind": "external", "description": "Fetch.",
         "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}}}


def test_a_long_result_is_cut_the_platforms_way_and_read_back_with_read_tool_result(tmp_path):
    big = "".join("line {}\n".format(i) for i in range(40_000))
    client = _Client(lambda args: big if args["name"] == "web_fetch" else "platform's own node")
    server = _own_server(tmp_path, [READER, FETCH], client=client)
    assert "read_result_page" not in {t["name"] for t in server.published}
    out = _text(server.call("web_fetch", {"url": "https://x"}))
    assert len(out) <= shim.RESULT_PAGE_CHARS
    m = re.search(r'\n…\[(\d+) chars not shown — read them with read_tool_result\(result_id="(node_[0-9a-f]{24})", '
                  r'offset=(\d+)\)\. To keep a result this large out of the conversation next time, call the tool '
                  r'through save_tool_result_to_file\]…\n', out)
    assert m, out[-600:]
    head, node, offset = out[:m.start()], m.group(2), int(m.group(3))
    assert head == big[:offset] and out.endswith(big[-shim.RESULT_TAIL_CHARS:])
    assert int(m.group(1)) == len(big) - offset - shim.RESULT_TAIL_CHARS
    # read back page by page, in _node_page's words, without asking the platform
    got, at = "", offset
    while True:
        page = _text(server.call("read_tool_result", {"result_id": node, "offset": at}))
        assert len(page) <= shim.RESULT_PAGE_CHARS + 200
        nxt = re.search(r'\n…\[characters \d+–(\d+) of \d+\. Next part: read_tool_result\(result_id="node_\w+", '
                        r'offset=(\d+)\)\]$', page)
        if not nxt:
            end = re.search(r"\n\[end of node node_\w+ — characters \d+–\d+ of \d+\]$", page)
            assert end, page[-200:]
            got += page[:end.start()]
            break
        got += page[:nxt.start()]
        at = int(nxt.group(2))
    assert big[:offset] + got == big
    assert [c for c in client.calls if c[1]["name"] == "read_tool_result"] == []
    # an id the platform minted still goes to the platform
    assert _text(server.call("read_tool_result", {"result_id": "node_platform"})) == "platform's own node"


# ---------------------------------------------------------------------------
# "Sent at:" (maverick helpers.current_time_str with the agent's timezone)
# ---------------------------------------------------------------------------

WHEN = datetime(2026, 11, 29, 21, 51, tzinfo=timezone.utc)


def test_sent_at_without_an_agent_time_zone_is_the_containers_utc():
    assert hooks.sent_at_line(WHEN) == "Sent at: 2026-11-29 21:51:00 (Sunday) (UTC, UTC+00:00)"
    assert hooks.sent_at_line(WHEN, "") == "Sent at: 2026-11-29 21:51:00 (Sunday) (UTC, UTC+00:00)"


def test_sent_at_uses_the_agents_own_time_zone_by_its_name():
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo("America/New_York")
    except Exception:  # noqa: BLE001 — no zone database here: the UTC fallback is what this host writes
        assert hooks.sent_at_line(WHEN, "America/New_York") == "Sent at: 2026-11-29 21:51:00 (Sunday) (UTC, UTC+00:00)"
        return
    assert hooks.sent_at_line(datetime(2026, 11, 30, 2, 30, tzinfo=timezone.utc), "America/New_York") == \
        "Sent at: 2026-11-29 21:30:00 (Sunday) (America/New_York, UTC-05:00)"
    assert hooks.sent_at_line(WHEN, "America/New_York") == \
        "Sent at: 2026-11-29 16:51:00 (Sunday) (America/New_York, UTC-05:00)"


def _zone_database() -> bool:
    try:
        from zoneinfo import available_timezones
        return bool(available_timezones())
    except ImportError:
        return False


def test_a_name_that_is_no_zone_is_written_as_the_platform_writes_it():
    """The platform: its UTC clock under the name it was given. With no zone database here a real zone
    cannot be told from a wrong one: UTC under "UTC", never a wrong offset under the zone's name."""
    expected = "(Not/A_Zone, UTC+00:00)" if _zone_database() else "(UTC, UTC+00:00)"
    assert hooks.sent_at_line(WHEN, "Not/A_Zone") == "Sent at: 2026-11-29 21:51:00 (Sunday) " + expected


def test_the_start_hook_reads_the_zone_from_the_agents_config(tmp_path, monkeypatch):
    agent_dir = tmp_path / ".soleon" / "agents" / SLUG
    agent_dir.mkdir(parents=True)
    (agent_dir / "pull.json").write_text("{}")
    (agent_dir / "config.json").write_text(json.dumps({"agents": {"defaults": {"timezone": "Not/A_Zone"}}}))
    assert hooks.agent_time_zone(agent_dir) == "Not/A_Zone"
    out = io.StringIO()
    assert hooks.start({"agent_type": SLUG, "cwd": str(tmp_path)}, now=lambda: WHEN.timestamp(), out=out) == 0
    context = json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"]
    assert context == hooks.sent_at_line(WHEN, "Not/A_Zone")


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------

def test_a_tool_without_a_description_is_described_by_its_name():
    tool = {"name": "mcp_x_ping", "kind": "external", "description": "", "inputSchema": {"type": "object"}}
    assert shim.published_tools([tool])[0]["description"] == "mcp_x_ping"


def test_read_tool_result_of_a_cut_result_works_in_the_background_too(tmp_path):
    import soleon_background as bgm
    big = "x" * (shim.RESULT_PAGE_CHARS * 2)
    bg = bgm.BackgroundCalls(str(tmp_path), watch=False)
    server = shim.AgentToolsServer(SLUG, [READER, FETCH], client=_Client(big), agent_dir=str(tmp_path),
                                   background=bg, loop_tools={})
    node = re.search(r'result_id="(node_\w+)"', _text(server.call("web_fetch", {"url": "u"}))).group(1)
    started = server.call("run_in_background", {"tool": "read_tool_result",
                                                "arguments": {"result_id": node, "offset": 0}})
    assert "Started in the background as bg_1" in _text(started)
    # the page arrives with the next answer after it finishes (here the start answer itself, or the wait)
    out = _text(started) + _text(server.call("wait_for_background", {"ids": ["bg_1"]}))
    assert 'Next part: read_tool_result(result_id="{}"'.format(node) in out
    bg.close()


def test_a_long_platform_read_is_cut_at_a_line_with_the_platforms_tail(tmp_path):
    import soleon_workspace_mcp as wsm
    lines = ["{}| {}".format(i, "y" * 400) for i in range(1, 201)]
    text = "\n".join(lines) + "\n\n(Showing lines 1-200 of 900. Use offset=201 to continue.)"
    out = wsm._fit_read({"content": [{"type": "text", "text": text}]}, None)["content"][0]["text"]
    assert len(out) <= wsm._READ_MAX_CHARS + 100
    kept = out.split("\n\n(")[0].split("\n")
    assert kept[0].startswith("1| ") and out.endswith(
        "(Showing lines 1-{} of 900. Use offset={} to continue.)".format(len(kept), len(kept) + 1))
    short = {"content": [{"type": "text", "text": "1| a\n\n(End of file — 1 lines total)"}]}
    assert wsm._fit_read(short, None) == short


def test_a_refusal_names_the_path_the_model_wrote(tmp_path):
    import soleon_workspace_mcp as wsm
    root = tmp_path / "workspace"
    root.mkdir()
    ws = wsm.Workspace(str(root))

    class _Fake:
        def call(self, name, args):
            return {"content": [{"type": "text", "text": "Error: File not found: " + args["path"]}], "isError": True}
    out = wsm.call_tool(ws, "read_file", {"path": "/mnt/workspace/notes/a.md"}, wsm.PlatformWorkspace(ws, _Fake()))
    assert out["content"][0]["text"] == "Error: File not found: /mnt/workspace/notes/a.md"


def test_home_paths_are_never_the_workspace(tmp_path):
    import soleon_workspace_mcp as wsm
    root = tmp_path / "workspace"
    root.mkdir()
    ws = wsm.Workspace(str(root))
    assert wsm._write_file(ws, path="~/x.txt", content="x") == "Error: Path ~/x.txt is outside writable directory"
    assert not (root / "~").exists()


def test_only_claude_codes_tool_result_files_are_readable_in_its_project_folder(tmp_path):
    """The folder holds every session's transcript too (the draft's evals with their answers)."""
    import soleon_workspace_mcp as wsm
    root, project = tmp_path / "workspace", tmp_path / "project"
    (project / "s1" / "tool-results").mkdir(parents=True)
    root.mkdir()
    (project / "s1" / "tool-results" / "big.txt").write_text("the whole result\n")
    (project / "s1.jsonl").write_text("a transcript\n")
    ws = wsm.Workspace(str(root), tool_results=[str(project)])
    assert wsm._read_file(ws, path=str(project / "s1" / "tool-results" / "big.txt")).startswith("1| the whole")
    assert "outside allowed directory" in wsm._read_file(ws, path=str(project / "s1.jsonl"))


def test_a_container_path_is_attached_from_soleons_copy(tmp_path):
    """attach_file of /mnt/workspace/... goes to the platform's attach_file (Soleon's copy), on every host."""
    import soleon_progress
    agent = tmp_path / "agent"
    (agent / "workspace").mkdir(parents=True)
    (agent / "workspace" / "flyer.png").write_bytes(b"stale")
    assert soleon_progress.stage_local_file(agent, "t1", "/mnt/workspace/flyer.png", None) == (False, "")
    handled, text = soleon_progress.stage_local_file(agent, "t1", "flyer.png", None)
    assert handled and text.startswith("Delivered flyer.png")
