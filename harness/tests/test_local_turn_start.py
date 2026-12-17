"""A local run starts its turn as a platform turn starts (soleon-ai/soleon#4184).

The pull builds the prompt for the channel the run emulates (get_agent_system_prompt `channel`), chosen by
the person when there is no clear default and recorded in pull.json. Each run's SubagentStart hook asks
get_agent_turn_start for the request it was started with and adds what the platform's loop adds after the
request: the turn's Turn Controls and its [Turn start] note. What a run cannot get is said to the person,
visibly, and never made up.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from _local_emulation_fixtures import BIN, PLUGIN, PULL_ASSETS, SERVER_URL, SLUG, make_pulled_dir

sys.path.insert(0, str(BIN))
sys.path.insert(0, str(PULL_ASSETS))
import pull_agent  # noqa: E402
import soleon_platform_offer as offer  # noqa: E402
import soleon_turn_hooks as hooks  # noqa: E402
from soleon_mcp_client import ToolError  # noqa: E402

TURN_NOTE = "# For this turn\n\n## Turn Controls\n\nEffort level: THOROUGH — take care."
DEFAULT_NOTE = "# For this turn\n\n## Turn Controls\n\nEffort level: SWIFT — prioritise SPEED."
NOW = 1_800_000_000.0
START_NOTE = "[Turn start] The skill `company-flyer-builder` applies; read it first."


def _run(*args: str, cwd: Path):
    return subprocess.run([sys.executable, str(PULL_ASSETS / "pull_agent.py"), *args],
                          capture_output=True, text=True, timeout=60, cwd=str(cwd),
                          env={"PATH": "/usr/bin:/bin", "HOME": str(cwd)})


# ---------------------------------------------------------------------------
# The channel and the server's support (pull)
# ---------------------------------------------------------------------------

CHANNELS = {"status": 200, "body": {"channels": ["soleon", "ci_a", "ci_b"], "channelsResolved": [
    {"id": "ci_a", "type": "slack"}, {"id": "ci_b", "type": "api"}]}}


def test_the_bound_channel_types_come_from_get_agent_channels():
    assert offer.bound_channel_types(CHANNELS) == ["slack", "soleon", "api"]
    assert offer.bound_channel_types({"channels": ["ci_x"], "channelsResolved": [{"type": "api"}]}) == ["api"]
    assert offer.bound_channel_types(None) == []


@pytest.mark.parametrize("bound,named,recorded,channel,ask", [
    (["slack", "soleon", "api"], "api", None, "api", False),      # named (the person, or the app driving it)
    (["slack", "soleon", "api"], None, "api", "api", False),      # an earlier pull's choice stands
    (["api"], None, None, "api", False),                          # the only bound type
    (["slack", "soleon", "api"], None, None, None, True),         # several: the person chooses
    ([], None, None, None, True),                                 # none: the person chooses
])
def test_the_channel_is_a_question_unless_there_is_a_clear_default(bound, named, recorded, channel, ask):
    out = pull_agent.channel_decision(bound, named, recorded)
    assert out["channel"] == channel and out["ask"] is ask
    if ask:
        assert out["choices"] == (bound or list(offer.CHANNEL_TYPES))


def test_default_channel_reads_the_saved_channels_and_the_earlier_pull(tmp_path):
    agent_dir = make_pulled_dir(tmp_path)
    (agent_dir / ".pull" / "channels.json").write_text(json.dumps(CHANNELS))
    out = json.loads(_run("default-channel", "--dir", str(agent_dir), cwd=tmp_path).stdout)
    assert out["ask"] is True and out["bound"] == ["slack", "soleon", "api"]
    named = json.loads(_run("default-channel", "--dir", str(agent_dir), "--channel", "api", cwd=tmp_path).stdout)
    assert named["channel"] == "api" and named["ask"] is False
    assert _run("default-channel", "--dir", str(agent_dir), "--channel", "fax", cwd=tmp_path).returncode != 0


def test_support_reads_the_servers_tool_list():
    old = [{"name": "get_agent_system_prompt", "inputSchema": {"properties": {"slug": {}, "app_env": {}}}}]
    new = [{"name": "get_agent_system_prompt", "inputSchema": {"properties": {"slug": {}, "channel": {}}}},
           {"name": "get_agent_turn_start", "inputSchema": {}}]
    assert offer.support(old) == {"promptChannel": False, "turnStart": False}
    assert offer.support(new) == {"promptChannel": True, "turnStart": True}


def _materialize(tmp_path, platform=None, channel="api", prompt_extra=None):
    agent_dir = make_pulled_dir(tmp_path)
    if platform is not None:
        (agent_dir / ".pull" / "platform.json").write_text(json.dumps(platform))
    env = json.loads((agent_dir / "prompt.json").read_text(encoding="utf-8"))
    env["result"].update({"turnControlsNote": DEFAULT_NOTE, "thinking": "swift", **(prompt_extra or {})})
    (agent_dir / "prompt.json").write_text(json.dumps(env), encoding="utf-8")
    args = ["materialize", "--slug", SLUG, "--dir", str(agent_dir), "--server-url", SERVER_URL, "--model", "sonnet",
            "--plugin-root", str(PLUGIN)] + (["--channel", channel] if channel else [])
    proc = _run(*args, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    body = (tmp_path / ".claude" / "agents" / "{}.md".format(SLUG)).read_text(encoding="utf-8")
    return agent_dir, json.loads(proc.stdout), body


def test_a_server_that_answers_turn_starts_leaves_the_turn_controls_to_each_turn(tmp_path):
    agent_dir, summary, body = _materialize(tmp_path, {"promptChannel": True, "turnStart": True})
    assert DEFAULT_NOTE not in body
    pull = json.loads((agent_dir / "pull.json").read_text())
    assert pull["channel"] == "api" and pull["turnControlsPerTurn"] is True
    assert summary["channel"] == "api" and summary["turnControlsPerTurn"] is True and summary["warnings"] == []


def test_an_older_server_keeps_the_default_controls_and_says_what_it_cannot_give(tmp_path):
    agent_dir, summary, body = _materialize(tmp_path, {"promptChannel": False, "turnStart": False})
    assert DEFAULT_NOTE in body and summary["turnControlsPerTurn"] is False
    warnings = " ".join(summary["warnings"])
    assert "cannot build the prompt for the api channel" in warnings
    assert "[Turn start]" in warnings and "get_agent_turn_start" in warnings


def test_memory_unavailable_is_reported(tmp_path):
    _, summary, _ = _materialize(tmp_path, {"promptChannel": True, "turnStart": True},
                                 prompt_extra={"memoryUnavailable": "This draft session has no memory access."})
    assert summary["memoryUnavailable"] == "This draft session has no memory access."
    assert "This draft session has no memory access." in summary["warnings"]


def test_live_thinking_is_named_as_not_shown_locally(tmp_path, monkeypatch):
    """An agent with Live thinking on: Soleon shows its thinking summary, a local run cannot
    (Claude Code returns the thinking blank, checked 2026-12-01), and the pull says so."""
    import _local_emulation_fixtures as fx
    deployed = json.loads(json.dumps(fx.DEPLOYED_CONFIG))
    deployed["loop"]["liveThinking"] = "on"
    monkeypatch.setattr(fx, "DEPLOYED_CONFIG", deployed)
    _, summary, _ = _materialize(tmp_path, {"promptChannel": True, "turnStart": True})
    assert any("Live thinking is on" in w and "cannot show it" in w for w in summary["warnings"])


def test_a_pull_without_a_support_record_behaves_as_before(tmp_path):
    agent_dir, summary, body = _materialize(tmp_path, None, channel=None)
    assert DEFAULT_NOTE in body and summary["warnings"] == [] and summary["channel"] is None


# ---------------------------------------------------------------------------
# The turn start (SubagentStart)
# ---------------------------------------------------------------------------

class _Client:
    def __init__(self, result=None, error=None, tools=("get_agent_turn_start",)):
        self.calls, self._result, self._error, self._tools = [], result, error, tools

    @staticmethod
    def _sleep(_s):
        raise AssertionError("a terminal envelope is not polled")

    def call_tool(self, name, args):
        self.calls.append((name, args))
        if self._error:
            raise self._error
        return {"state": "done", "result": self._result}

    def list_tools(self):
        return [{"name": n} for n in self._tools]


def _pulled(tmp_path, per_turn=True, channel="api"):
    agent_dir = tmp_path / ".soleon" / "agents" / SLUG
    agent_dir.mkdir(parents=True)
    (agent_dir / "pull.json").write_text(json.dumps({"slug": SLUG, "displayName": "Demo", "serverUrl": SERVER_URL,
                                                     "channel": channel, "turnControlsPerTurn": per_turn}))
    (agent_dir / "prompt.json").write_text(json.dumps({"state": "done", "result": {
        "prompt": "x", "turnControlsNote": DEFAULT_NOTE, "thinking": "swift"}}))
    return agent_dir


def _start(tmp_path, client, request="Make a flyer for Chipotle.", agent_id="a1", transcript=None):
    if request is not None:
        assert hooks.capture({"tool_name": "Agent", "cwd": str(tmp_path),
                              "tool_input": {"subagent_type": SLUG, "prompt": request}}, now=lambda: NOW - 5) == 0
    hook = {"agent_type": SLUG, "agent_id": agent_id, "cwd": str(tmp_path)}
    if transcript is not None:
        hook["agent_transcript_path"] = str(transcript)
    out = io.StringIO()
    assert hooks.start(hook, now=lambda: NOW, out=out, client_factory=lambda url: client) == 0
    return json.loads(out.getvalue())


RESULT = {"note": START_NOTE, "route": None, "directAnswer": None, "decisionAnswered": True, "escalation": 0.4,
          "turnControls": ["Effort level: THOROUGH"], "turnControlsNote": TURN_NOTE, "thinking": "swift",
          "modelRouter": False}


def test_the_turn_gets_the_platforms_turn_controls_and_note_after_the_request(tmp_path):
    agent_dir = _pulled(tmp_path)
    client = _Client(dict(RESULT))
    out = _start(tmp_path, client)
    context = out["hookSpecificOutput"]["additionalContext"].split("\n\n")
    assert context[0].startswith("Sent at: ")
    assert "\n\n".join(context[1:]) == TURN_NOTE + "\n\n" + START_NOTE
    assert "systemMessage" not in out
    name, args = client.calls[0]
    assert name == "get_agent_turn_start" and args["request"] == "Make a flyer for Chipotle."
    assert args["channel"] == "api" and args["history"] == [] and args["app_env"] == "dev"
    turn = json.loads((agent_dir / hooks.TURN_FILE_NAME).read_text())["turn"]
    assert args["turn"] == turn and len(args["conversation"]) == 24
    assert not (agent_dir / hooks.REQUEST_FILE).exists()  # consumed


def test_no_note_means_none_is_added(tmp_path):
    _pulled(tmp_path)
    out = _start(tmp_path, _Client(dict(RESULT, note=None)))
    assert "[Turn start]" not in out["hookSpecificOutput"]["additionalContext"]


def test_what_the_run_cannot_emulate_is_said_to_the_person(tmp_path):
    _pulled(tmp_path)
    out = _start(tmp_path, _Client(dict(RESULT, decisionAnswered=False, modelRouter=True, thinking="thorough",
                                        directAnswer={"id": "s1", "name": "Flyer Editor",
                                                      "tool": "flyer_editor_subagent"},
                                        route={"tool": "web_prompt", "arguments": {"prompt": "x"}})))
    msg = out["systemMessage"]
    assert "decision model gave no answer" in msg and "Model router" in msg
    assert "thinking level thorough" in msg and "keeps swift" in msg
    assert "Flyer Editor (flyer_editor_subagent)" in msg and "would call web_prompt" in msg
    # none of it reaches the agent
    assert "decision model" not in out["hookSpecificOutput"]["additionalContext"]


def test_a_server_without_turn_starts_is_a_visible_warning_never_a_made_up_note(tmp_path):
    _pulled(tmp_path)
    out = _start(tmp_path, _Client(error=ToolError("Unknown tool", {"error": "jsonrpc_error"}), tools=()))
    assert "does not answer a turn's start yet" in out["systemMessage"]
    assert "misses the platform's per-turn [Turn start] note" in out["systemMessage"]
    context = out["hookSpecificOutput"]["additionalContext"]
    assert "[Turn start]" not in context and DEFAULT_NOTE in context  # the platform's default controls only


def test_a_failed_turn_start_says_so(tmp_path):
    _pulled(tmp_path)
    out = _start(tmp_path, _Client(error=ToolError("boom", {"error": "op_failed"})))
    assert "this turn's start failed on the platform" in out["systemMessage"]


def test_a_request_that_cannot_be_read_is_said(tmp_path):
    _pulled(tmp_path)
    client = _Client(dict(RESULT))
    out = _start(tmp_path, client, request=None)
    assert "could not be read" in out["systemMessage"] and client.calls == []


def test_a_resumed_run_sends_its_message_and_the_conversation_before_it(tmp_path):
    _pulled(tmp_path)
    transcript = tmp_path / "agent-a1.jsonl"
    rows = [
        {"message": {"role": "user", "content": "Make a flyer for Chipotle."}},
        {"message": {"role": "assistant", "content": [{"type": "text", "text": "Reading the brief."},
                                                      {"type": "tool_use", "id": "t1", "name": "x", "input": {}}]}},
        {"message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}},
        {"message": {"role": "assistant", "content": [{"type": "text", "text": "Here are two options."}]}},
        {"isMeta": True, "message": {"role": "user", "content": "SubagentStart hook additional context: Sent at"}},
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    hooks.capture({"tool_name": "SendMessage", "cwd": str(tmp_path),
                   "tool_input": {"to": "a1", "message": "Make the headline bigger."}}, now=lambda: NOW - 5)
    client = _Client(dict(RESULT))
    _start(tmp_path, client, request=None, transcript=transcript)
    args = client.calls[0][1]
    assert args["request"] == "Make the headline bigger."
    assert args["history"] == [{"role": "user", "content": "Make a flyer for Chipotle."},
                               {"role": "assistant", "content": "Reading the brief.\nHere are two options."}]


@pytest.mark.parametrize("tool", ["Agent", "SendMessage"])
def test_a_request_another_hook_rewrote_is_asked_with_the_final_text(tmp_path, tool):
    """Claude Code runs every PreToolUse hook on the call's original input, so the capture holds what the
    model wrote. A hook that rewrites the request (Flyer Studio swaps its marker for the request) records
    the final text under the call's id, and the turn start asks with it (2026-12-01: the platform was asked
    about "FLYER-STUDIO-REQUEST:f3887051b2d8" and told the agent to ask a question first)."""
    _pulled(tmp_path)
    marker = "FLYER-STUDIO-REQUEST:f3887051b2d8 (exactly that text)"
    tool_input = ({"subagent_type": SLUG, "prompt": marker} if tool == "Agent" else {"to": "a1", "message": marker})
    hooks.capture({"tool_name": tool, "cwd": str(tmp_path), "tool_use_id": "toolu_01X",
                   "tool_input": tool_input}, now=lambda: NOW - 5)
    final_dir = tmp_path / ".soleon" / hooks.FINAL_REQUESTS_DIR
    final_dir.mkdir(parents=True)
    (final_dir / "toolu_01X.json").write_text(json.dumps({"request": "Make a flyer for Chipotle."}))
    client = _Client(dict(RESULT))
    _start(tmp_path, client, request=None)
    assert client.calls[0][1]["request"] == "Make a flyer for Chipotle."
    assert not (final_dir / "toolu_01X.json").exists()  # consumed


def test_a_stale_capture_takes_its_final_text_with_it_and_old_final_texts_are_pruned(tmp_path):
    """A final text no run took never stays: a stale capture deletes its own, and a capture prunes any
    older than a run's freshness window (a denied call, a capture a second spawn overwrote)."""
    import os
    agent_dir = _pulled(tmp_path)
    final_dir = tmp_path / ".soleon" / hooks.FINAL_REQUESTS_DIR
    final_dir.mkdir(parents=True)
    (agent_dir / hooks.REQUEST_FILE).write_text(json.dumps({"request": "old", "at": 1_000.0, "toolUseId": "toolu_S"}))
    (final_dir / "toolu_S.json").write_text(json.dumps({"request": "old final"}))
    client = _Client(dict(RESULT))
    out = _start(tmp_path, client, request=None)
    assert client.calls == [] and "could not be read" in out["systemMessage"]
    assert not (final_dir / "toolu_S.json").exists()
    orphan, fresh = final_dir / "toolu_old.json", final_dir / "toolu_new.json"
    for f in (orphan, fresh):
        f.write_text(json.dumps({"request": "x"}))
    os.utime(orphan, (NOW - hooks.REQUEST_FRESH_S - 60,) * 2)
    os.utime(fresh, (NOW - 5,) * 2)
    hooks.capture({"tool_name": "Agent", "cwd": str(tmp_path), "tool_use_id": "toolu_N",
                   "tool_input": {"subagent_type": SLUG, "prompt": "Make a flyer."}}, now=lambda: NOW)
    assert not orphan.exists() and fresh.exists()


def test_without_a_final_text_the_capture_is_the_request(tmp_path):
    _pulled(tmp_path)
    hooks.capture({"tool_name": "Agent", "cwd": str(tmp_path), "tool_use_id": "toolu_02Y",
                   "tool_input": {"subagent_type": SLUG, "prompt": "Make a flyer for Chipotle."}}, now=lambda: NOW - 5)
    client = _Client(dict(RESULT))
    _start(tmp_path, client, request=None)
    assert client.calls[0][1]["request"] == "Make a flyer for Chipotle."


def _conversation(agent_dir):
    return json.loads((agent_dir / ".local-conversation.json").read_text(encoding="utf-8"))


def test_a_new_run_is_a_new_conversation_even_right_after_another(tmp_path):
    """Each new conversation on the platform is its own session: a new run never continues the last
    run's conversation (2026-12-01: three Flyer Studio designs in a row shared one platform session)."""
    import time as _time
    agent_dir = _pulled(tmp_path)
    (agent_dir / ".local-conversation.json").write_text(json.dumps({"conversation": "c" * 24,
                                                                     "lastCallAt": _time.time() - 30}))
    client = _Client(dict(RESULT))
    _start(tmp_path, client)
    new = client.calls[0][1]["conversation"]
    assert new != "c" * 24 and len(new) == 24 and _conversation(agent_dir)["conversation"] == new


def test_a_conversation_an_app_prepared_for_the_next_run_is_taken_once(tmp_path):
    """An app that warms the run's platform session while Claude Code starts names the conversation it
    warmed (`nextRun`); the new run takes it, and the mark is gone afterwards."""
    import time as _time
    agent_dir = _pulled(tmp_path)
    (agent_dir / ".local-conversation.json").write_text(json.dumps({"conversation": "w" * 24, "nextRun": True,
                                                                     "lastCallAt": _time.time()}))
    client = _Client(dict(RESULT))
    _start(tmp_path, client)
    assert client.calls[0][1]["conversation"] == "w" * 24
    assert "nextRun" not in _conversation(agent_dir)


def test_a_resumed_run_keeps_its_conversation(tmp_path):
    import time as _time
    agent_dir = _pulled(tmp_path)
    (agent_dir / ".local-conversation.json").write_text(json.dumps({"conversation": "r" * 24,
                                                                     "lastCallAt": _time.time() - 30}))
    transcript = tmp_path / "agent-a1.jsonl"
    transcript.write_text(json.dumps({"message": {"role": "user", "content": "Make a flyer."}}) + "\n"
                          + json.dumps({"message": {"role": "user", "content": "Make the headline bigger."}}) + "\n")
    client = _Client(dict(RESULT))
    _start(tmp_path, client, request=None, transcript=transcript)
    assert client.calls[0][1]["conversation"] == "r" * 24


def test_a_stale_capture_is_not_this_runs_request(tmp_path):
    agent_dir = _pulled(tmp_path)
    (agent_dir / hooks.REQUEST_FILE).write_text(json.dumps({"request": "old", "at": 1_000.0}))
    client = _Client(dict(RESULT))
    out = _start(tmp_path, client, request=None)
    assert client.calls == [] and "could not be read" in out["systemMessage"]


def test_a_copy_that_keeps_its_controls_in_the_prompt_says_when_the_turns_differ(tmp_path):
    _pulled(tmp_path, per_turn=False)
    out = _start(tmp_path, _Client(dict(RESULT)))
    context = out["hookSpecificOutput"]["additionalContext"]
    assert TURN_NOTE not in context and START_NOTE in context
    assert "Turn Controls on the platform differ" in out["systemMessage"]


def test_capture_ignores_agents_that_are_not_pulled(tmp_path):
    (tmp_path / ".soleon" / "agents").mkdir(parents=True)
    hooks.capture({"tool_name": "Agent", "cwd": str(tmp_path),
                   "tool_input": {"subagent_type": "Explore", "prompt": "find x"}})
    assert not (tmp_path / ".soleon" / "agents" / "Explore").exists()


def test_the_hooks_wire_the_capture_and_give_the_start_time_to_ask():
    data = json.loads((PLUGIN / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    pre = data["hooks"]["PreToolUse"]
    captures = [e for e in pre if "soleon_turn_hooks.py\" capture" in e["hooks"][0]["command"]]
    assert sorted(e["matcher"] for e in captures) == ["Agent|Task", "SendMessage"]
    assert data["hooks"]["SubagentStart"][0]["hooks"][0]["timeout"] >= 120


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------

def _transcript(path, *texts):
    rows = [{"message": {"role": role, "content": text}} for role, text in texts]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_two_runs_started_at_once_each_send_their_own_request(tmp_path):
    """Claude Code writes a spawn's prompt to the run's own transcript before SubagentStart: that wins over the
    one capture file per agent, which the second spawn overwrote."""
    _pulled(tmp_path)
    for text in ("REQUEST A", "REQUEST B"):
        hooks.capture({"tool_name": "Agent", "cwd": str(tmp_path),
                       "tool_input": {"subagent_type": SLUG, "prompt": text}}, now=lambda: NOW - 5)
    sent = []
    for agent_id, text in (("aA", "REQUEST A"), ("aB", "REQUEST B")):
        client = _Client(dict(RESULT))
        _start(tmp_path, client, request=None, agent_id=agent_id,
               transcript=_transcript(tmp_path / (agent_id + ".jsonl"), ("user", text)))
        sent.append((client.calls[0][1]["request"], client.calls[0][1]["history"]))
    assert sent == [("REQUEST A", []), ("REQUEST B", [])]


def test_a_message_to_a_running_agent_never_becomes_a_later_runs_request(tmp_path):
    _pulled(tmp_path)
    hooks.capture({"tool_name": "SendMessage", "cwd": str(tmp_path),
                   "tool_input": {"to": SLUG, "message": "OLD MID-RUN MSG"}}, now=lambda: NOW - 60)
    client = _Client(dict(RESULT))
    _start(tmp_path, client, request=None, agent_id="aNew",
           transcript=_transcript(tmp_path / "aNew.jsonl", ("user", "NEW PROMPT")))
    assert client.calls[0][1]["request"] == "NEW PROMPT" and client.calls[0][1]["history"] == []


def test_a_slow_platform_is_bounded_and_the_default_controls_still_reach_the_agent(tmp_path, monkeypatch):
    import threading
    _pulled(tmp_path)
    gate = threading.Event()

    class _Slow(_Client):
        def call_tool(self, name, args):
            gate.wait(5)
            return {"state": "done", "result": dict(RESULT)}
    monkeypatch.setattr(hooks, "TURN_START_WAIT_S", 0.2)
    out = _start(tmp_path, _Slow())
    gate.set()
    assert "did not answer this turn's start within" in out["systemMessage"]
    assert DEFAULT_NOTE in out["hookSpecificOutput"]["additionalContext"]


def test_an_unexpected_answer_still_gives_the_default_controls(tmp_path, monkeypatch):
    _pulled(tmp_path)
    monkeypatch.setattr(hooks, "turn_start_context", lambda *a, **k: (_ for _ in ()).throw(KeyError("call_id")))
    out = _start(tmp_path, _Client(dict(RESULT)))
    assert DEFAULT_NOTE in out["hookSpecificOutput"]["additionalContext"]
    assert "could not be read (KeyError" in out["systemMessage"]


def test_no_turn_start_under_a_local_extraction_job(tmp_path):
    agent_dir = _pulled(tmp_path)
    (agent_dir / hooks.EXTRACTION_FILE).write_text(json.dumps({"callId": "c", "jobId": "j"}))
    client = _Client(dict(RESULT))
    out = _start(tmp_path, client)
    assert client.calls == [] and "systemMessage" not in out


def test_a_cut_request_is_said(tmp_path):
    _pulled(tmp_path)
    client = _Client(dict(RESULT))
    out = _start(tmp_path, client, request="x" * 40_000)
    assert len(client.calls[0][1]["request"]) == hooks.TURN_START_TEXT_MAX
    assert "longer than the platform's 32,000 characters" in out["systemMessage"]


def test_a_copy_that_cannot_tell_what_the_server_gives_says_so(tmp_path):
    agent_dir = make_pulled_dir(tmp_path)
    proc = _run("materialize", "--slug", SLUG, "--dir", str(agent_dir), "--server-url", SERVER_URL, "--model",
                "sonnet", "--plugin-root", str(PLUGIN), "--channel", "api", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "could not be read" in " ".join(json.loads(proc.stdout)["warnings"])


def test_a_copy_without_a_channel_on_a_server_that_builds_one_says_to_pull_again(tmp_path):
    _, summary, _ = _materialize(tmp_path, {"promptChannel": True, "turnStart": True}, channel=None)
    assert "emulates no channel" in " ".join(summary["warnings"])
