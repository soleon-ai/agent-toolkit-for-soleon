#!/usr/bin/env python3
"""SubagentStart / SubagentStop hooks: one run of a pulled agent's subagent
becomes ONE turn on the platform trace — the prompt it received, every tool
call it made, and its final answer — instead of a bare list of tool calls.

Wired by the plugin's `hooks/hooks.json`:

    python3 soleon_turn_hooks.py start   # SubagentStart
    python3 soleon_turn_hooks.py stop    # SubagentStop

Both read the hook payload on stdin and exit 0 immediately when the subagent
is not a pulled Soleon agent (no `<cwd>/.soleon/agents/<agent_type>/` dir),
so every other subagent in the project is untouched.

`start` mints a turn id and writes `<agent dir>/.local-turn.json`
(`{turn, agentId, startedAt, source: "hook"}`). The agent's inline tool
server (`soleon_agent_tools_mcp.py`) adopts that id on its first call, so the
platform files every tool call of this run under the same TURN row.

`stop` reads the subagent's own transcript (`agent_transcript_path`), takes
the prompt (the first user message), the answer (`last_assistant_message`),
the tool calls it made — the ones served locally (workspace tools, anything
not routed through the platform) become steps of the turn; the platform-run
ones are already steps — and sends `record_agent_turn`. The platform then
shows the turn as: prompt, tool steps, answer.

Before that, `stop` has Soleon run the agent's own check on the reply
(`check_agent_reply`, soleon_reply_check.py), as a platform turn's reply is
checked before the person sees it: a reply the check sends back is held with
the platform's note, and the turn goes on.

A failed record never blocks the session: the reason goes to stderr and to
the user as a systemMessage (exit 0). Token handling is
`soleon_mcp_client.py`'s (Claude Code's own OAuth token; never logged).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from soleon_agent_tools_mcp import (  # noqa: E402
    EXTRACTION_FILE,
    TURN_FILE_NAME,
    ConversationTracker,
    await_control,
    extraction_args,
    mint_turn_id,
)
import soleon_local_run  # noqa: E402
import soleon_reply_check  # noqa: E402
from soleon_mcp_client import (  # noqa: E402
    DEFAULT_SERVER_URL,
    SoleonClientError,
    SoleonMcpClient,
    describe_error,
    is_platform_error,
)

EXIT_OK = 0

#: The tool servers a pulled agent's file declares inline (pull_agent.py).
PLATFORM_TOOL_PREFIX = "mcp__soleon-agent-tools__"
LOCAL_TOOL_PREFIX = "mcp__soleon-workspace__"

#: Caps mirrored from the platform's turn_record (its own limits are higher;
#: these keep the report a summary and the SQS envelope well under 256 KiB).
TEXT_MAX = 32_000
STEP_RESULT_MAX = 4_000
STEP_ARGS_MAX = 4_000
STEPS_MAX = 60


def _stderr(msg: str) -> None:
    sys.stderr.write(msg.rstrip("\n") + "\n")
    sys.stderr.flush()


def read_hook_input(stream=None) -> Dict[str, Any]:
    raw = (stream or sys.stdin).read()
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def agent_dir_of(hook: Dict[str, Any]) -> Optional[Path]:
    """`<cwd>/.soleon/agents/<agent_type>` when this subagent is a pulled
    Soleon agent, else None (the hook must be free for every other agent)."""
    agent_type = hook.get("agent_type")
    cwd = hook.get("cwd") or os.getcwd()
    if not isinstance(agent_type, str) or not agent_type or "/" in agent_type or agent_type.startswith("."):
        return None
    candidate = Path(cwd) / ".soleon" / "agents" / agent_type
    if not (candidate / "pull.json").is_file():
        return None
    import soleon_owner
    if not soleon_owner.acts_on(candidate):
        return None  # pulled with another enabled copy of this plugin: that copy's hook records the turn
    return candidate


# ---------------------------------------------------------------------------
# start
# ---------------------------------------------------------------------------

def agent_time_zone(agent_dir: Optional[Path]) -> str:
    """The agent's own time zone (``agents.defaults.timezone`` in its config, an IANA name), or ""."""
    if agent_dir is None:
        return ""
    try:
        config = json.loads((agent_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    defaults = ((config.get("agents") or {}).get("defaults") or {}) if isinstance(config, dict) else {}
    zone = defaults.get("timezone") if isinstance(defaults, dict) else None
    return zone.strip() if isinstance(zone, str) else ""


def sent_at_line(when: Optional[datetime] = None, zone: str = "") -> str:
    """The platform's ``Sent at:`` line, exactly as maverick writes it at the top of every user message
    (`maverick/utils/helpers.py::current_time_str` with the agent's ``timezone``, server.py): in the
    agent's time zone, named by its IANA name; with none set, the container's clock, which is UTC
    ("(UTC, UTC+00:00)"). Never this machine's zone: the platform agent never sees it.

    A name that is not a time zone is what the platform writes for one: its UTC clock under that name.
    With no zone database here (Windows without the `tzdata` package) a real zone cannot be told from a
    wrong one, so the line is written in UTC under "UTC" rather than at a wrong offset under the zone's
    name."""
    moment = when or datetime.now(timezone.utc)
    tz = None
    tz_name = "UTC"
    if zone:
        try:
            from zoneinfo import ZoneInfo, available_timezones
            try:
                tz = ZoneInfo(zone)
                tz_name = zone
            except Exception:  # noqa: BLE001 — ZoneInfoNotFoundError, ValueError
                if available_timezones():  # a zone database is here: the name is not a zone
                    tz_name = zone
        except ImportError:  # Python 3.8: no zoneinfo
            pass
    now = moment.astimezone(tz if tz is not None else timezone.utc)
    offset = now.strftime("%z")
    offset_fmt = "{}:{}".format(offset[:3], offset[3:]) if len(offset) == 5 else offset
    return "Sent at: {} ({}, UTC{})".format(now.strftime("%Y-%m-%d %H:%M:%S (%A)"), tz_name, offset_fmt)


#: Where the PreToolUse capture keeps the request a pulled agent's run was started or resumed with
#: (Claude Code gives a SubagentStart hook no prompt): <agent dir>/REQUEST_FILE for a new run of that
#: agent, and <project>/.soleon/REQUESTS_DIR/<to>.json for a message sent to a running or finished one
#: (REQUESTS_DIR also holds FINAL_REQUESTS_DIR, below).
REQUEST_FILE = ".local-request.json"
REQUESTS_DIR = ".local-requests"
#: A captured request older than this belongs to an earlier run.
REQUEST_FRESH_S = 15 * 60
#: The earlier conversation a turn start carries (the platform's cap).
TURN_START_HISTORY_MAX = 40
TURN_START_TEXT_MAX = 32_000
#: Where a PreToolUse hook that REWRITES a pulled agent's request (an app's own hook) records the final
#: text, as <project>/.soleon/FINAL_REQUESTS_DIR/<tool_use_id>.json = {"request": <text>}: Claude Code runs
#: every PreToolUse hook on the call's original input, so the capture alone holds what the model wrote.
FINAL_REQUESTS_DIR = ".local-requests/final"


def _safe_key(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text)[:120]


def capture(hook: Dict[str, Any], now=None) -> int:
    """PreToolUse (Agent / Task / SendMessage): keep the request a pulled agent's run gets, for its
    SubagentStart hook. Never blocks the call."""
    now = now or time.time
    tool_input = hook.get("tool_input") if isinstance(hook.get("tool_input"), dict) else {}
    cwd = Path(hook.get("cwd") or os.getcwd())
    agents = cwd / ".soleon" / "agents"
    if not agents.is_dir():
        return EXIT_OK
    if hook.get("tool_name") == "SendMessage":
        target, text = tool_input.get("to"), tool_input.get("message")
    else:
        target, text = tool_input.get("subagent_type"), tool_input.get("prompt")
    if not isinstance(target, str) or not target or not isinstance(text, str) or not text.strip():
        return EXIT_OK
    _prune_final_requests(cwd / ".soleon" / FINAL_REQUESTS_DIR, now())
    record = json.dumps({"request": text, "at": now(), "to": target,
                         "toolUseId": hook.get("tool_use_id") if isinstance(hook.get("tool_use_id"), str) else None})
    try:
        if (agents / target / "pull.json").is_file():
            import soleon_owner
            if soleon_owner.acts_on(agents / target):  # once, by the copy the agent was pulled with
                (agents / target / REQUEST_FILE).write_text(record, encoding="utf-8")
        if hook.get("tool_name") == "SendMessage":
            # A message to a running or finished agent names it by its name or its agent id.
            (cwd / ".soleon" / REQUESTS_DIR).mkdir(parents=True, exist_ok=True)
            (cwd / ".soleon" / REQUESTS_DIR / (_safe_key(target) + ".json")).write_text(record, encoding="utf-8")
    except OSError as exc:
        _stderr("soleon: could not keep the request for the agent's turn start: {}".format(exc))
    return EXIT_OK


def _take_request(path: Path, now: float) -> Optional[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        path.unlink()
    except OSError:
        pass
    if not isinstance(data, dict):
        return None
    # Taken (and deleted) whatever the capture's age: a stale capture's final text is no run's request.
    final = _take_final_request(path, data.get("toolUseId"))
    if not isinstance(data.get("request"), str):
        return None
    at = data.get("at")
    if not isinstance(at, (int, float)) or now - at > REQUEST_FRESH_S:
        return None
    return final if final is not None else data["request"]


def _prune_final_requests(final_dir: Path, now: float) -> None:
    """Delete final texts no run took (a call that was denied or never started a run, or a capture that
    was overwritten by a second spawn of the same agent): older than REQUEST_FRESH_S, they are no run's."""
    try:
        entries = list(final_dir.glob("*.json"))
    except OSError:
        return
    for entry in entries:
        try:
            if now - entry.stat().st_mtime > REQUEST_FRESH_S:
                entry.unlink()
        except OSError:
            pass


def _take_final_request(capture_path: Path, tool_use_id: Any) -> Optional[str]:
    """The text another PreToolUse hook rewrote this call's request to (FINAL_REQUESTS_DIR), or None."""
    if not isinstance(tool_use_id, str) or not tool_use_id:
        return None
    # The capture sits at <project>/.soleon/agents/<slug>/REQUEST_FILE or <project>/.soleon/REQUESTS_DIR/<to>.json.
    soleon = next((p for p in capture_path.parents if p.name == ".soleon"), None)
    if soleon is None:
        return None
    final = soleon / FINAL_REQUESTS_DIR / (_safe_key(tool_use_id) + ".json")
    try:
        data = json.loads(final.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        final.unlink()
    except OSError:
        pass
    return data["request"] if isinstance(data, dict) and isinstance(data.get("request"), str) else None


def subagent_transcript(hook: Dict[str, Any]) -> Optional[Path]:
    """The subagent's own transcript (`<session>/subagents/agent-<id>.jsonl` next to the parent's)."""
    explicit = hook.get("agent_transcript_path")
    if isinstance(explicit, str) and explicit:
        return Path(explicit)
    parent, agent_id = hook.get("transcript_path"), hook.get("agent_id")
    if not isinstance(parent, str) or not parent or not isinstance(agent_id, str) or not agent_id:
        return None
    base = Path(parent)
    return base.with_suffix("") / "subagents" / "agent-{}.jsonl".format(agent_id)


def conversation_messages(records: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """The run's conversation as {role, content} messages: the person's messages and the agent's
    replies, never tool calls, tool results or hook context."""
    out: List[Dict[str, str]] = []
    for rec in records:
        if rec.get("isMeta"):
            continue
        msg = rec["message"]
        role, content = msg.get("role"), msg.get("content")
        if role == "user" and isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            continue
        text = _text_of(content).strip()
        if role not in ("user", "assistant") or not text or text.startswith("SubagentStart hook additional context"):
            continue
        if out and out[-1]["role"] == role == "assistant":
            out[-1]["content"] = out[-1]["content"] + "\n" + text
            continue
        out.append({"role": role, "content": text})
    for m in out:
        m["content"] = m["content"][:TURN_START_TEXT_MAX]
    return out


def request_and_history(agent_dir: Path, hook: Dict[str, Any], now: float
                        ) -> Tuple[Optional[str], List[Dict[str, str]], bool]:
    """`(request, history, cut)`: the request this run starts with, the conversation before it (last 40
    messages) and whether either was cut to the platform's 32,000 characters.

    The run's own transcript is the truth when it holds the request: its trailing user message IS what the
    agent got. Claude Code writes a NEW run's transcript only after this hook has run (2026-12-01, a 5 s
    wait found none), so a new run's request comes from the PreToolUse capture: first a message sent to
    this very agent id, then a spawn of this agent when there is no transcript at all. A capture holds the
    call's input as the model wrote it; when another PreToolUse hook rewrote it (Flyer Studio swaps its
    request marker for the request), that hook records the final text under the call's id
    (FINAL_REQUESTS_DIR), and the final text is the request."""
    request = None
    history: List[Dict[str, str]] = []
    path = subagent_transcript(hook)
    have_transcript = path is not None and path.is_file()
    if have_transcript:
        try:
            history = conversation_messages(load_transcript(str(path)))
        except OSError:
            history, have_transcript = [], False
    if history and history[-1]["role"] == "user":
        request = history.pop()["content"]
    agent_id = hook.get("agent_id")
    by_id = (Path(hook.get("cwd") or os.getcwd()) / ".soleon" / REQUESTS_DIR / (_safe_key(agent_id) + ".json")
             if isinstance(agent_id, str) and agent_id else None)
    captured = _take_request(by_id, now) if by_id is not None else None
    spawned = _take_request(agent_dir / REQUEST_FILE, now)
    if request is None:
        request = captured if captured is not None else (spawned if not have_transcript else None)
    cut = (request is not None and len(request) > TURN_START_TEXT_MAX) or any(
        len(m["content"]) >= TURN_START_TEXT_MAX for m in history)
    return (request[:TURN_START_TEXT_MAX] if request is not None else None), history[-TURN_START_HISTORY_MAX:], cut


#: How long a turn start may take (the SubagentStart hook's timeout is 180 s).
TURN_START_WAIT_S = 120.0

MISSES_NOTE = ("this local run misses the platform's per-turn [Turn start] note and this turn's own Turn "
               "Controls")
#: How long the check of a reply may take: the SubagentStop hook also fetches the turn's files and records it.
REPLY_CHECK_WAIT_S = 60.0


def ask_platform(client, slug: str, tool: str, args: Dict[str, Any], wait_s: float
                 ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """`(result, None)` of a platform op that answers a hook, or `(None, why there is none)`. Bounded well inside
    the hook's own timeout: Claude Code kills a hook that runs over, and then everything else it had to say or do
    would be lost, with nothing said."""
    answer: Dict[str, Any] = {}

    def ask() -> None:
        try:
            answer["envelope"] = await_control(client, slug, client.call_tool(tool, args),
                                               app_env=args["app_env"], interval_s=1.0)
        except SoleonClientError as exc:
            answer["why"] = ("this server has no {} yet".format(tool) if _server_lacks(client, tool)
                             else "it failed on the platform ({})".format(exc))
        except Exception as exc:  # noqa: BLE001 — told to the person, never raised into the hook
            answer["why"] = "it failed on the platform ({}: {})".format(type(exc).__name__, exc)

    worker = threading.Thread(target=ask, daemon=True, name="soleon-" + tool)
    worker.start()
    worker.join(wait_s)
    if worker.is_alive():
        return None, "the platform did not answer within {} s".format(int(wait_s))
    if "why" in answer:
        return None, answer["why"]
    envelope = answer.get("envelope")
    if not isinstance(envelope, dict) or is_platform_error(envelope) or envelope.get("state") != "done" \
            or not isinstance(envelope.get("result"), dict):
        return None, "it failed on the platform ({})".format(
            describe_error(envelope) if isinstance(envelope, dict) else str(envelope))
    return envelope["result"], None


#: The person's request rides each platform tool call of the turn (`request`), at most this long.
REQUEST_ARG_MAX = 12_000


def turn_budget(result: Dict[str, Any]) -> Optional[int]:
    """The turn's WORKING budget from a turn-start answer: `budget.workingBudget`
    (the shape the platform stamps on its TURN row), or a top-level
    `workingBudget`. None when the answer carries neither (servers before it)."""
    block = result.get("budget") if isinstance(result.get("budget"), dict) else result
    raw = block.get("workingBudget")
    return int(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0 else None


def turn_start_context(agent_dir: Path, hook: Dict[str, Any], turn: str, now: float,
                       client_factory=SoleonMcpClient, info: Optional[Dict[str, Any]] = None
                       ) -> Tuple[List[str], List[str]]:
    """What the platform's loop adds at the start of this turn (get_agent_turn_start): `(context, messages)`.
    `context` goes to the agent after its request, as a live turn adds it: the turn's Turn Controls note
    (when the pull leaves them to each turn) and its [Turn start] note. `messages` are for the person, never
    the agent: what this run cannot emulate or could not get. Nothing is invented locally: a note the
    platform did not give is not given."""
    try:
        pull = json.loads((agent_dir / "pull.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pull = {}
    try:
        prompt = json.loads((agent_dir / "prompt.json").read_text(encoding="utf-8"))
        prompt = prompt.get("result", prompt) if isinstance(prompt, dict) else {}
    except (OSError, ValueError):
        prompt = {}
    per_turn = pull.get("turnControlsPerTurn") is True
    default_note = str((prompt or {}).get("turnControlsNote") or "").strip()
    default_thinking = (prompt or {}).get("thinking")
    # Without the turn's answer the default-effort note still reaches the agent (the platform's own text).
    fallback = [default_note] if per_turn and default_note else []
    display = str(pull.get("displayName") or pull.get("slug") or agent_dir.name)
    slug = str(pull.get("slug") or agent_dir.name)
    if (agent_dir / EXTRACTION_FILE).exists():
        # A local knowledge-base extraction job: its calls run on the job's own session, not a channel's turn
        # (the platform refuses a channel there too), so no turn start is asked for it.
        _stderr("soleon: under a local extraction job; no turn start is asked")
        return fallback, []
    request, history, cut = request_and_history(agent_dir, hook, now)
    if request is None:
        return fallback, ["Soleon: {}'s request for this run could not be read, so {}.".format(display, MISSES_NOTE)]
    kept = {"turn": turn, "request": request, "history": history, "channel": pull.get("channel")}
    soleon_reply_check.open_turn(agent_dir, **kept)
    if info is not None:
        info["request"] = request
    args: Dict[str, Any] = {"slug": slug, "app_env": str(pull.get("appEnv") or "dev"), "request": request,
                            "history": history, "turn": turn,
                            "conversation": ConversationTracker(str(agent_dir / ".local-conversation.json")).current(),
                            **soleon_local_run.user_argument()}
    if pull.get("channel"):
        args["channel"] = pull["channel"]
    try:
        client = client_factory(str(pull.get("serverUrl") or DEFAULT_SERVER_URL))
    except SoleonClientError as exc:
        return fallback, ["Soleon: could not reach Soleon for this turn's start ({}), so {}.".format(exc, MISSES_NOTE)]
    result, why = ask_platform(client, slug, "get_agent_turn_start", args, TURN_START_WAIT_S)
    if result is None:
        return fallback, ["Soleon: this turn's start was not answered: {}. So {}.".format(why, MISSES_NOTE)]
    soleon_reply_check.open_turn(agent_dir, escalation=result.get("escalation"), **kept)
    if info is not None and turn_budget(result) is not None:
        info["workingBudget"] = turn_budget(result)
    context: List[str] = []
    messages: List[str] = []
    if cut:
        messages.append("Soleon: this run's request or conversation is longer than the platform's 32,000 "
                        "characters a message; the turn start was asked with it cut there.")
    turn_note = str(result.get("turnControlsNote") or "").strip()
    if per_turn:
        context.append(turn_note or default_note)
    elif turn_note and default_note and turn_note != default_note:
        messages.append("Soleon: this turn's Turn Controls on the platform differ from the ones in the pulled "
                        "prompt (the request moves the effort band); this copy keeps the pulled ones until it is "
                        "pulled again (/pull-agent) from a server that answers turn starts.")
    note = result.get("note")
    if isinstance(note, str) and note.strip():
        context.append(note.strip())
    if result.get("thinking") and default_thinking and result["thinking"] != default_thinking:
        messages.append("Soleon: on the platform this turn would run at thinking level {}; the local run keeps {} "
                        "(Claude Code fixes a subagent's level when it is pulled).".format(
                            result["thinking"], default_thinking))
    if result.get("decisionAnswered") is False:
        messages.append("Soleon: the agent's decision model gave no answer for this turn's start, so its "
                        "[Turn start] note is missing for that reason, not because of the request.")
    if result.get("modelRouter") is True:
        messages.append("Soleon: this agent uses the Model router, which picks a platform turn's effort; this "
                        "turn's controls are the complexity heuristic's, not the router's.")
    direct = result.get("directAnswer")
    if isinstance(direct, dict) and direct:
        messages.append("Soleon: on the platform this turn would be answered on its own by the configured subagent "
                        "{} ({}); the local run starts the agent instead.".format(
                            direct.get("name") or direct.get("id"), direct.get("tool")))
    route = result.get("route")
    if isinstance(route, dict) and route.get("tool"):
        messages.append("Soleon: on the platform this turn's first step would call {} for the request.".format(
            route["tool"]))
    return [c for c in context if c], messages


def default_controls(agent_dir: Path) -> List[str]:
    """The pulled default-effort Turn Controls note, when the prompt leaves the controls to each turn."""
    try:
        pull = json.loads((agent_dir / "pull.json").read_text(encoding="utf-8"))
        prompt = json.loads((agent_dir / "prompt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    prompt = prompt.get("result", prompt) if isinstance(prompt, dict) else {}
    note = str((prompt or {}).get("turnControlsNote") or "").strip()
    return [note] if note and isinstance(pull, dict) and pull.get("turnControlsPerTurn") is True else []


def _server_lacks(client, tool: str) -> bool:
    try:
        return not any(t.get("name") == tool for t in client.list_tools())
    except Exception:  # noqa: BLE001 — unknown: reported as a failure, not as a missing tool
        return False


def _write_turn_file(agent_dir: Path, record: Dict[str, Any]) -> None:
    """Rewrite the turn file whole (its readers never see half of it)."""
    path = agent_dir / TURN_FILE_NAME
    tmp = path.with_name("{}.{}.tmp".format(path.name, os.getpid()))
    try:
        tmp.write_text(json.dumps(record), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(str(tmp), str(path))
                return
            except PermissionError:  # Windows: a reader has it open for milliseconds
                if attempt == 19:
                    raise
                time.sleep(0.005 * (attempt + 1))
    except OSError as exc:
        _stderr("soleon: could not record the turn's request: {}".format(exc))


def start(hook: Dict[str, Any], now=None, out=None, client_factory=SoleonMcpClient) -> int:
    agent_dir = agent_dir_of(hook)
    if agent_dir is None:
        return EXIT_OK
    now = now or time.time
    record = {"turn": mint_turn_id(), "agentId": hook.get("agent_id"), "startedAt": now(), "source": "hook"}
    soleon_reply_check.forget(agent_dir)
    try:
        (agent_dir / TURN_FILE_NAME).write_text(json.dumps(record), encoding="utf-8")
    except OSError as exc:
        _stderr("soleon: could not write the turn file: {}".format(exc))
    # On Soleon every user message opens with a "Sent at:" line, and agents rely on it: the code tool's
    # request_id takes its time, a skill names a job's folder by it. A local run had no such line, so the agent
    # guessed a time or made digits up, which repeat from one run to the next (flyer-builder 2026-11-27: three
    # builds refused as "Request ID already belongs to different code or scope"). Give the subagent the same
    # line before its first prompt (SubagentStart additionalContext reaches the subagent's own context).
    context = [sent_at_line(datetime.fromtimestamp(now(), timezone.utc), agent_time_zone(agent_dir))]
    # Then what the platform's loop adds at the start of the turn for this request (its [Turn start] note and
    # the turn's Turn Controls); what cannot be had is said to the person, never made up.
    info: Dict[str, Any] = {}
    try:
        extra, messages = turn_start_context(agent_dir, hook, record["turn"], now(), client_factory, info)
    except Exception as exc:  # noqa: BLE001 — the run still starts, and the person is told why the note is missing
        extra, messages = default_controls(agent_dir), ["Soleon: this turn's start could not be read ({}: {}), so {}.".format(
            type(exc).__name__, exc, MISSES_NOTE)]
    if info:
        # The turn's request (sent with each platform tool call as `request`, so the platform judges a write
        # against what the person asked, as it does on a live turn) and its working budget (the message
        # budget's line for this turn, soleon_message_budget.budget_of) go beside the turn id.
        if isinstance(info.get("request"), str):
            record["request"] = info["request"][:REQUEST_ARG_MAX]
        if info.get("workingBudget"):
            record["workingBudget"] = info["workingBudget"]
        _write_turn_file(agent_dir, record)
    context += extra
    output: Dict[str, Any] = {"hookSpecificOutput": {"hookEventName": "SubagentStart",
                                                     "additionalContext": "\n\n".join(context)}}
    if messages:
        output["systemMessage"] = "\n".join(messages)
        for m in messages:
            _stderr(m)
    (out or sys.stdout).write(json.dumps(output) + "\n")
    return EXIT_OK


# ---------------------------------------------------------------------------
# stop — transcript → turn record
# ---------------------------------------------------------------------------

def _iso(ts: Any) -> Optional[str]:
    """Claude Code stamps `2026-09-19T16:50:58.375Z`; the platform stores
    `+00:00` offsets — normalise so a turn's duration parses either way."""
    if not isinstance(ts, str) or not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return ""


def load_transcript(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if soleon_local_run.is_message(rec):
                records.append(rec)
    return records


def turn_from_transcript(records: List[Dict[str, Any]], last_assistant_message: Optional[str] = None) -> Dict[str, Any]:
    """The turn a subagent transcript describes: prompt, answer, timing, the
    locally-run tool calls (as steps) and every tool name used. A continued
    conversation keeps its earlier turns, and those were recorded when they
    ended: only what follows the newest request is this turn."""
    records = records[soleon_reply_check.request_index(records):]
    prompt = ""
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    tools_used: List[str] = []
    steps: List[Dict[str, Any]] = []
    pending: Dict[str, Dict[str, Any]] = {}
    last_text = ""
    for rec in records:
        msg = rec["message"]
        role = msg.get("role")
        ts = rec.get("timestamp")
        if started_at is None and ts:
            started_at = _iso(ts)
        if ts:
            completed_at = _iso(ts) or completed_at
        content = msg.get("content")
        if role == "user":
            if not prompt and not any(isinstance(b, dict) and b.get("type") == "tool_result"
                                      for b in (content if isinstance(content, list) else [])):
                prompt = _text_of(content)
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    step = pending.pop(str(block.get("tool_use_id")), None)
                    if step is None:
                        continue
                    result_text = _text_of(block.get("content"))
                    step["result"] = result_text[:STEP_RESULT_MAX]
                    step["completed_at"] = _iso(ts)
                    if block.get("is_error"):
                        step["status"] = "error"
                        step["error"] = result_text[:2000]
                    if not step.pop("_platform"):
                        steps.append(step)
        elif role == "assistant":
            text = _text_of(content)
            if text.strip():
                last_text = text
            for block in content if isinstance(content, list) else []:
                if not (isinstance(block, dict) and block.get("type") == "tool_use"):
                    continue
                full = str(block.get("name") or "")
                if full.startswith(PLATFORM_TOOL_PREFIX):
                    name, platform = full[len(PLATFORM_TOOL_PREFIX):], True
                elif full.startswith(LOCAL_TOOL_PREFIX):
                    name, platform = full[len(LOCAL_TOOL_PREFIX):], False
                else:
                    name, platform = full, False
                if name and name not in tools_used:
                    tools_used.append(name)
                args = block.get("input") if isinstance(block.get("input"), dict) else {}
                args_json = json.dumps(args, default=str)
                if len(args_json) > STEP_ARGS_MAX:
                    args = {"_truncated": args_json[:STEP_ARGS_MAX]}
                pending[str(block.get("id"))] = {
                    "name": name, "args": args, "result": "", "status": "success",
                    "started_at": _iso(ts), "_platform": platform,
                }
    # a call the transcript never answered (the run was cut short)
    for step in pending.values():
        if not step.pop("_platform"):
            step["status"] = "error"
            step["error"] = "no result recorded before the agent stopped"
            steps.append(step)
    response = (last_assistant_message if isinstance(last_assistant_message, str) and last_assistant_message.strip()
                else last_text)
    return {
        "prompt": prompt[:TEXT_MAX],
        "response": response[:TEXT_MAX],
        "status": "completed" if response.strip() else "failed",
        "started_at": started_at,
        "completed_at": completed_at,
        "steps": steps[:STEPS_MAX],
        "tools_used": tools_used[:STEPS_MAX],
    }


def running_turn_id(agent_dir: Path, agent_id: Optional[str], started_at_epoch: Optional[float]) -> Optional[str]:
    """The id this run's tool calls were sent with: the hook/server file when
    it is this run's (same agent id, or written for this run's window)."""
    try:
        data = json.loads((agent_dir / TURN_FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("turn"), str) and data["turn"]:
        if agent_id and data.get("agentId") == agent_id:
            return data["turn"]
        written = data.get("startedAt")
        if data.get("agentId") is None and isinstance(written, (int, float)) and started_at_epoch is not None \
                and written >= started_at_epoch - 60:
            return data["turn"]
    return None


def resolve_turn_id(agent_dir: Path, agent_id: Optional[str], started_at_epoch: Optional[float]) -> str:
    """`running_turn_id` of a turn that has ended (its file goes), else a fresh
    id: a turn with no platform tool calls still gets recorded."""
    turn = running_turn_id(agent_dir, agent_id, started_at_epoch)
    try:
        (agent_dir / TURN_FILE_NAME).unlink()
    except OSError:
        pass
    return turn or mint_turn_id()


def check_reply(agent_dir: Path, records: List[Dict[str, Any]], turn_id: Optional[str], draft: str, *, slug: str,
                conversation: str, client_factory) -> Dict[str, Any]:
    """The platform's check of the reply this run is about to give: `{"note"}` to hold it back with, else
    `{"answer", "changed", "outcome", "message"?}`, the reply Soleon would deliver. `message` is for the person: why
    the check did not run (the reply then goes as it is), or that Soleon would deliver another text."""
    def unchecked(why: str) -> Dict[str, Any]:
        return {"answer": draft, "changed": False, "outcome": "not checked",
                "message": "Soleon: the platform's check of this reply did not run ({}); a platform turn's reply is "
                           "checked before it is shown.".format(why)}

    record = soleon_reply_check.load(agent_dir, turn_id)
    if record is None:
        # The turn's start could not read its request, and told the person so then.
        _stderr("soleon: no request was kept for this turn, so its reply is not checked")
        return {"answer": draft, "changed": False, "outcome": "not checked"}
    try:
        args = soleon_reply_check.arguments(record, slug=slug, conversation=conversation, draft=draft,
                                            messages=soleon_reply_check.messages_of(records))
        client = client_factory()
    except (ValueError, SoleonClientError) as exc:
        return unchecked(str(exc))
    args.update(soleon_local_run.user_argument())
    result, why = ask_platform(client, slug, "check_agent_reply", args, REPLY_CHECK_WAIT_S)
    if result is None:
        return unchecked(str(why))
    if result.get("action") == "revise" and str(result.get("note") or "").strip():
        soleon_reply_check.save(agent_dir, dict(record, state=result.get("state") or {}))
        return {"note": str(result["note"])}
    answer = result.get("answer") if isinstance(result.get("answer"), str) else draft
    out = {"answer": answer, "changed": answer.strip() != draft.strip(), "outcome": str(result.get("outcome") or "")}
    if out["changed"]:
        out["message"] = "Soleon: the platform's check would deliver this reply as:\n\n{}".format(answer)
    return out


def _epoch(iso: Optional[str]) -> Optional[float]:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return None


def stop(hook: Dict[str, Any], client_factory=SoleonMcpClient, now=None) -> int:
    agent_dir = agent_dir_of(hook)
    if agent_dir is None:
        return EXIT_OK
    # AHP-1834 — no answer while a background call is open (as on Soleon):
    # the agent is sent back to wait for it or stop it. The turn is recorded
    # when it really ends.
    import soleon_background
    reason = soleon_background.hold_answer(agent_dir)
    if reason:
        sys.stdout.write(json.dumps({"decision": "block", "reason": reason}))
        sys.stdout.flush()
        return EXIT_OK
    transcript_path = hook.get("agent_transcript_path")
    if not isinstance(transcript_path, str) or not os.path.isfile(transcript_path):
        _stderr("soleon: SubagentStop carried no readable agent_transcript_path — turn not recorded")
        return EXIT_OK
    try:
        records = load_transcript(transcript_path)
    except OSError as exc:
        _stderr("soleon: could not read the subagent transcript: {}".format(exc))
        return EXIT_OK
    turn = turn_from_transcript(records, hook.get("last_assistant_message"))
    try:
        pull = json.loads((agent_dir / "pull.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pull = {}
    slug = str(pull.get("slug") or hook.get("agent_type"))
    server_url = str(pull.get("serverUrl") or DEFAULT_SERVER_URL)
    conversation = ConversationTracker(str(agent_dir / ".local-conversation.json"), now=now).current()
    clients: List[Any] = []
    clients_lock = threading.Lock()

    def shared_client(url: str = server_url):
        # One client (one token read) for the reply's check, the turn's files and its record.
        with clients_lock:
            if not clients:
                clients.append(client_factory(url))
            return clients[0]

    extraction = extraction_args(str(agent_dir / EXTRACTION_FILE))
    lead: List[str] = []
    if not extraction:  # an extraction job's answer is a file for the job, never a reply to a person
        draft = hook.get("last_assistant_message")
        draft = draft if isinstance(draft, str) else turn["response"]
        started = _epoch(turn.get("started_at"))
        running = running_turn_id(agent_dir, hook.get("agent_id"), started)
        checked = check_reply(agent_dir, records, running, draft, slug=slug, conversation=conversation,
                              client_factory=shared_client)
        if checked.get("note"):
            sys.stdout.write(json.dumps({"decision": "block", "reason": checked["note"]}))
            sys.stdout.flush()
            return EXIT_OK
        turn["response"] = checked["answer"][:TEXT_MAX]
        turn["status"] = "completed" if turn["response"].strip() else "failed"
        if checked.get("message"):
            _stderr(checked["message"])
            lead.append(checked["message"])
        try:
            soleon_reply_check.hand_over(checked["answer"], changed=checked["changed"], outcome=checked["outcome"],
                                         turn=running or "")
        except OSError as exc:
            _stderr("soleon: could not hand the checked reply to the app: {}".format(exc))
        soleon_reply_check.forget(agent_dir)
    model_note = note_models(agent_dir, hook, records, now)
    if model_note:
        lead.insert(0, model_note)
    turn_id = resolve_turn_id(agent_dir, hook.get("agent_id"), _epoch(turn.get("started_at")))
    # Before the answer is shown: a progress message still being decided, and
    # every file the agent handed over this turn (soleon_progress.py).
    local_names = {s["name"] for s in turn["steps"]}
    shown: List[str] = []

    payload = {
        "slug": slug, "app_env": "dev", "conversation": conversation, "turn": turn_id,
        "prompt": turn["prompt"], "response": turn["response"], "status": turn["status"],
        "steps": turn["steps"], "tools_used": turn["tools_used"],
    }
    if turn.get("started_at"):
        payload["started_at"] = turn["started_at"]
    if turn.get("completed_at"):
        payload["completed_at"] = turn["completed_at"]
    # Under a LOCAL extraction job the turn's calls ran on the job's session;
    # the record goes there too.
    payload.update(extraction or soleon_local_run.user_argument())
    # The record goes as soon as the platform's final check has answered, and
    # runs while the turn's files download (soleon_progress.finish on_checked):
    # it was the last 3 s of every turn, after the downloads.
    recorded: Dict[str, Any] = {}

    def record() -> None:
        try:
            client = shared_client()
            envelope = client.call_tool("record_agent_turn", payload)
            recorded["envelope"] = await_control(client, slug, envelope, app_env="dev", interval_s=1.0)
        except SoleonClientError as exc:
            recorded["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001 — reported as not recorded, never raised into the hook
            recorded["error"] = "{}: {}".format(type(exc).__name__, exc)

    recorder = threading.Thread(target=record, name="soleon-record-turn")
    try:
        import soleon_progress
        shown = soleon_progress.finish(
            agent_dir, turn_id, conversation, slug, server_url,
            # An extraction job's calls ran on the job's own session, which has
            # no files to hand to a person.
            platform_tools_used=(any(name not in local_names for name in turn["tools_used"])
                                 and not (agent_dir / EXTRACTION_FILE).exists()),
            client_factory=shared_client, now=now, on_checked=recorder.start)
    except Exception as exc:  # noqa: BLE001 — never block the turn's record
        _stderr("soleon: could not finish the turn's progress messages and files: {}".format(exc))
    if not recorder.is_alive() and not recorded:
        try:
            recorder.start()
        except RuntimeError:  # already started and already done
            pass
    recorder.join()
    shown = lead + list(shown or [])
    if "error" in recorded:
        return _not_recorded(recorded["error"], shown)
    envelope = recorded.get("envelope")
    if not isinstance(envelope, dict) or is_platform_error(envelope) or envelope.get("state") != "done":
        detail = describe_error(envelope) if isinstance(envelope, dict) else str(envelope)
        return _not_recorded(detail, shown)
    if shown:
        sys.stdout.write(json.dumps({"systemMessage": "\n".join(shown)}) + "\n")
        sys.stdout.flush()
    return EXIT_OK


#: The models that answered an agent's newest run, beside the one it is set to. An app that drives local
#: runs reads it: a run answered by another model is a failed run.
MODELS_FILE = ".local-models.json"


def note_models(agent_dir: Path, hook: Dict[str, Any], records: List[Dict[str, Any]], now=None) -> Optional[str]:
    """Write MODELS_FILE; the message for the person when another model answered any part of the run."""
    answered: Dict[str, int] = {}
    for model in soleon_local_run.models_since_the_request(records):
        if not model.startswith("<"):
            answered[model] = answered.get(model, 0) + 1
    expected = soleon_local_run.expected_model(agent_dir, hook.get("agent_type"))
    wrong = soleon_local_run.wrong_models(answered, expected)
    try:
        (agent_dir / MODELS_FILE).write_text(json.dumps({
            "agentId": hook.get("agent_id"), "expected": expected, "answered": answered, "wrong": wrong,
            "at": (now or time.time)()}), encoding="utf-8")
    except OSError as exc:
        _stderr("soleon: could not write {}: {}".format(MODELS_FILE, exc))
    if not wrong:
        return None
    message = "Soleon: WRONG MODEL. {}.".format(soleon_local_run.wrong_model_message(wrong, str(expected)))
    _stderr(message)
    return message


def _not_recorded(reason: str, shown: Optional[List[str]] = None) -> int:
    msg = "Soleon: this turn was NOT recorded on the platform trace — {}".format(reason)
    _stderr(msg)
    sys.stdout.write(json.dumps({"systemMessage": "\n".join(list(shown or []) + [msg])}) + "\n")
    sys.stdout.flush()
    return EXIT_OK


def main(argv: Optional[List[str]] = None, stream=None, client_factory=SoleonMcpClient) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in ("start", "stop", "capture"):
        _stderr("usage: soleon_turn_hooks.py start|stop|capture  (hook JSON on stdin)")
        return 2
    hook = read_hook_input(stream)
    if argv[0] == "capture":
        return capture(hook)
    if argv[0] == "start":
        return start(hook, client_factory=client_factory)
    return stop(hook, client_factory=client_factory)


if __name__ == "__main__":
    sys.exit(main())
