"""The platform's own check of a finished reply, on a LOCAL run's reply.

On Soleon the agent's loop checks every finished draft before the person sees
it: is it finished, are its figures backed by what the agent read, does it
repeat the last answer, does it name a time nobody checked. A draft that fails
goes back to the agent with a note. A local run's reply passed no such check
(Dan 2026-12-29: run the same check locally).

The checks themselves run on Soleon (`check_agent_reply`), with the agent's own
settings and decision model. This module keeps what they need between the hooks
of one turn and shapes the transcript into the messages they read; the
SubagentStop hook (`soleon_turn_hooks.stop`) asks, and holds the reply back
with the platform's note when the platform says so.

Stdlib only, Python 3.9-compatible, like every script the plugin ships.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

#: What the turn's checks need, written when the turn starts and after each check: {turn, request, history,
#: channel, state}. Beside the turn file, not in it: every tool call reads that one.
CHECK_FILE = ".local-reply-check.json"
#: An app that drives the run names a file here; the reply Soleon would deliver is written to it as JSON
#: ({answer, changed, outcome, turn}) before the run hands its reply back.
REPLY_ENV = "SOLEON_REPLY"

#: The platform's caps (agent-infra local_emulation `_REPLY_MESSAGES_MAX` / `_REPLY_DRAFT_MAX`, local_call_verbs
#: `ANSWER_CHECK_MAX_CHARS`, with headroom for the rest of the request).
MESSAGES_MAX = 2_000
DRAFT_MAX = 100_000
MESSAGES_MAX_CHARS = 2_500_000

#: How Claude Code writes a held reply's note into the transcript.
FEEDBACK_PREFIX = "Stop hook feedback:"
_TOOL_PREFIX = re.compile(r"^mcp__soleon-(?:agent-tools|workspace)__")
#: soleon_background.BackgroundCalls.delivery: the line before a finished background call's result.
_DELIVERED = re.compile(r"^\s*\[Background call (\S+) \((.+)\) finished\. Its result:\]\s*$")


def _blocks(content: Any) -> List[Dict[str, Any]]:
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b["text"] for b in _blocks(content) if b.get("type") == "text" and isinstance(b.get("text"), str))


def request_index(records: List[Dict[str, Any]]) -> int:
    """Where this turn starts: the newest message a person (or the app) sent."""
    for i in range(len(records) - 1, -1, -1):
        rec = records[i]
        msg = rec["message"]
        if msg.get("role") != "user" or rec.get("isMeta"):
            continue
        content = msg.get("content")
        if any(b.get("type") == "tool_result" for b in _blocks(content)):
            continue
        text = _text(content).strip()
        if text and not text.startswith(("SubagentStart hook additional context", FEEDBACK_PREFIX)):
            return i
    return 0


def _result_message(block: Dict[str, Any], name: str, earlier: bool) -> Dict[str, Any]:
    content = block.get("content")
    message: Dict[str, Any] = {"role": "tool", "name": name, "tool_call_id": str(block.get("tool_use_id") or "")}
    if any(b.get("type") == "image" for b in _blocks(content)):
        # The checks only ask whether the agent looked at a picture: its data stays here.
        message["content"] = [{"type": "text", "text": b["text"]} if b.get("type") == "text" else {"type": "image"}
                              for b in _blocks(content) if b.get("type") == "image" or isinstance(b.get("text"), str)]
    else:
        message["content"] = _text(content)
    delivered = [m for m in (_DELIVERED.match(str(b.get("text") or "")) for b in _blocks(content)) if m]
    if delivered:
        message["background"] = [{"id": m.group(1), "tool": m.group(2)} for m in delivered]
    if earlier:
        message["earlier"] = True
    return message


def messages_of(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A run's transcript as the messages `check_agent_reply` takes: this turn's assistant and tool messages
    before the reply, and what tools returned in the conversation's earlier turns (marked `earlier`). A reply
    that was held back is left out, as it is on the platform, and so is the one being checked."""
    start = request_index(records)
    out: List[Dict[str, Any]] = []
    names: Dict[str, str] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    for i, rec in enumerate(records):
        msg = rec["message"]
        content = msg.get("content")
        earlier = i < start
        if rec.get("isMeta"):
            if not earlier and _text(content).startswith(FEEDBACK_PREFIX):
                _drop_reply(out)
            continue
        if msg.get("role") == "user":
            for block in _blocks(content):
                if block.get("type") == "tool_result":
                    out.append(_result_message(block, names.get(str(block.get("tool_use_id")), ""), earlier))
            continue
        if msg.get("role") != "assistant":
            continue
        calls = []
        for block in _blocks(content):
            if block.get("type") != "tool_use":
                continue
            name = _TOOL_PREFIX.sub("", str(block.get("name") or ""))
            names[str(block.get("id"))] = name
            calls.append({"id": str(block.get("id")), "type": "function", "function": {
                "name": name, "arguments": json.dumps(block.get("input") or {}, default=str)}})
        text = _text(content)
        if earlier or not (calls or text.strip()):
            continue
        # Claude Code writes each block of one answer as its own record, under the answer's id.
        message = by_id.get(str(msg.get("id"))) if msg.get("id") else None
        if message is None:
            message = {"role": "assistant", "content": ""}
            out.append(message)
            if msg.get("id"):
                by_id[str(msg["id"])] = message
        if text.strip():
            message["content"] = (message["content"] + "\n" + text) if message["content"] else text
        if calls:
            message.setdefault("tool_calls", []).extend(calls)
    _drop_reply(out)
    return out


def _drop_reply(messages: List[Dict[str, Any]]) -> None:
    if messages and messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls"):
        messages.pop()


def open_turn(agent_dir: Path, *, turn: str, request: str, history: List[Dict[str, str]], channel: Optional[str],
              escalation: Any = None) -> None:
    """The turn's start, kept for its checks."""
    state = {"escalation": escalation} if isinstance(escalation, (int, float)) and not isinstance(
        escalation, bool) else {}
    save(agent_dir, {"turn": turn, "request": request, "history": history, "channel": channel, "state": state})


def save(agent_dir: Path, record: Dict[str, Any]) -> None:
    (Path(agent_dir) / CHECK_FILE).write_text(json.dumps(record), encoding="utf-8")


def load(agent_dir: Path, turn: Optional[str]) -> Optional[Dict[str, Any]]:
    """What the start of THIS turn kept, or None."""
    try:
        record = json.loads((Path(agent_dir) / CHECK_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and turn and record.get("turn") == turn \
        and isinstance(record.get("request"), str) else None


def forget(agent_dir: Path) -> None:
    try:
        (Path(agent_dir) / CHECK_FILE).unlink()
    except OSError:
        pass


def arguments(record: Dict[str, Any], *, slug: str, conversation: str, messages: List[Dict[str, Any]],
              draft: str) -> Dict[str, Any]:
    """`check_agent_reply`'s arguments. Raises ValueError (with the reason) for a turn the platform would refuse:
    cut, a figure the agent really read would look invented, so the messages go whole or not at all."""
    if len(messages) > MESSAGES_MAX:
        raise ValueError("the turn has {:,} messages and the check takes {:,}".format(len(messages), MESSAGES_MAX))
    if len(draft) > DRAFT_MAX:
        raise ValueError("the reply has {:,} characters and the check takes {:,}".format(len(draft), DRAFT_MAX))
    size = len(json.dumps(messages))
    if size > MESSAGES_MAX_CHARS:
        raise ValueError("what the agent read this turn has {:,} characters and the check takes {:,}".format(
            size, MESSAGES_MAX_CHARS))
    args = {"slug": slug, "app_env": "dev", "request": record["request"], "history": record.get("history") or [],
            "conversation": conversation, "turn": record["turn"], "messages": messages, "draft": draft,
            "state": record.get("state") or {}}
    if record.get("channel"):
        args["channel"] = record["channel"]
    return args


def hand_over(answer: str, *, changed: bool, outcome: str, turn: str, env: Optional[Dict[str, str]] = None) -> None:
    """The reply Soleon would deliver, for the app that drives the run (REPLY_ENV)."""
    path = str((os.environ if env is None else env).get(REPLY_ENV) or "").strip()
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    tmp.write_text(json.dumps({"answer": answer, "changed": changed, "outcome": outcome, "turn": turn}),
                   encoding="utf-8")
    os.replace(str(tmp), str(target))
