#!/usr/bin/env python3
"""What the platform's loop puts in front of its model, mirrored for a local run.

A pulled agent's two stdio servers publish the agent's tools to Claude Code.
The platform's loop does not hand its model the tools exactly as the parent
registers them: it reshapes every MCP tool's input schema
(`maverick/agent/tools/mcp.py::_normalize_schema_for_openai`), offers tools of
its own (planning, workers, background calls: ``agentTools`` in
`list_agent_tools`) and names configured subagents and workflows by their
display names (`maverick/agent/delegation.py::model_names`). This module holds
those rules once, so both servers and `/pull-agent` show the local model what
the platform model sees.

Stdlib only; Python 3.9+.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Input schemas (maverick/agent/tools/mcp.py::_normalize_schema_for_openai)
# ---------------------------------------------------------------------------

def _nullable_branch(options: Any) -> Optional[Dict[str, Any]]:
    """The single non-null branch of a nullable union, or None
    (`_extract_nullable_branch`)."""
    if not isinstance(options, list):
        return None
    non_null: List[Dict[str, Any]] = []
    saw_null = False
    for option in options:
        if not isinstance(option, dict):
            return None
        if option.get("type") == "null":
            saw_null = True
            continue
        non_null.append(option)
    return non_null[0] if saw_null and len(non_null) == 1 else None


def model_schema(schema: Any) -> Dict[str, Any]:
    """An MCP tool's input schema as the platform loop hands it to its model:
    `type: [X, "null"]` and `anyOf`/`oneOf` `[X, {type: null}]` become
    `X` + `nullable: true` (the field's own description wins over the
    branch's), recursively through `properties` and `items`, and every object
    gains `properties: {}` and `required: []` when it has none."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    out = dict(schema)
    raw_type = out.get("type")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        if "null" in raw_type and len(non_null) == 1:
            out["type"] = non_null[0]
            out["nullable"] = True
    for key in ("oneOf", "anyOf"):
        branch = _nullable_branch(out.get(key))
        if branch is not None:
            merged = {k: v for k, v in out.items() if k != key}
            merged.update({k: v for k, v in branch.items() if k != "description" or "description" not in merged})
            out = merged
            out["nullable"] = True
            break
    if isinstance(out.get("properties"), dict):
        out["properties"] = {name: model_schema(prop) if isinstance(prop, dict) else prop
                             for name, prop in out["properties"].items()}
    if isinstance(out.get("items"), dict):
        out["items"] = model_schema(out["items"])
    if out.get("type") != "object":
        return out
    out.setdefault("properties", {})
    out.setdefault("required", [])
    return out


# ---------------------------------------------------------------------------
# The loop's own tools (list_agent_tools -> agentTools)
# ---------------------------------------------------------------------------

def load_agent_tools(tools_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """`{name: {name, description, inputSchema}}` of the tools the platform's
    loop offers on its own (``agentTools``: emit_plan, spawn_worker, the
    background tools), exactly as its model sees them. Empty when the pull
    predates the field or the file cannot be read."""
    if not tools_path:
        return {}
    try:
        with open(tools_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if isinstance(data, dict) and isinstance(data.get("result"), dict):
        data = data["result"]
    listed = data.get("agentTools") if isinstance(data, dict) else None
    out: Dict[str, Dict[str, Any]] = {}
    for t in listed or []:
        if isinstance(t, dict) and isinstance(t.get("name"), str) and t["name"]:
            schema = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {"type": "object", "properties": {}}
            out[t["name"]] = {"name": t["name"], "description": str(t.get("description") or ""),
                              "inputSchema": json.loads(json.dumps(schema))}
    return out


def loop_tool(agent_tools: Dict[str, Dict[str, Any]], name: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
    """The platform's definition of one loop tool when the pull carries it,
    else the copy this toolkit holds (an older server)."""
    chosen = agent_tools.get(name) or fallback
    return json.loads(json.dumps({"name": name, "description": chosen.get("description") or "",
                                  "inputSchema": chosen.get("inputSchema") or {"type": "object", "properties": {}}}))


# ---------------------------------------------------------------------------
# emit_plan (maverick/agent/tools/emit_plan.py + loop_affordances.PlanState)
# ---------------------------------------------------------------------------

EMIT_PLAN = "emit_plan"
_PLAN_STATUS = ("pending", "in_progress", "completed", "cancelled")
_PLAN_MARKS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]", "cancelled": "[-]"}


class PlanState:
    """The agent's revisable TODO for one turn (TodoWrite semantics: each call
    replaces the whole list; an invalid status reads as pending; an item with
    no text is dropped)."""

    def __init__(self) -> None:
        self.items: List[Dict[str, str]] = []

    def revise(self, items: Any) -> None:
        new: List[Dict[str, str]] = []
        for raw in items or []:
            if not isinstance(raw, dict):
                continue
            content = raw.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            status = raw.get("status")
            if status not in _PLAN_STATUS:
                status = "pending"
            new.append({"content": content.strip(), "status": status})
        self.items = new

    @property
    def completed_count(self) -> int:
        return sum(1 for i in self.items if i["status"] == "completed")

    def render(self) -> str:
        if not self.items:
            return "(no plan)"
        return "\n".join("{} {}".format(_PLAN_MARKS.get(i["status"], "[ ]"), i["content"]) for i in self.items)

    def emit(self, items: Any) -> str:
        """The tool's answer, as EmitPlanTool.execute words it."""
        if not isinstance(items, list):
            items = []
        self.revise(items)
        return "Plan updated ({}/{} complete):\n{}".format(self.completed_count, len(self.items), self.render())


# ---------------------------------------------------------------------------
# Configured subagents and workflows (maverick/agent/delegation.py::model_names)
# ---------------------------------------------------------------------------

def delegate_model_names(subagents: List[Dict[str, Any]], workflows: List[Dict[str, Any]]) -> Dict[str, str]:
    """Record id -> the tool name the platform's model calls it by: the display
    name in tool-name form plus `_subagent` / `_workflow`, over EVERY record in
    config order (enabled or not, so switching one off renames none), `_2`,
    `_3` for names that spell the same, and the id itself only when the name
    holds no letter or digit."""
    out: Dict[str, str] = {}
    used = set()
    for kind, records in (("subagent", subagents), ("workflow", workflows)):
        for record in records or []:
            if not isinstance(record, dict) or not record.get("id"):
                continue
            rid = str(record["id"])
            words = re.sub(r"[^a-z0-9]+", "_", str(record.get("name") or "").lower()).strip("_")
            if not words:
                out[rid] = rid
                used.add(rid)
                continue
            n = 1
            while True:
                ending = "_{}".format(kind) if n == 1 else "_{}_{}".format(n, kind)
                name = words[:64 - len(ending)].rstrip("_") + ending
                if name not in used:
                    break
                n += 1
            out[rid] = name
            used.add(name)
    return out


# ---------------------------------------------------------------------------
# Pending approvals (maverick/agent/approval_handoff.py + shared/backend_tools.py)
# ---------------------------------------------------------------------------

#: The approval group: offered on the platform only while the person has an
#: approval waiting, and never to a sub-agent (backend_tools GROUPS "approval").
APPROVAL_TOOLS = frozenset({"approve_pending_action", "cancel_pending_action"})
#: Kept next to tools.json while this agent's platform session has an approval waiting.
APPROVAL_PENDING_FILE = ".approval-pending.json"
#: What the loop adds after a result that raised an approval (approval_handoff.APPROVAL_NOTE).
APPROVAL_NOTE = (
    "[Execution paused: user approval required.] The requested action has NOT "
    "executed. Your next response must briefly describe the pending action and "
    "ask the user to confirm or cancel. Do not merely report non-execution. "
    "Do not claim approval, retry the action, simulate a result, or expose the "
    "internal XML envelope. Wait for a NEW user reply before resolving it with "
    "approve_pending_action or cancel_pending_action. The original task request "
    "is not confirmation of this newly raised approval gate."
)

_APPROVAL_PROMPT_RE = re.compile(
    r'^<subagent-approval-prompt\s+server="[^"\n]+"\s+role="[^"\n]+"\s+tool="[^"\n]+">\n')


def approval_request(value: Any, _depth: int = 0) -> Optional[str]:
    """The broker's approval envelope in a tool result, or None
    (`approval_handoff.approval_request`)."""
    if _depth > 3:
        return None
    if isinstance(value, dict):
        if value.get("_status") == "approval_required":
            return approval_request(value.get("approval_request"), _depth + 1)
        return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if _APPROVAL_PROMPT_RE.match(text) and text.endswith("</subagent-approval-prompt>"):
        return text
    if text.startswith("{"):
        try:
            return approval_request(json.loads(text), _depth + 1)
        except ValueError:
            pass
    return None


def approval_pending(agent_dir: Optional[str]) -> bool:
    return bool(agent_dir) and os.path.isfile(os.path.join(agent_dir, APPROVAL_PENDING_FILE))


def mark_approval_pending(agent_dir: Optional[str], pending: bool, tool: str = "") -> None:
    if not agent_dir:
        return
    path = os.path.join(agent_dir, APPROVAL_PENDING_FILE)
    try:
        if pending:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"tool": tool}, fh)
        elif os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# The channel a local run emulates, and what the server can build for it
# ---------------------------------------------------------------------------

#: The platform's channel types (shared_keys._CHANNEL_TYPES): the channels a
#: local run can emulate, so its prompt and its turn starts are that channel's.
CHANNEL_TYPES = ("slack", "talkjs", "soleon", "lemlist", "api")
#: The per-turn read: what the agent's loop adds at the start of a turn.
TURN_START_TOOL = "get_agent_turn_start"
PROMPT_TOOL = "get_agent_system_prompt"
#: Where the pull keeps what the server it pulled from can do (support()).
PLATFORM_FILE = "platform.json"


def support(tools: List[Dict[str, Any]]) -> Dict[str, bool]:
    """What the server's tool list can do for a local run: build the prompt
    for a channel (get_agent_system_prompt takes ``channel``) and answer a
    turn's start (get_agent_turn_start)."""
    by_name = {t.get("name"): t for t in tools if isinstance(t, dict)}
    prompt = by_name.get(PROMPT_TOOL) or {}
    props = (prompt.get("inputSchema") or {}).get("properties") if isinstance(prompt.get("inputSchema"), dict) else None
    return {"promptChannel": isinstance(props, dict) and "channel" in props,
            "turnStart": TURN_START_TOOL in by_name}


def bound_channel_types(channels_answer: Any) -> List[str]:
    """The channel types an agent is bound to on dev, from a get_agent_channels
    answer: each resolved instance's type, plus a built-in channel named by its
    type (``soleon``), in the platform's order."""
    body = channels_answer.get("body", channels_answer) if isinstance(channels_answer, dict) else None
    if not isinstance(body, dict):
        return []
    found = set()
    for entry in body.get("channelsResolved") or []:
        if isinstance(entry, dict) and entry.get("type") in CHANNEL_TYPES:
            found.add(entry["type"])
    for entry in body.get("channels") or []:
        if isinstance(entry, str) and entry in CHANNEL_TYPES:
            found.add(entry)
    return [c for c in CHANNEL_TYPES if c in found]
