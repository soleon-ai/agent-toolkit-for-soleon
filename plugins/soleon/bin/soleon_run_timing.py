#!/usr/bin/env python3
"""Where the time went in one conversation with an agent: its longest waits,
what each wait sat between, and what took the rest.

    soleon_run_timing.py --session <sessionId> [--server-url URL] [--turn <turnId>] [--top 10] [--json]

Reads the trace with your own sign-in (the same store as soleon_call.py) and
prints, for each turn that did real work:

* the longest stretches in which nothing the trace records was running, with
  the step before and the step after. In a LOCAL run (channel `local`) the
  model thinks on this machine, so these are the model's own turns; on Soleon
  they are time the platform did not record (its model calls are steps).
* where the busy time went: Soleon tools, the local workspace server, code
  runs, the platform's checks (decisions), model calls.
* LOCAL-ONLY slow steps: a workspace tool (`read_file`, `write_file` ...) the
  local workspace server took over a second for. On Soleon the same tool runs
  inside the agent's container, so a local timing that includes them is not a
  platform timing (2026-12-11, Flyer Builder: a local note save took 6.2 s).

Why it exists (2026-12-11): a day of making Flyer Builder's longest wait
shorter was spent measuring waits with one-off scripts. Every local run is
already a trace with each step's start and end; this reads it.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from soleon_mcp_client import DEFAULT_SERVER_URL, SoleonClientError, SoleonMcpClient  # noqa: E402

#: A local workspace step slower than this is reported as local-only.
LOCAL_SLOW_S = 1.0
#: A wait shorter than this is not listed.
MIN_WAIT_S = 3.0
LOCAL_SERVER = "local-workspace"


def _ts(value: Any) -> Optional[float]:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def read_session(client, session_id: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """(session META, turns with ALL their steps), following every page: a turn
    too large for one page continues on the next."""
    meta: Dict[str, Any] = {}
    turns: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    cursor = None
    while True:
        args: Dict[str, Any] = {"session_id": session_id, "limit": 50}
        if cursor:
            args["cursor"] = cursor
        page = client.call_tool("get_trace_session", args)
        body = page.get("body", page) if isinstance(page, dict) else {}
        if not isinstance(body, dict) or not isinstance(body.get("turns"), list):
            raise SoleonClientError("unexpected get_trace_session answer: {}".format(json.dumps(page)[:300]))
        meta = body.get("session") or meta
        for entry in body["turns"]:
            turn = entry.get("turn") or {}
            tid = str(turn.get("turnId") or "")
            if tid not in turns:
                turns[tid] = {"turn": turn, "steps": []}
                order.append(tid)
            turns[tid]["steps"].extend(entry.get("steps") or [])
        cursor = body.get("nextCursor")
        if not cursor:
            return meta, [turns[t] for t in order]


def group_of(step: Dict[str, Any]) -> str:
    kind = step.get("type")
    if kind == "tool":
        return "local workspace" if step.get("serverId") == LOCAL_SERVER else "Soleon tools"
    if kind == "decision":
        return "platform checks"
    if kind == "llm":
        return "model calls"
    if kind == "system":
        return "code runs"
    return str(kind or "other")


def label_of(step: Dict[str, Any]) -> str:
    label = str(step.get("label") or step.get("toolName") or step.get("type") or "step")
    return label[5:] if label.startswith("tool:") else label


def analyze_turn(entry: Dict[str, Any], top: int = 10) -> Dict[str, Any]:
    turn, steps = entry["turn"], entry["steps"]
    start, end = _ts(turn.get("startedAt")), _ts(turn.get("completedAt"))
    spans = []
    for s in steps:
        a, b = _ts(s.get("startedAt")), _ts(s.get("completedAt"))
        if a is not None and b is not None and b >= a:
            spans.append((a, b, s))
    spans.sort(key=lambda x: x[0])
    if start is None:
        start = spans[0][0] if spans else None
    if end is None:
        end = max((b for _, b, _ in spans), default=start)
    waits = []
    reach, before = start, None  # the latest end seen so far, and the step that reached it
    # The platform's checks (progress messages, unrequested-change checks) run beside the turn, so they
    # neither end a wait nor name one: a wait is time no tool, code run or model call was running.
    for a, b, s in (x for x in spans if x[2].get("type") != "decision"):
        if reach is not None and a - reach >= MIN_WAIT_S:
            waits.append({"seconds": round(a - reach, 1), "at": round(reach - start, 1),
                          "after": label_of(before) if before else "the turn's start", "before": label_of(s)})
        if reach is None or b > reach:
            reach, before = b, s
    if reach is not None and end is not None and end - reach >= MIN_WAIT_S:
        waits.append({"seconds": round(end - reach, 1), "at": round(reach - start, 1),
                      "after": label_of(before) if before else "the turn's start", "before": "the answer"})
    busy: Dict[str, Dict[str, float]] = {}
    for a, b, s in spans:
        g = busy.setdefault(group_of(s), {"steps": 0, "seconds": 0.0})
        g["steps"] += 1
        g["seconds"] += b - a
    local_slow = [{"tool": label_of(s), "seconds": round(b - a, 1), "at": round(a - start, 1)}
                  for a, b, s in spans if s.get("serverId") == LOCAL_SERVER and b - a > LOCAL_SLOW_S]
    return {
        "turnId": turn.get("turnId"),
        "seconds": round((end - start), 1) if start is not None and end is not None else None,
        "steps": len(steps),
        "waits": sorted(waits, key=lambda w: -w["seconds"])[:top],
        "waitedSeconds": round(sum(w["seconds"] for w in waits), 1),
        "busy": {k: {"steps": v["steps"], "seconds": round(v["seconds"], 1)}
                 for k, v in sorted(busy.items(), key=lambda kv: -kv[1]["seconds"])},
        "localOnlySlow": sorted(local_slow, key=lambda x: -x["seconds"]),
        "localOnlySeconds": round(sum(x["seconds"] for x in local_slow), 1),
    }


def report(meta: Dict[str, Any], turns: List[Dict[str, Any]], *, turn_id: Optional[str] = None,
           top: int = 10) -> Dict[str, Any]:
    chosen = [t for t in turns if not turn_id or t["turn"].get("turnId") == turn_id]
    # A turn of a local control call (one tool run for the pull or a check) did no work worth timing.
    worked = [t for t in chosen if turn_id or (t["turn"].get("iterations") or 0) > 0 or len(t["steps"]) > 3]
    return {"sessionId": meta.get("sessionId"), "agent": meta.get("agentSlug"),
            "local": meta.get("channel") == "local", "traceUrl": meta.get("traceUrl"),
            "turns": [analyze_turn(t, top) for t in worked]}


def render(rep: Dict[str, Any]) -> str:
    lines = ["{} — {} turn(s){}".format(rep.get("agent"), len(rep["turns"]),
                                         " (a local run: waits are the model thinking on this machine)"
                                         if rep.get("local") else "")]
    for t in rep["turns"]:
        lines.append("")
        lines.append("Turn {}: {} s, {} steps, {} s in waits of {} s or more".format(
            t["turnId"], t["seconds"], t["steps"], t["waitedSeconds"], int(MIN_WAIT_S)))
        lines.append("  Longest waits:")
        for w in t["waits"]:
            lines.append("    {:>5.1f} s at +{:.0f} s, after {} and before {}".format(
                w["seconds"], w["at"], w["after"], w["before"]))
        lines.append("  Busy time: " + ", ".join("{} {} s ({} steps)".format(k, v["seconds"], v["steps"])
                                                for k, v in t["busy"].items()))
        if t["localOnlySlow"]:
            slow = t["localOnlySlow"]
            lines.append("  Local only: {} workspace step(s) took over {:.0f} s, {} s in all (slowest: {}). On Soleon "
                         "these run inside the agent's container, so this run's timing is not the platform's.".format(
                             len(slow), LOCAL_SLOW_S, t["localOnlySeconds"],
                             ", ".join("{} {} s".format(x["tool"], x["seconds"]) for x in slow[:3])))
    if rep.get("traceUrl"):
        lines.append("")
        lines.append("Trace: " + rep["traceUrl"])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None, client_factory=SoleonMcpClient) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session", required=True, help="the trace session id (list_trace_sessions)")
    ap.add_argument("--server-url", default=os.environ.get("SOLEON_MCP_URL") or DEFAULT_SERVER_URL)
    ap.add_argument("--turn", default=None, help="only this turn")
    ap.add_argument("--top", type=int, default=10, help="waits listed per turn")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    opts = ap.parse_args(argv)
    try:
        meta, turns = read_session(client_factory(opts.server_url), opts.session)
    except SoleonClientError as exc:
        sys.stderr.write("could not read the trace: {}\n".format(exc))
        return 1
    rep = report(meta, turns, turn_id=opts.turn, top=opts.top)
    print(json.dumps(rep, indent=1) if opts.json else render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
