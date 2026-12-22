"""bin/soleon_run_timing.py: where the time went in one conversation (2026-12-11).

A day of shortening Flyer Builder's longest wait was spent measuring waits
with one-off scripts, though every local run is already a trace with each
step's start and end."""
from __future__ import annotations

import sys

from _local_emulation_fixtures import BIN

sys.path.insert(0, str(BIN))
import soleon_run_timing as rt  # noqa: E402

T0 = "2026-12-11T16:42:00+00:00"


def _at(seconds: float) -> str:
    import datetime
    base = datetime.datetime.fromisoformat(T0)
    return (base + datetime.timedelta(seconds=seconds)).isoformat()


def _step(label, start, end, kind="tool", server="system", **extra):
    return dict({"label": label, "type": kind, "serverId": server, "startedAt": _at(start), "completedAt": _at(end)},
                **extra)


def _turn(steps, end=60, iterations=5, turn_id="t1"):
    return {"turn": {"turnId": turn_id, "startedAt": _at(0), "completedAt": _at(end), "iterations": iterations},
            "steps": steps}


def test_waits_are_the_gaps_no_tool_or_model_call_filled_named_by_their_neighbours():
    turn = _turn([
        _step("tool:web_fetch", 2, 4),
        _step("Progress message", 5, 6, kind="decision", server=""),   # beside the turn: never ends a wait
        _step("tool:write_file", 16, 18, server="local-workspace"),
        _step("tool:run_code_file", 18, 40),
    ])
    out = rt.analyze_turn(turn)
    assert out["waits"][0] == {"seconds": 20.0, "at": 40.0, "after": "run_code_file", "before": "the answer"}
    assert out["waits"][1] == {"seconds": 12.0, "at": 4.0, "after": "web_fetch", "before": "write_file"}
    assert out["busy"]["platform checks"] == {"steps": 1, "seconds": 1.0}


def test_a_slow_local_workspace_step_is_flagged_as_local_only():
    turn = _turn([_step("tool:write_file", 1, 7.2, server="local-workspace"),
                  _step("tool:write_file", 8, 8.4, server="local-workspace"),
                  _step("tool:write_file", 9, 15, server="system")])  # Soleon's own: not local
    out = rt.analyze_turn(turn)
    assert out["localOnlySlow"] == [{"tool": "write_file", "seconds": 6.2, "at": 1.0}]
    assert "Local only: 1 workspace step(s)" in rt.render({"agent": "a", "local": True, "turns": [out]})


def test_a_turn_split_across_pages_is_read_whole():
    pages = [
        {"session": {"agentSlug": "a", "channel": "local"},
         "turns": [_turn([_step("tool:a", 1, 2)])], "nextCursor": "c1"},
        {"session": {"agentSlug": "a", "channel": "local"},
         "turns": [_turn([_step("tool:b", 3, 4)])], "nextCursor": None},
    ]

    class Client:
        def call_tool(self, name, args):
            assert name == "get_trace_session"
            return pages.pop(0)

    meta, turns = rt.read_session(Client(), "ses_x")
    assert meta["channel"] == "local" and len(turns) == 1 and len(turns[0]["steps"]) == 2


def test_control_call_turns_are_left_out_unless_asked_for():
    work = _turn([_step("tool:a", 1, 2)] * 5, turn_id="work")
    control = _turn([_step("tool:convert_time", 0, 0.1)], end=0.3, iterations=0, turn_id="ctl")
    rep = rt.report({"agentSlug": "a"}, [control, work])
    assert [t["turnId"] for t in rep["turns"]] == ["work"]
    assert [t["turnId"] for t in rt.report({}, [control, work], turn_id="ctl")["turns"]] == ["ctl"]
