"""hooks/hooks.json — the hooks that fire on every tool call start Python only
when the call can concern a pulled agent, and nothing runs before a prompt.

2026-11-04 (agent-infra): with one agent pulled into the project, every
prompt of every session waited on the platform (~1 s, ~50 s when the draft
had changed) and every tool call started Python — in sessions that never
called the agent. These run the real hook commands under bash, with the
plugin's scripts swapped for one that records it was started."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from _local_emulation_fixtures import BIN, PLUGIN

HOOKS = json.loads((PLUGIN / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
BASH = shutil.which("bash")


def _command(event: str, script: str) -> str:
    for entry in HOOKS[event]:
        for hook in entry["hooks"]:
            if script in hook["command"]:
                return hook["command"]
    raise AssertionError("no {} hook runs {}".format(event, script))


def _started(tmp_path: Path, command: str, payload: dict, project: Path) -> bool:
    """Run `command` as Claude Code would; True when it started the script."""
    plugin = tmp_path / "plugin"
    marker = tmp_path / "started"
    (plugin / "bin").mkdir(parents=True, exist_ok=True)
    stub = "import sys, pathlib; sys.stdin.read(); pathlib.Path({!r}).write_text('1')\n".format(str(marker))
    for name in ("soleon_message_budget.py", "soleon_pull_refresh.py", "soleon_draft_sync.py", "soleon_progress.py"):
        (plugin / "bin" / name).write_text(stub, encoding="utf-8")
    # Every hook starts its script through the launcher (bin/soleon_newest.py).
    (plugin / "bin" / "soleon_newest.py").write_text((BIN / "soleon_newest.py").read_text(encoding="utf-8"),
                                                     encoding="utf-8")
    if marker.exists():
        marker.unlink()
    proc = subprocess.run([BASH, "-c", command], input=json.dumps(payload), capture_output=True, text=True, timeout=60,
                          env={**os.environ, "CLAUDE_PLUGIN_ROOT": str(plugin).replace("\\", "/"),
                               "CLAUDE_PROJECT_DIR": str(project).replace("\\", "/")})
    assert proc.returncode == 0, proc.stderr
    return marker.exists()


pytestmark = pytest.mark.skipif(BASH is None, reason="bash runs the plugin's hook commands")


def test_nothing_but_the_freshness_gate_runs_before_a_prompt():
    """The one prompt hook is the freshness gate, which runs shell only on all but
    one prompt in ten minutes (tests in test_freshness.py prove it)."""
    assert [h["command"] for e in HOOKS["UserPromptSubmit"] for h in e["hooks"]
            if "soleon_freshness.py" not in h["command"]] == []


def test_the_refresh_runs_only_when_a_subagent_starts_in_a_project_with_a_pulled_agent(tmp_path):
    (entry,) = [e for e in HOOKS["PreToolUse"] if any("soleon_pull_refresh.py" in h["command"] for h in e["hooks"])]
    assert entry["matcher"] == "Agent|Task"
    cmd = _command("PreToolUse", "soleon_pull_refresh.py")
    project = tmp_path / "project"
    project.mkdir()
    call = {"tool_name": "Agent", "tool_input": {"subagent_type": "demo-agent", "prompt": "hi"}}
    assert not _started(tmp_path, cmd, call, project)  # no pulled agent here
    (project / ".soleon" / "agents").mkdir(parents=True)
    assert _started(tmp_path, cmd, call, project)


def test_the_budget_check_starts_python_only_inside_a_subagent_run(tmp_path):
    cmd = _command("PreToolUse", "soleon_message_budget.py")
    main_thread = {"tool_name": "Read", "tool_input": {"file_path": "x"}, "cwd": str(tmp_path)}
    assert not _started(tmp_path, cmd, main_thread, tmp_path)
    assert _started(tmp_path, cmd, {**main_thread, "agent_id": "a1", "agent_type": "demo-agent"}, tmp_path)


def _pulled(project: Path, slug: str = "demo-agent") -> Path:
    agent_dir = project / ".soleon" / "agents" / slug
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "pull.json").write_text("{}", encoding="utf-8")
    return agent_dir


def test_the_progress_hook_starts_no_python_while_a_check_runs_and_nothing_waits(tmp_path):
    """A step's every call ran the progress hook, and on Windows each Python
    start under a step's load took ~1 s (Pluto fix24, 2026-12-06: 102 calls,
    median 974 ms, max 6.7 s), though a call made while a check runs only
    returns (soleon_progress.post_tool). The shell now sees that case itself."""
    cmd = _command("PostToolUse", "soleon_progress.py")
    project = tmp_path / "project"
    agent_dir = _pulled(project)
    call = {"tool_name": "mcp__soleon-workspace__read_file", "agent_id": "a1", "agent_type": "demo-agent"}
    import time as _t
    lock = agent_dir / ".local-progress.lock"
    assert _started(tmp_path, cmd, call, project)              # no check running: Python decides
    lock.write_text(str(_t.time()), encoding="ascii")          # as _take_lock writes it: no line end
    assert not _started(tmp_path, cmd, call, project)          # a check runs, nothing to show
    (agent_dir / ".local-progress-ready.jsonl").write_text("{}\n", encoding="utf-8")
    assert _started(tmp_path, cmd, call, project)              # a message waits: Python shows it
    (agent_dir / ".local-progress-ready.jsonl").unlink()
    lock.write_text(str(_t.time() - 600), encoding="ascii")
    assert _started(tmp_path, cmd, call, project)              # a stale lock: Python clears it
    lock.write_text("not a time", encoding="ascii")
    assert _started(tmp_path, cmd, call, project)
    lock.write_text(str(_t.time()), encoding="ascii")
    assert _started(tmp_path, cmd, {k: v for k, v in call.items() if k != "agent_type"}, project)
    assert _started(tmp_path, cmd, {**call, "agent_type": "../demo-agent"}, project)


def test_the_budget_check_starts_no_python_while_the_room_left_is_fresh_and_wide(tmp_path):
    """agent_pretool lets a call through whenever the budget's wind-down is far
    off; it leaves a hint (soleon_message_budget.ROOM_FILE) so the next calls
    of the step need no Python while one model call cannot reach the wind-down."""
    import time as _t
    cmd = _command("PreToolUse", "soleon_message_budget.py")
    project = tmp_path / "project"
    agent_dir = _pulled(project)
    hint = agent_dir / ".local-budget-room"
    call = {"tool_name": "x", "agent_id": "a1", "agent_type": "demo-agent", "cwd": str(project)}
    assert _started(tmp_path, cmd, call, project)              # no hint: Python decides
    hint.write_text("{} 400000".format(int(_t.time())), encoding="ascii")
    assert not _started(tmp_path, cmd, call, project)          # fresh and wide
    hint.write_text("{} 250000".format(int(_t.time())), encoding="ascii")
    assert _started(tmp_path, cmd, call, project)              # one call could reach the wind-down
    hint.write_text("{} 400000".format(int(_t.time()) - 60), encoding="ascii")
    assert _started(tmp_path, cmd, call, project)              # stale
    hint.write_text("400000", encoding="ascii")
    assert _started(tmp_path, cmd, call, project)              # not a hint
    hint.write_text("{} 400000".format(int(_t.time())), encoding="ascii")
    assert _started(tmp_path, cmd, {k: v for k, v in call.items() if k != "agent_type"}, project)
    assert _started(tmp_path, cmd, {"tool_name": "Bash", "tool_input": {"command": "x --waive-budget"}}, project)


@pytest.mark.skipif(shutil.which("dash") is None, reason="dash is the /bin/sh this checks")
def test_a_shell_without_a_clock_runs_the_progress_hook_as_before(tmp_path):
    """The gate reads the time from bash's EPOCHSECONDS (no program started);
    a POSIX sh has none, and there the hook starts Python exactly as before."""
    import time as _t
    cmd = _command("PostToolUse", "soleon_progress.py")
    project = tmp_path / "project"
    agent_dir = _pulled(project)
    (agent_dir / ".local-progress.lock").write_text(str(_t.time()), encoding="ascii")
    plugin = tmp_path / "plugin"
    marker = tmp_path / "started"
    (plugin / "bin").mkdir(parents=True)
    (plugin / "bin" / "soleon_progress.py").write_text(
        "import sys, pathlib; sys.stdin.read(); pathlib.Path({!r}).write_text('1')\n".format(str(marker)),
        encoding="utf-8")
    (plugin / "bin" / "soleon_newest.py").write_text((BIN / "soleon_newest.py").read_text(encoding="utf-8"),
                                                     encoding="utf-8")
    proc = subprocess.run([shutil.which("dash"), "-c", cmd],
                          input=json.dumps({"tool_name": "x", "agent_id": "a1", "agent_type": "demo-agent"}),
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "CLAUDE_PLUGIN_ROOT": str(plugin), "CLAUDE_PROJECT_DIR": str(project)})
    assert proc.returncode == 0, proc.stderr
    assert marker.exists()


def test_the_budget_follow_up_starts_python_only_while_a_call_may_wait_on_approval(tmp_path):
    """agent_posttool acts only on a call the budget check asked the person
    about. The check leaves the room hint while the run is below its wind-down
    and removes it whenever it asks or refuses, so with the hint there nothing
    waits on an approval and the follow-up needs no Python."""
    import time as _t
    cmd = _command("PostToolUse", "soleon_message_budget.py")
    project = tmp_path / "project"
    agent_dir = _pulled(project)
    call = {"tool_name": "mcp__soleon-workspace__read_file", "agent_id": "a1", "agent_type": "demo-agent",
            "tool_use_id": "toolu_01ABC"}
    assert _started(tmp_path, cmd, call, project)              # no hint: Python decides
    (agent_dir / ".local-budget-room").write_text("{} 400000".format(int(_t.time())), encoding="ascii")
    assert not _started(tmp_path, cmd, call, project)          # below the wind-down: nothing was asked
    assert _started(tmp_path, cmd, {k: v for k, v in call.items() if k != "agent_type"}, project)
    assert _started(tmp_path, cmd, {**call, "agent_type": "demo-agent--helper1"}, project)


@pytest.mark.parametrize("event, script", [("PreToolUse", "soleon_message_budget.py"),
                                           ("PostToolUse", "soleon_message_budget.py"),
                                           ("PostToolUse", "soleon_progress.py")])
def test_a_large_result_keeps_the_gates_fast(tmp_path, event, script):
    """A read of images puts megabytes in the hook input; a gate that searched
    all of it took 65 s on one 0.47 MB result under Git Bash, and Claude Code
    killed it at 10 s on every image read (Pluto, 2026-12-06). The gates read
    only the input's head, where agent_type sits."""
    import time as _t
    cmd = _command(event, script)
    project = tmp_path / "project"
    agent_dir = _pulled(project)
    (agent_dir / ".local-progress.lock").write_text(str(_t.time()), encoding="ascii")
    (agent_dir / ".local-budget-room").write_text("{} 400000".format(int(_t.time())), encoding="ascii")
    call = {"session_id": "s", "transcript_path": "t.jsonl", "cwd": str(project), "agent_id": "a1",
            "agent_type": "demo-agent", "hook_event_name": event, "tool_name": "mcp__soleon-workspace__read_file",
            "tool_input": {"path": "a.jpg"},
            "tool_response": [{"type": "image", "source": {"type": "base64", "data": "QUJD" * 500_000}}],
            "tool_use_id": "toolu_01ABC"}
    started = _t.monotonic()
    assert not _started(tmp_path, cmd, call, project)
    assert _t.monotonic() - started < 5


@pytest.mark.skipif(shutil.which("dash") is None, reason="dash is the /bin/sh this checks")
def test_a_shell_without_a_clock_runs_the_budget_follow_up_as_before(tmp_path):
    import time as _t
    cmd = _command("PostToolUse", "soleon_message_budget.py")
    project = tmp_path / "project"
    agent_dir = _pulled(project)
    (agent_dir / ".local-budget-room").write_text("{} 400000".format(int(_t.time())), encoding="ascii")
    plugin = tmp_path / "plugin"
    marker = tmp_path / "started"
    (plugin / "bin").mkdir(parents=True)
    (plugin / "bin" / "soleon_message_budget.py").write_text(
        "import sys, pathlib; sys.stdin.read(); pathlib.Path({!r}).write_text('1')\n".format(str(marker)),
        encoding="utf-8")
    (plugin / "bin" / "soleon_newest.py").write_text((BIN / "soleon_newest.py").read_text(encoding="utf-8"),
                                                     encoding="utf-8")
    proc = subprocess.run([shutil.which("dash"), "-c", cmd],
                          input=json.dumps({"tool_name": "x", "agent_id": "a1", "agent_type": "demo-agent"}),
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "CLAUDE_PLUGIN_ROOT": str(plugin), "CLAUDE_PROJECT_DIR": str(project)})
    assert proc.returncode == 0, proc.stderr
    assert marker.exists()


def _interpreters(tmp_path: Path, python3_dir: str) -> tuple:
    """`python3` in a folder named `python3_dir` and `python` in another, each
    a script that records it was started and then runs the real interpreter."""
    import sys
    real = sys.executable.replace("\\", "/")
    ran = tmp_path / "ran"
    ran.mkdir(exist_ok=True)
    folders = []
    for folder, name in ((python3_dir, "python3"), ("bin", "python")):
        d = tmp_path / folder
        d.mkdir(exist_ok=True)
        script = d / name
        script.write_text('#!/bin/sh\necho x >> "{}/{}"\nexec "{}" "$@"\n'.format(
            str(ran).replace("\\", "/"), name, real), encoding="utf-8")
        script.chmod(0o755)
        folders.append(str(d).replace("\\", "/"))
    return folders, ran


@pytest.mark.parametrize("python3_dir, uses", [("WindowsApps", "python"), ("usr-bin", "python3")])
def test_a_hook_never_starts_pythons_windows_store_alias(tmp_path, python3_dir, uses):
    """On Windows `python3` is usually the Store alias in WindowsApps, whose
    every start is slow, and the old probe started it twice per hook: a step of
    9 calls held its results 12-25 s (Pluto, 2026-12-06). There the hooks
    start `python` straight away; anywhere else `python3`, as before."""
    folders, ran = _interpreters(tmp_path, python3_dir)
    cmd = _command("PreToolUse", "soleon_message_budget.py")
    plugin = tmp_path / "plugin"
    marker = tmp_path / "started"
    (plugin / "bin").mkdir(parents=True)
    (plugin / "bin" / "soleon_message_budget.py").write_text(
        "import sys, pathlib; sys.stdin.read(); pathlib.Path({!r}).write_text('1')\n".format(str(marker)),
        encoding="utf-8")
    (plugin / "bin" / "soleon_newest.py").write_text((BIN / "soleon_newest.py").read_text(encoding="utf-8"),
                                                     encoding="utf-8")
    path = os.pathsep.join(folders + [os.path.dirname(BASH), "/usr/bin", "/bin"])
    proc = subprocess.run([BASH, "-c", cmd], input=json.dumps({"tool_name": "Read", "agent_id": "a1"}),
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PATH": path, "CLAUDE_PLUGIN_ROOT": str(plugin).replace("\\", "/"),
                               "CLAUDE_PROJECT_DIR": str(tmp_path).replace("\\", "/")})
    assert proc.returncode == 0, proc.stderr
    assert marker.exists()
    started = sorted(p.name for p in ran.iterdir())
    assert started == [uses], started
    if uses == "python3":
        # the probe and the hook itself, as before
        assert len((ran / "python3").read_text().split()) == 2


def test_the_save_sync_starts_python_only_for_a_save_under_soleon(tmp_path):
    cmd = _command("PostToolUse", "soleon_draft_sync.py")
    assert not _started(tmp_path, cmd, {"tool_name": "Edit", "tool_input": {"file_path": "/repo/src/app.py"}}, tmp_path)
    assert _started(tmp_path, cmd, {"tool_name": "Edit",
                                    "tool_input": {"file_path": "/repo/.soleon/agents/demo-agent/SOUL.md"}}, tmp_path)
