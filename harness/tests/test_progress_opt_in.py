"""Progress checks run only when the run asked for progress messages (2026-12-12).

On Soleon's HTTP channel progress messages are made only for a request that opts in (`soleon_progress`).
A Flyer Studio run that did not ask made 98 "Progress message" decisions locally and none on Soleon.
SOLEON_PROGRESS decides; unset, a run an app drives (SOLEON_ACTIVITY set) did not ask, and an interactive
session keeps the agent's setting."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from _local_emulation_fixtures import BIN, PLUGIN

sys.path.insert(0, str(BIN))
import soleon_progress as progress  # noqa: E402

BASH = shutil.which("bash")


@pytest.mark.parametrize("env, asked", [
    ({}, True),                                               # an interactive session: the agent's setting
    ({"SOLEON_ACTIVITY": '{"feed": "/x.jsonl"}'}, False),     # an app drives it and did not ask
    ({"SOLEON_ACTIVITY": '{"feed": "/x.jsonl"}', "SOLEON_PROGRESS": "1"}, True),
    ({"SOLEON_PROGRESS": "0"}, False),
    ({"SOLEON_PROGRESS": "true"}, True),
    ({"SOLEON_PROGRESS": "off"}, False),
    ({"SOLEON_PROGRESS": ""}, True),                          # empty is unset
])
def test_opted_in(env, asked):
    assert progress.opted_in(env) is asked


def test_the_setting_reads_as_off_when_the_run_did_not_ask(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"loop": {"progressMessages": {"frequency": "verbose"}}}),
                                          encoding="utf-8")
    monkeypatch.delenv("SOLEON_PROGRESS", raising=False)
    monkeypatch.delenv("SOLEON_ACTIVITY", raising=False)
    assert progress.setting(tmp_path) == {"frequency": "verbose", "guidance": ""}
    monkeypatch.setenv("SOLEON_ACTIVITY", '{"feed": "/x.jsonl"}')
    assert progress.setting(tmp_path) == {}
    monkeypatch.setenv("SOLEON_PROGRESS", "1")
    assert progress.setting(tmp_path)["frequency"] == "verbose"


def _progress_command():
    hooks = json.loads((PLUGIN / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    (cmd,) = [h["command"] for g in hooks["PostToolUse"] for h in g["hooks"] if "soleon_progress.py" in h["command"]]
    return cmd


@pytest.mark.skipif(BASH is None, reason="needs bash, as Claude Code runs hooks")
@pytest.mark.parametrize("env, starts_python", [
    ({}, True),
    ({"SOLEON_ACTIVITY": "{}"}, False),
    ({"SOLEON_ACTIVITY": "{}", "SOLEON_PROGRESS": "1"}, True),
    ({"SOLEON_PROGRESS": "0"}, False),
])
def test_the_hook_starts_no_python_when_the_run_did_not_ask(tmp_path, env, starts_python):
    """The gate is shell, so a run that did not ask pays no Python start per tool call."""
    (tmp_path / ".soleon" / "agents").mkdir(parents=True)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    marker = tmp_path / "python-ran"
    for name in ("python3", "python"):
        (fake / name).write_text("#!/bin/sh\ntouch '{}'\ncat >/dev/null\n".format(marker), encoding="utf-8")
        os.chmod(fake / name, 0o755)
    run_env = {"PATH": "{}:/usr/bin:/bin".format(fake), "CLAUDE_PROJECT_DIR": str(tmp_path),
               "CLAUDE_PLUGIN_ROOT": str(PLUGIN), **env}
    hook = json.dumps({"agent_id": "a1", "agent_type": "demo-agent", "tool_name": "Read"})
    subprocess.run([BASH, "-c", _progress_command()], input=hook, text=True, env=run_env, timeout=20, check=False)
    assert marker.exists() is starts_python
