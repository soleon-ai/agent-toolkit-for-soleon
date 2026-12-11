"""pull_agent.py fetch: every platform read of a pull, each answer saved exactly
as the server gave it (2026-12-11).

The skill had Claude write each answer to its file by hand. Flyer Builder's
ran to 272 KB (draft), 724 KB (skill files) and 113 KB (tools): Claude Code
saved them to files of its own, and a retyped copy can drop characters."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from _local_emulation_fixtures import (
    BIN, PLUGIN, PULL_ASSETS, SERVER_URL, SLUG, config_envelope, draft_envelope, prompt_envelope, skills_envelope,
    tools_envelope,
)

sys.path.insert(0, str(PULL_ASSETS))
sys.path.insert(0, str(BIN))
import pull_agent  # noqa: E402
from soleon_mcp_client import ToolError  # noqa: E402

BIG = "x" * 300_000  # a skill file text far over what a model should retype


def _channels(*types):
    return {"status": 200, "body": {"channels": ["ci_{}".format(i) for i, _ in enumerate(types)],
                                    "channelsResolved": [{"id": "ci_{}".format(i), "type": t}
                                                         for i, t in enumerate(types)]}}


class Platform:
    """A fake server: answers each read, counts them, and can start cold."""

    def __init__(self, *, bound=("soleon",), cold=0, fail=None):
        self.calls, self.bound, self.cold, self.fail = [], bound, cold, fail or {}

    def __call__(self, server_url):
        self.server_url = server_url
        self._sleep = lambda s: None
        return self

    def list_tools(self):
        return [{"name": "get_agent_system_prompt", "inputSchema": {"properties": {"channel": {}}}},
                {"name": "get_agent_turn_start", "inputSchema": {"properties": {}}}]

    def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        if name in self.fail:
            raise self.fail[name]
        if name in ("list_agent_tools", "get_agent_system_prompt") and self.cold:
            self.cold -= 1
            return {"state": "pending", "call_id": "lc_" + name}
        if name == "get_agent_tool_result":
            return tools_envelope() if arguments["call_id"] == "lc_list_agent_tools" else prompt_envelope()
        skills = skills_envelope()
        skills.setdefault("skills", [{}])[0].setdefault("fileContents", {})["engine/big.py"] = BIG
        return json.loads(json.dumps({
            "get_agent_draft": draft_envelope(True, "1726560000000"),
            "get_agent_config": config_envelope(),
            "get_agent_skills": skills,
            "get_agent_channels": _channels(*self.bound),
            "sync_draft_test_chat": {"status": 200, "body": {"synced": True, "hasDraft": True}},
            "list_agent_tools": tools_envelope(),
            "get_agent_system_prompt": prompt_envelope(),
            "get_agent_workspace_archive": {"status": 200, "body": {"url": "https://s3.example/ws.zip", "files": 0}},
        }[name]))


@pytest.fixture(autouse=True)
def _no_download(monkeypatch):
    monkeypatch.setattr(pull_agent, "_download_zip", lambda url, out: (out.write_bytes(b"PK\x05\x06" + b"\0" * 18), 0)[1])


def _fetch(tmp_path, platform, capsys, **kw):
    agent_dir = tmp_path / ".soleon" / "agents" / SLUG
    agent_dir.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(slug=SLUG, dir=str(agent_dir), server_url=SERVER_URL, plugin_root=str(PLUGIN),
                              channel=kw.get("channel"), after_reads=kw.get("after_reads", False))
    rc = pull_agent.fetch(args, client_factory=platform)
    out, err = capsys.readouterr()
    return rc, json.loads(out.strip().splitlines()[-1]), err, agent_dir


def test_every_answer_is_saved_as_the_server_gave_it(tmp_path, capsys):
    platform = Platform()
    rc, summary, _, agent_dir = _fetch(tmp_path, platform, capsys)
    assert rc == 0
    saved = json.loads((agent_dir / ".pull" / "skills.json").read_text(encoding="utf-8"))
    assert saved["skills"][0]["fileContents"]["engine/big.py"] == BIG  # whole, never retyped
    assert json.loads((agent_dir / ".pull" / "draft.json").read_text(encoding="utf-8")) == draft_envelope(True, "1726560000000")
    assert json.loads((agent_dir / "tools.json").read_text(encoding="utf-8")) == tools_envelope()
    assert json.loads((agent_dir / "prompt.json").read_text(encoding="utf-8")) == prompt_envelope()
    for name in ("config.json", "channels.json", "workspace.json", "workspace.zip", "platform.json"):
        assert (agent_dir / ".pull" / name).is_file(), name
    assert summary["channel"] == "soleon" and summary["hasDraft"] is True
    assert summary["model"]["suggested"]
    assert dict(platform.calls)["get_agent_system_prompt"] == {"slug": SLUG, "app_env": "dev", "channel": "soleon"}


def test_a_cold_container_is_waited_for_and_said_once(tmp_path, capsys):
    rc, summary, err, agent_dir = _fetch(tmp_path, Platform(cold=2), capsys)
    assert rc == 0 and err.count("container is starting") == 1
    assert json.loads((agent_dir / "tools.json").read_text(encoding="utf-8")) == tools_envelope()
    assert summary["notes"] == ["the agent's container was starting, so the pull waited for it"]


def test_the_channel_is_asked_when_there_is_no_clear_one_then_only_the_rest_is_read(tmp_path, capsys):
    platform = Platform(bound=("slack", "api"))
    rc, answer, _, agent_dir = _fetch(tmp_path, platform, capsys)
    assert rc == 0 and answer["ask"] == "channel" and answer["bound"] == ["slack", "api"]
    assert not (agent_dir / "prompt.json").exists()
    platform.calls.clear()
    rc, summary, _, _ = _fetch(tmp_path, platform, capsys, channel="api", after_reads=True)
    assert rc == 0 and summary["channel"] == "api"
    assert [c[0] for c in platform.calls] == ["get_agent_system_prompt", "get_agent_workspace_archive"]


def test_an_agent_you_cannot_open_stops_and_writes_nothing(tmp_path, capsys):
    platform = Platform(fail={"get_agent_draft": ToolError("NOT_FOUND", {"error": "NOT_FOUND"})})
    with pytest.raises(SystemExit) as exc:
        _fetch(tmp_path, platform, capsys)
    assert "could not be read" in str(exc.value) or "NOT_FOUND" in str(exc.value)
    assert not list((tmp_path / ".soleon" / "agents" / SLUG).rglob("*.json"))
