"""Several enabled copies of the plugin act on a pulled agent ONCE, and never move it (2026-12-12).

flyer-builder, pulled with soleon-pluto, was re-materialized twice onto soleon-dev by soleon-dev's
PreToolUse(Agent) hook (the only copy that still shipped hooks), and then ran on dev's server. Every copy
now ships the hooks, and each acts only on the agents pulled with it (bin/soleon_owner.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from _local_emulation_fixtures import BIN

sys.path.insert(0, str(BIN))
import soleon_draft_sync as sync  # noqa: E402
import soleon_message_budget as budget  # noqa: E402
import soleon_owner as owner  # noqa: E402
import soleon_pull_refresh as refresh  # noqa: E402
import soleon_turn_hooks as turn_hooks  # noqa: E402

PLUTO = "https://mcp-pluto.soleon.ai/mcp"
DEV = "https://mcp-dev.soleon.ai/mcp"


def _copy(root: Path, name: str, url: str, version: str = "1.0.40") -> Path:
    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": name, "version": version}),
                                                       encoding="utf-8")
    (root / ".mcp.json").write_text(json.dumps({"mcpServers": {"soleon": {"url": url}}}), encoding="utf-8")
    return root


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Two enabled copies in the plugin cache and a project with one agent pulled with soleon-pluto."""
    cache = tmp_path / "cache"
    pluto = _copy(cache / "soleon-pluto" / "soleon-pluto" / "1.0.40", "soleon-pluto", PLUTO)
    dev = _copy(cache / "soleon-dev" / "soleon-dev" / "1.0.40", "soleon-dev", DEV)
    settings = tmp_path / "claude" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"enabledPlugins": {"soleon-pluto@soleon-pluto": True,
                                                       "soleon-dev@soleon-dev": True,
                                                       "soleon@agent-toolkit-for-soleon": False}}),
                        encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(settings.parent))
    project = tmp_path / "project"
    agent = project / ".soleon" / "agents" / "flyer-builder"
    agent.mkdir(parents=True)
    pull = {"slug": "flyer-builder", "serverUrl": PLUTO, "appEnv": "dev",
            "pluginRoot": str(tmp_path / "home" / "soleon-pluto-marketplace" / "plugins" / "soleon-pluto")}
    (agent / "pull.json").write_text(json.dumps(pull), encoding="utf-8")
    return SimpleNamespace(pluto=pluto, dev=dev, agent=agent, project=project, pull=pull, monkeypatch=monkeypatch)


def _running(m, root: Path):
    m.monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(root))


def test_only_the_copy_it_was_pulled_with_acts(machine):
    _running(machine, machine.pluto)
    assert owner.acts_on(machine.agent)
    _running(machine, machine.dev)
    assert not owner.acts_on(machine.agent)


def test_the_owner_is_named_by_the_folder_even_once_it_is_gone(machine):
    """A marketplace copy's `plugins/<name>` or a cache's `<name>/<version>` names the plugin."""
    assert owner.plugin_name_at(machine.pull["pluginRoot"]) == "soleon-pluto"
    assert owner.plugin_name_at("/x/cache/soleon-prod/soleon-prod/1.0.31") == "soleon-prod"
    assert owner.plugin_name_at(machine.pluto) == "soleon-pluto"


def test_an_agent_whose_copy_is_switched_off_is_adopted_by_the_copy_on_its_server(machine):
    pull = dict(machine.pull, pluginRoot="/x/cache/agent-toolkit-for-soleon/soleon/1.0.31", serverUrl=DEV)
    _running(machine, machine.dev)
    assert owner.acts_on(machine.agent, pull)
    _running(machine, machine.pluto)
    assert not owner.acts_on(machine.agent, pull)


def test_a_pull_that_never_recorded_its_copy_is_acted_on_by_every_copy(machine):
    pull = {k: v for k, v in machine.pull.items() if k != "pluginRoot"}
    for root in (machine.pluto, machine.dev):
        _running(machine, root)
        assert owner.acts_on(machine.agent, pull)


def test_unreadable_settings_leave_it_to_the_owner(machine):
    machine.monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(machine.project / "nowhere"))
    _running(machine, machine.dev)
    assert not owner.acts_on(machine.agent, dict(machine.pull, serverUrl=DEV))


def test_another_copys_hook_never_moves_the_agent(machine):
    """The Agent-tool hook of soleon-dev: nothing materialized, nothing said."""
    _running(machine, machine.dev)
    ran = []
    assert refresh.check_agent(machine.agent, client_factory=lambda url: pytest.fail("no read"),
                               runner=lambda *a, **k: ran.append(a)) is None
    assert ran == []
    # follow_plugin itself refuses to move an agent across copies.
    assert refresh.follow_plugin(machine.agent, machine.pull, runner=lambda *a, **k: ran.append(a)) is None
    assert ran == []


def test_the_owners_hook_still_follows_a_newer_version_of_itself(machine):
    _running(machine, machine.pluto)
    ran = []

    def runner(cmd, **kw):
        ran.append(cmd)
        (machine.agent / "pull.json").write_text(json.dumps(dict(machine.pull, pluginRoot=cmd[cmd.index(
            "--plugin-root") + 1])), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    said = refresh.follow_plugin(machine.agent, machine.pull, runner=runner)
    assert said and "now runs the installed plugin (1.0.40)" in said
    assert ran and ran[0][ran[0].index("--plugin-root") + 1] == str(machine.pluto)


def test_the_hooks_of_another_copy_skip_the_agent(machine):
    hook = {"agent_type": "flyer-builder", "cwd": str(machine.project), "agent_id": "a1"}
    _running(machine, machine.dev)
    assert budget._pulled_agent_of(hook) is None
    assert turn_hooks.agent_dir_of(hook) is None
    _running(machine, machine.pluto)
    assert budget._pulled_agent_of(hook) == (machine.agent, False)
    assert turn_hooks.agent_dir_of(hook) == machine.agent


def test_a_save_is_pushed_by_the_owner_only(machine):
    saved = machine.agent / "SOUL.md"
    saved.write_text("# soul", encoding="utf-8")
    hook = json.dumps({"tool_name": "Write", "tool_input": {"file_path": str(saved)}})
    _running(machine, machine.dev)
    import io
    assert sync.main(io.StringIO(hook), client_factory=lambda url: pytest.fail("pushed by another copy")) == 0


def test_the_request_capture_is_written_once(machine, tmp_path):
    hook = {"tool_name": "Agent", "cwd": str(machine.project),
            "tool_input": {"subagent_type": "flyer-builder", "prompt": "make a flyer"}}
    _running(machine, machine.dev)
    turn_hooks.capture(hook)
    assert not (machine.agent / turn_hooks.REQUEST_FILE).exists()
    _running(machine, machine.pluto)
    turn_hooks.capture(hook)
    assert json.loads((machine.agent / turn_hooks.REQUEST_FILE).read_text(encoding="utf-8"))["request"] == \
        "make a flyer"
