"""harness/dev_live.py — the live checkout's sync and the generated prod copy (2026-11-20)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import dev_live

PLUGIN = Path(dev_live.PLUGIN)


def _files(root: Path):
    return sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")


def test_the_prod_copy_is_the_plugin_renamed_and_pointed_at_prod(tmp_path):
    target = dev_live.build_prod_copy(tmp_path)
    assert target == tmp_path / "plugins" / "soleon-prod"
    # The copy is the plugin WITHOUT its hooks (they would act twice on every
    # pulled agent); everything else is verbatim.
    assert _files(target) == [f for f in _files(PLUGIN) if not f.startswith("hooks/")]
    assert not (target / "hooks").exists()

    manifest = json.loads((target / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    source = json.loads((PLUGIN / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "soleon-prod"
    assert manifest["version"] == source["version"]
    assert manifest["userConfig"]["server_url"]["default"] == "https://mcp.oppizi.com/mcp"

    mcp = json.loads((target / ".mcp.json").read_text(encoding="utf-8"))
    assert {e["url"] for e in mcp["mcpServers"].values()} == {"https://mcp.oppizi.com/mcp"}
    source_mcp = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))
    assert [e["oauth"] for e in mcp["mcpServers"].values()] == [
        e["oauth"] for e in source_mcp["mcpServers"].values()]

    market = json.loads((tmp_path / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
    assert market["name"] == "soleon-prod"
    # A relative source is what makes Claude Code load the copy in place.
    assert market["plugins"] == [{"name": "soleon-prod", "source": "./plugins/soleon-prod",
                                  "description": "Soleon plugin pointed at PROD"}]

    skill = "skills/pull-agent/SKILL.md"
    assert (target / skill).read_bytes() == (PLUGIN / skill).read_bytes()


def test_a_rebuild_drops_files_the_plugin_no_longer_has(tmp_path):
    target = dev_live.build_prod_copy(tmp_path)
    stale = target / "skills" / "retired-skill" / "SKILL.md"
    stale.parent.mkdir(parents=True)
    stale.write_text("old", encoding="utf-8")
    dev_live.build_prod_copy(tmp_path)
    assert not stale.exists()


def _installed(tmp_path, install_path):
    installed = tmp_path / "installed_plugins.json"
    installed.write_text(json.dumps({"version": 2, "plugins": {"soleon-prod@soleon-prod": [
        {"scope": "user", "installPath": str(install_path), "version": "1.0.31"}]}}), encoding="utf-8")
    return installed


def test_the_installed_prod_copy_is_refreshed_from_the_rebuild(tmp_path):
    """Claude Code runs the copy in its install cache; a same-version rebuild
    never reached it, so the stale copy's hooks pushed every save twice
    (2026-11-22)."""
    built = dev_live.build_prod_copy(tmp_path / "market")
    cache = tmp_path / "cache"
    stale = cache / "soleon-prod" / "soleon-prod" / "1.0.31"
    (stale / "hooks").mkdir(parents=True)
    (stale / "hooks" / "hooks.json").write_text("{}", encoding="utf-8")
    refreshed = dev_live.refresh_installed_prod(built, _installed(tmp_path, stale), cache)
    assert refreshed == [str(stale)]
    assert not (stale / "hooks").exists()
    assert _files(stale) == _files(built)


def test_a_folder_outside_the_plugin_cache_is_never_touched(tmp_path):
    built = dev_live.build_prod_copy(tmp_path / "market")
    elsewhere = tmp_path / "somewhere-else"
    (elsewhere / "keep.txt").parent.mkdir(parents=True)
    (elsewhere / "keep.txt").write_text("mine", encoding="utf-8")
    assert dev_live.refresh_installed_prod(built, _installed(tmp_path, elsewhere), tmp_path / "cache") == []
    assert (elsewhere / "keep.txt").read_text(encoding="utf-8") == "mine"


def test_no_installed_prod_copy_is_fine(tmp_path):
    built = dev_live.build_prod_copy(tmp_path / "market")
    assert dev_live.refresh_installed_prod(built, tmp_path / "missing.json", tmp_path / "cache") == []


@pytest.mark.parametrize("state, says", [
    ({"branch": "feat/x", "local_changes": False}, "not 'live'"),
    ({"branch": "live", "local_changes": True}, "local changes"),
])
def test_sync_never_moves_a_checkout_it_could_lose_work_in(monkeypatch, state, says):
    base = {"checkout": "/x", "head": "abc", "version": "1.0.0", "behind_origin_main": 3}
    monkeypatch.setattr(dev_live, "status", lambda: {**base, **state})
    moved = []
    monkeypatch.setattr(dev_live, "git", lambda *a, **k: moved.append(a))
    with pytest.raises(SystemExit) as exc:
        dev_live.sync(None)
    assert says in str(exc.value) and moved == []


def test_an_env_copy_is_the_plugin_renamed_and_pointed_at_that_env(tmp_path):
    """Dan, 2026-12-11: a copy for Pluto, so the main plugin stays on dev."""
    target = dev_live.build_env_copy("pluto", tmp_path)
    assert target == tmp_path / "plugins" / "soleon-pluto"
    assert _files(target) == [f for f in _files(PLUGIN) if not f.startswith("hooks/")]

    manifest = json.loads((target / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "soleon-pluto"
    assert manifest["userConfig"]["server_url"]["default"] == "https://mcp-pluto.soleon.ai/mcp"
    mcp = json.loads((target / ".mcp.json").read_text(encoding="utf-8"))
    assert {e["url"] for e in mcp["mcpServers"].values()} == {"https://mcp-pluto.soleon.ai/mcp"}

    market = json.loads((tmp_path / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
    assert market["name"] == "soleon-pluto"
    assert market["plugins"] == [{"name": "soleon-pluto", "source": "./plugins/soleon-pluto",
                                  "description": "Soleon plugin pointed at pluto"}]


@pytest.mark.parametrize("env", ["dev", "prod", "Pluto", "a", "pluto/../x", ""])
def test_no_env_copy_for_dev_prod_or_a_bad_name(tmp_path, env):
    with pytest.raises(SystemExit):
        dev_live.build_env_copy(env, tmp_path)
    assert not (tmp_path / "plugins").exists()


def test_sync_finds_the_env_copies_built_here_before(tmp_path):
    for env in ("pluto", "sparta"):
        dev_live.build_env_copy(env, tmp_path / ".claude" / "soleon-{}-marketplace".format(env))
    dev_live.build_prod_copy(tmp_path / ".claude" / "soleon-prod-marketplace")
    (tmp_path / ".claude" / "soleon-empty-marketplace").mkdir()
    assert dev_live.env_copies_on_this_machine(tmp_path) == ["pluto", "sparta"]


def test_the_installed_env_copy_is_refreshed_and_only_its_own(tmp_path):
    built = dev_live.build_env_copy("pluto", tmp_path / "market")
    cache = tmp_path / "cache"
    pluto = cache / "soleon-pluto" / "soleon-pluto" / "1.0.39"
    prod = cache / "soleon-prod" / "soleon-prod" / "1.0.39"
    for p in (pluto, prod):
        (p / "hooks").mkdir(parents=True)
    installed = tmp_path / "installed_plugins.json"
    installed.write_text(json.dumps({"version": 2, "plugins": {
        "soleon-pluto@soleon-pluto": [{"scope": "user", "installPath": str(pluto)}],
        "soleon-prod@soleon-prod": [{"scope": "user", "installPath": str(prod)}]}}), encoding="utf-8")
    assert dev_live.refresh_installed(built, "soleon-pluto", installed, cache) == [str(pluto)]
    assert _files(pluto) == _files(built) and (prod / "hooks").exists()