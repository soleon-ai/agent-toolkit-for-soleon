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


#: The files a copy rewrites for its own name (dev_live._RENAMED_DIRS holding the main plugin's tool prefix).
def _renamed():
    return {f for f in _files(PLUGIN) if f.split("/")[0] in dev_live._RENAMED_DIRS
            and Path(f).suffix in (".py", ".sh", ".json")
            and (dev_live.MAIN_TOOL_PREFIX in (PLUGIN / f).read_text(encoding="utf-8")
                 or "soleon@agent-toolkit-for-soleon" in (PLUGIN / f).read_text(encoding="utf-8"))}


def _assert_is_the_plugin_for(target: Path, name: str):
    """Every plugin file, the hooks included; only the name-bound files differ, and only in the copy's
    own tool names; plus the record of the tree it was built from."""
    assert _files(target) == sorted(_files(PLUGIN) + [dev_live.BUILT_FROM])
    renamed = _renamed()
    assert "hooks/hooks.json" in renamed and "hooks/soleon_ask_before_production.sh" in renamed
    for f in _files(PLUGIN):
        if f in renamed or f in (".claude-plugin/plugin.json", ".mcp.json"):
            continue
        assert (target / f).read_bytes() == (PLUGIN / f).read_bytes(), f
    hooks = json.loads((target / "hooks/hooks.json").read_text(encoding="utf-8"))
    matcher = hooks["hooks"]["PreToolUse"][0]["matcher"]
    assert matcher.startswith("^mcp__plugin_{}_soleon__(".format(name)), matcher
    script = (target / "hooks/soleon_ask_before_production.sh").read_bytes().decode("utf-8")
    assert "\r" not in script  # a CRLF checkout's script must still run under sh
    assert "mcp__plugin_soleon_soleon__" not in script and "mcp__plugin_{}_soleon__".format(name) in script
    assert '"{0}@{0}"'.format(name) in script and "soleon@agent-toolkit-for-soleon\"" not in script
    kb = (target / "bin/soleon_kb_refresh.py").read_text(encoding="utf-8")
    assert 'SERVER = "mcp__plugin_{}_soleon"'.format(name) in kb
    built = json.loads((target / dev_live.BUILT_FROM).read_text(encoding="utf-8"))
    assert set(built) == {"repo", "commit", "branch", "dirty"}
    assert Path(built["repo"]).resolve() == PLUGIN.resolve().parents[1]


def test_the_prod_copy_is_the_plugin_renamed_and_pointed_at_prod(tmp_path):
    target = dev_live.build_prod_copy(tmp_path)
    assert target == tmp_path / "plugins" / "soleon-oppizi-prod"
    _assert_is_the_plugin_for(target, "soleon-oppizi-prod")

    manifest = json.loads((target / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    source = json.loads((PLUGIN / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "soleon-oppizi-prod"
    assert manifest["version"] == source["version"]
    assert manifest["userConfig"]["server_url"]["default"] == "https://oppizi.mcp.soleon.ai/mcp"

    mcp = json.loads((target / ".mcp.json").read_text(encoding="utf-8"))
    assert {e["url"] for e in mcp["mcpServers"].values()} == {"https://oppizi.mcp.soleon.ai/mcp"}
    source_mcp = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))
    assert [e["oauth"] for e in mcp["mcpServers"].values()] == [
        e["oauth"] for e in source_mcp["mcpServers"].values()]

    market = json.loads((tmp_path / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
    assert market["name"] == "soleon-oppizi-prod"
    # A relative source is what makes Claude Code load the copy in place.
    assert market["plugins"] == [{"name": "soleon-oppizi-prod", "source": "./plugins/soleon-oppizi-prod",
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


def _installed(tmp_path, install_path, name="soleon-oppizi-prod", version="1.0.31", extra=None):
    installed = tmp_path / "installed_plugins.json"
    plugins = {"{0}@{0}".format(name): [{"scope": "user", "installPath": str(install_path), "version": version,
                                         "installedAt": "2026-11-20T13:38:21.490Z"}]}
    plugins.update(extra or {})
    installed.write_text(json.dumps({"version": 2, "plugins": plugins}), encoding="utf-8")
    return installed


def test_the_installed_copy_goes_under_its_own_version_and_the_record_follows(tmp_path):
    """2026-12-12: refilled in place, the cache's soleon-oppizi-prod/1.0.31 held 1.0.38 and soleon-pluto/1.0.38
    held 1.0.39. The copy is installed under its real version, the record points there, and the old
    folder goes."""
    built = dev_live.build_prod_copy(tmp_path / "market")
    version = dev_live.plugin_version(built)
    cache = tmp_path / "cache"
    stale = cache / "soleon-oppizi-prod" / "soleon-oppizi-prod" / "1.0.31"
    (stale / "hooks").mkdir(parents=True)
    (stale / "hooks" / "hooks.json").write_text("{}", encoding="utf-8")
    installed = _installed(tmp_path, stale)
    fresh = cache / "soleon-oppizi-prod" / "soleon-oppizi-prod" / version
    assert dev_live.refresh_installed_prod(built, installed, cache) == [str(fresh)]
    assert _files(fresh) == _files(built)
    assert not stale.exists()
    (entry,) = json.loads(installed.read_text(encoding="utf-8"))["plugins"]["soleon-oppizi-prod@soleon-oppizi-prod"]
    assert entry["installPath"] == str(fresh) and entry["version"] == version
    assert entry["installedAt"] == "2026-11-20T13:38:21.490Z" and entry["lastUpdated"].endswith("Z")
    # A second refresh of the same version rewrites that folder and keeps the record.
    (fresh / "leftover.txt").write_text("x", encoding="utf-8")
    assert dev_live.refresh_installed_prod(built, installed, cache) == [str(fresh)]
    assert not (fresh / "leftover.txt").exists()


def test_a_retired_folder_forwards_an_open_sessions_hooks_to_the_new_version(tmp_path):
    """A session open on the old folder keeps its hook list: its hooks must still run, from the new
    version, never fail on a missing file (a PreToolUse hook exiting 2 blocks the tool call)."""
    import subprocess
    import sys
    built = dev_live.build_env_copy("pluto", tmp_path / "market")
    cache = tmp_path / "cache"
    old = cache / "soleon-pluto" / "soleon-pluto" / "1.0.38"
    import shutil
    shutil.copytree(built, old)
    (old / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "soleon-pluto", "version": "1.0.38"}),
                                                       encoding="utf-8")
    (old / "bin" / "probe.py").write_text("print('old')\n", encoding="utf-8")
    dev_live.refresh_installed(built, "soleon-pluto", _installed(tmp_path, old, name="soleon-pluto",
                                                                  version="1.0.38"), cache)
    assert _files(old) == sorted(dev_live.RETIRED_KEEP)
    fresh = cache / "soleon-pluto" / "soleon-pluto" / dev_live.plugin_version(built)
    (fresh / "bin" / "probe.py").write_text("print('new')\n", encoding="utf-8")
    ran = subprocess.run([sys.executable, str(old / "bin" / "soleon_newest.py"), str(old / "bin" / "probe.py")],
                         capture_output=True, text=True, timeout=30)
    assert ran.returncode == 0 and ran.stdout.strip() == "new", ran.stderr


def test_an_old_folder_another_record_still_names_is_kept(tmp_path):
    built = dev_live.build_prod_copy(tmp_path / "market")
    cache = tmp_path / "cache"
    stale = cache / "soleon-oppizi-prod" / "soleon-oppizi-prod" / "1.0.31"
    stale.mkdir(parents=True)
    other = {"something@else": [{"scope": "user", "installPath": str(stale), "version": "1.0.31"}]}
    dev_live.refresh_installed_prod(built, _installed(tmp_path, stale, extra=other), cache)
    assert stale.is_dir()


def test_a_folder_outside_the_plugin_cache_is_never_touched(tmp_path):
    built = dev_live.build_prod_copy(tmp_path / "market")
    elsewhere = tmp_path / "somewhere-else"
    (elsewhere / "keep.txt").parent.mkdir(parents=True)
    (elsewhere / "keep.txt").write_text("mine", encoding="utf-8")
    installed = _installed(tmp_path, elsewhere)
    before = installed.read_text(encoding="utf-8")
    assert dev_live.refresh_installed_prod(built, installed, tmp_path / "cache") == []
    assert (elsewhere / "keep.txt").read_text(encoding="utf-8") == "mine"
    assert installed.read_text(encoding="utf-8") == before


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


@pytest.mark.parametrize("env,name,url", [
    # Oppizi signs in at its own address, under a name of its own (Dan, 2026-12-17: the old
    # soleon-pluto name kept every running conversation on the shared address).
    ("pluto", "soleon-oppizi-pluto", "https://oppizi.mcp-pluto.soleon.ai/mcp"),
    ("dev", "soleon-oppizi-dev", "https://oppizi.mcp-dev.soleon.ai/mcp"),
])
def test_an_env_copy_is_the_plugin_renamed_and_pointed_at_that_env(tmp_path, env, name, url):
    """Dan, 2026-12-11: a copy for Pluto, so the main plugin stays on dev; and a dev copy, for a machine
    that runs the copies with the main plugin switched off (2026-12-12)."""
    target = dev_live.build_env_copy(env, tmp_path)
    assert target == tmp_path / "plugins" / name
    _assert_is_the_plugin_for(target, name)

    manifest = json.loads((target / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == name
    assert manifest["userConfig"]["server_url"]["default"] == url
    mcp = json.loads((target / ".mcp.json").read_text(encoding="utf-8"))
    assert {e["url"] for e in mcp["mcpServers"].values()} == {url}

    market = json.loads((tmp_path / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
    assert market["name"] == name
    assert market["plugins"] == [{"name": name, "source": "./plugins/" + name,
                                  "description": "Soleon plugin pointed at " + env}]


@pytest.mark.parametrize("env", ["prod", "Pluto", "a", "pluto/../x", ""])
def test_no_env_copy_for_prod_or_a_bad_name(tmp_path, env):
    with pytest.raises(SystemExit):
        dev_live.build_env_copy(env, tmp_path)
    assert not (tmp_path / "plugins").exists()


def test_sync_finds_the_env_copies_built_here_before(tmp_path):
    for env in ("pluto", "sparta", "dev"):
        dev_live.build_env_copy(env, tmp_path / ".claude" / (dev_live.env_copy_name(env) + "-marketplace"))
    dev_live.build_prod_copy(tmp_path / ".claude" / "soleon-oppizi-prod-marketplace")
    (tmp_path / ".claude" / "soleon-empty-marketplace").mkdir()
    assert dev_live.env_copies_on_this_machine(tmp_path) == ["dev", "pluto", "sparta"]
    # Pluto's copy lives in soleon-oppizi-pluto-marketplace and is still found as Pluto's.
    assert (tmp_path / ".claude" / "soleon-oppizi-pluto-marketplace" / ".claude-plugin").is_dir()


def test_the_installed_env_copy_is_refreshed_and_only_its_own(tmp_path):
    built = dev_live.build_env_copy("pluto", tmp_path / "market")
    version = dev_live.plugin_version(built)
    cache = tmp_path / "cache"
    pluto = cache / "soleon-pluto" / "soleon-pluto" / "1.0.38"
    prod = cache / "soleon-oppizi-prod" / "soleon-oppizi-prod" / "1.0.38"
    for p in (pluto, prod):
        (p / "hooks").mkdir(parents=True)
    installed = tmp_path / "installed_plugins.json"
    installed.write_text(json.dumps({"version": 2, "plugins": {
        "soleon-pluto@soleon-pluto": [{"scope": "user", "installPath": str(pluto)}],
        "soleon-oppizi-prod@soleon-oppizi-prod": [{"scope": "user", "installPath": str(prod)}]}}), encoding="utf-8")
    fresh = cache / "soleon-pluto" / "soleon-pluto" / version
    assert dev_live.refresh_installed(built, "soleon-pluto", installed, cache) == [str(fresh)]
    assert _files(fresh) == _files(built) and not pluto.exists() and (prod / "hooks").exists()
    record = json.loads(installed.read_text(encoding="utf-8"))["plugins"]
    assert record["soleon-oppizi-prod@soleon-oppizi-prod"] == [{"scope": "user", "installPath": str(prod)}]


def test_copies_rebuilds_the_prod_copy_and_every_env_copy(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(dev_live, "env_copies_on_this_machine", lambda: ["dev", "pluto"])
    monkeypatch.setattr(dev_live, "env_copy", lambda env: built.append(env) or {"env": env})
    monkeypatch.setattr(dev_live, "refresh_installed_prod", lambda b: [])
    prod_dir = tmp_path / "soleon-oppizi-prod-marketplace"
    out = dev_live.copies(prod_dir)
    assert built == ["dev", "pluto"] and "prod_copy" not in out  # no prod marketplace here: none is made
    dev_live.build_prod_copy(prod_dir)
    assert dev_live.copies(prod_dir)["prod_copy"] == str(prod_dir / "plugins" / "soleon-oppizi-prod")
