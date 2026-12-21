#!/usr/bin/env python3
"""Keep a developer's LIVE toolkit checkout current, and build the prod copy from it.

    python3 harness/dev_live.py sync          # fast-forward to origin/main, rebuild the prod copy
    python3 harness/dev_live.py prod-copy     # rebuild the prod copy only
    python3 harness/dev_live.py env-copy --env pluto   # build soleon-oppizi-pluto, pointed at oppizi.mcp-pluto.soleon.ai
    python3 harness/dev_live.py copies        # rebuild every copy on this machine from this checkout, any branch
    python3 harness/dev_live.py status        # what is live, and how far behind origin/main

The live loop (CLAUDE.md, "Developing the toolkit"): the `agent-toolkit-for-soleon` marketplace is
added from a LOCAL checkout of this repo instead of GitHub. Its plugin entry is a
relative path (`./plugins/soleon`), and Claude Code loads such a plugin IN PLACE
(code.claude.com/docs/en/plugins/loading.md, "In-place and copied plugins"), so
an edit there takes effect on `/reload-plugins` with no version bump and no
publish. This script is run from inside that checkout (the repo it lives in).

The prod copy is the same plugin under the name `soleon-oppizi-prod`, pointed at the
prod server, written as its own one-plugin marketplace (default
~/.claude/soleon-oppizi-prod-marketplace). It is generated, never hand-edited: a hand
copy of 1.0.9 sat unchanged from 2026-11-02 while the plugin reached 1.0.30.
An env copy (`soleon-<env>`, ~/.claude/soleon-<env>-marketplace) is built the
same way for one env's toolkit server, and `sync` rebuilds every one it finds.

`sync` refuses to move a checkout that has local changes or is not on the
`live` branch; it never discards work. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "plugins" / "soleon"
LIVE_BRANCH = "live"
#: Oppizi's own toolkit address on prod: the shared `mcp.soleon.ai` signs in against
#: the platform's list, which no longer holds its people (2026-12-21).
PROD_URL = "https://oppizi.mcp.soleon.ai/mcp"
PROD_NAME = "soleon-oppizi-prod"
DEFAULT_PROD_DIR = Path.home() / ".claude" / (PROD_NAME + "-marketplace")
#: Never copied into the prod copy: bytecode and editor droppings.
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")


def git(*args: str, repo: Path = REPO) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("git {} failed: {}".format(" ".join(args), out.stderr.strip()))
    return out.stdout.strip()


def plugin_version(plugin: Path = PLUGIN) -> str:
    return json.loads((plugin / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["version"]


#: An env copy is named `soleon-{env}` and talks to that env's toolkit server, so
#: one person can work on dev and their own env side by side without
#: re-pointing the main plugin for every session (Dan, 2026-12-11: a copy for
#: Pluto). `prod` has its own copy (`prod-copy`). A `dev` copy (`soleon-oppizi-dev`)
#: exists for a machine that runs the copies with the main plugin switched off.
_ENV_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,19}[a-z0-9]$")
_NOT_ENV_COPIES = ("prod",)


def env_copy_name(env: str) -> str:
    """`soleon-{env}`, or `soleon-{org}-{env}` for an env whose copy signs in to one
    organization's own list. The organization is part of the NAME because Claude
    Code keeps a running conversation on the server address it started with for a
    plugin of the same name: a new address under the old name reached nobody until
    every VS Code window reloaded (Dan, 2026-12-17). A new name is a new plugin,
    which `/reload-plugins` loads with its own address."""
    if not _ENV_RE.match(env) or env in _NOT_ENV_COPIES:
        raise SystemExit("no env copy for {!r}: prod is `prod-copy`, and an env name is lowercase "
                         "letters, digits and hyphens".format(env))
    org = _ENV_ORGANIZATION.get(env)
    return "soleon-{}-{}".format(org, env) if org else "soleon-" + env


#: The organization whose own toolkit address an env's copy uses. An organization
#: with its own sign-in list signs in at `{org}.mcp-{env}`; the shared `mcp-{env}`
#: signs in against the platform's list, which no longer holds its people
#: (Dan, 2026-12-16: Oppizi on Pluto; dev since 2026-12-21, where the shared
#: address signs nobody in to the toolkit). An env not named here uses the shared one.
_ENV_ORGANIZATION = {"dev": "oppizi", "pluto": "oppizi"}


def env_url(env: str) -> str:
    org = _ENV_ORGANIZATION.get(env)
    return "https://{}mcp-{}.soleon.ai/mcp".format(org + "." if org else "", env)


def env_copy_dir(env: str) -> Path:
    return Path.home() / ".claude" / (env_copy_name(env) + "-marketplace")


def env_copies_on_this_machine(home: Optional[Path] = None) -> List[str]:
    """The envs whose copy was built here before: `sync` rebuilds each one."""
    root = (home or Path.home()) / ".claude"
    by_org_name = {"{}-{}".format(org, env): env for env, org in _ENV_ORGANIZATION.items()}
    by_org_name[PROD_NAME[len("soleon-"):]] = "prod"  # the prod copy is not an env copy
    found = []
    for d in sorted(root.glob("soleon-*-marketplace")):
        env = d.name[len("soleon-"):-len("-marketplace")]
        env = by_org_name.get(env, env)
        if (env not in _NOT_ENV_COPIES and env not in found and _ENV_RE.match(env)
                and (d / ".claude-plugin" / "marketplace.json").is_file()):
            found.append(env)
    return found


def build_prod_copy(dest: Path, plugin: Path = PLUGIN) -> Path:
    """Write `dest` as a one-plugin marketplace holding `soleon-oppizi-prod`: the plugin
    files verbatim, with only its name, description and server pointed at prod."""
    return build_copy(dest, PROD_NAME, PROD_URL, "PROD copy (oppizi.app.soleon.ai)", "PROD", plugin)


def build_env_copy(env: str, dest: Optional[Path] = None, plugin: Path = PLUGIN) -> Path:
    """Write the `soleon-{env}` copy: the prod copy's recipe, pointed at the env."""
    name = env_copy_name(env)
    return build_copy(dest or env_copy_dir(env), name, env_url(env),
                      "{} copy ({})".format(env, env_url(env)), env, plugin)


#: The tool-name prefix Claude Code gives the main plugin's Soleon tools
#: (`mcp__plugin_<plugin>_<server>__<tool>`). A copy's tools carry its own name,
#: so the files that name tools (the production ask hook's matcher and script,
#: the knowledge-base refresh's allowed tools) are rewritten for the copy.
MAIN_TOOL_PREFIX = "mcp__plugin_soleon_soleon"
_RENAMED_DIRS = ("hooks", "bin")
#: Where a copy records the tree it was built from (bin/soleon_freshness.py reads it).
BUILT_FROM = ".soleon-built-from.json"


def tool_prefix(name: str) -> str:
    return "mcp__plugin_{}_soleon".format(name)


def _source_of(plugin: Path) -> dict:
    """The checkout a copy is built from: its folder, commit and branch (empty
    when it is not a git checkout). Uncommitted changes are recorded as such."""
    repo = plugin.resolve().parents[1]
    out = {"repo": str(repo), "commit": "", "branch": "", "dirty": False}
    try:
        def run(*args: str) -> str:
            proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20)
            return proc.stdout.strip() if proc.returncode == 0 else ""
        out["commit"] = run("rev-parse", "HEAD")
        out["branch"] = run("rev-parse", "--abbrev-ref", "HEAD")
        out["dirty"] = bool(run("status", "--porcelain", "--", str(plugin)))
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def build_copy(dest: Path, name: str, url: str, described: str, pointed_at: str,
               plugin: Path = PLUGIN) -> Path:
    """Write `dest` as a one-plugin marketplace holding `name`: the plugin files
    verbatim, with only its name, description, server and own tool names changed.

    The copy keeps the hooks. They used to be dropped, on the view that the main
    plugin's hooks serve every pulled agent (2026-11-20: with both installed,
    every save was pushed twice); but with the main plugin switched off only the
    one copy that still had hooks ran them, and its Agent hook moved every pulled
    agent onto itself (2026-12-12: flyer-builder, pulled with soleon-pluto, ran
    on dev). Each copy's hooks now act only on the agents pulled with that copy
    (bin/soleon_owner.py), so several copies enabled together act once each."""
    target = dest / "plugins" / name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(plugin, target, ignore=_IGNORE)
    for folder in _RENAMED_DIRS:
        for path in sorted((target / folder).rglob("*")):
            if not path.is_file() or path.suffix not in (".py", ".sh", ".json"):
                continue
            text = path.read_bytes().decode("utf-8")
            new = text.replace(MAIN_TOOL_PREFIX + "_", tool_prefix(name) + "_")
            new = new.replace('"{}"'.format(MAIN_TOOL_PREFIX), '"{}"'.format(tool_prefix(name)))
            if path.suffix == ".sh":
                new = new.replace("\r\n", "\n")  # a Windows checkout's CRLF breaks `sh` (the hook then never asks)
                # The production hook's off switch is read from the plugin's own settings entry.
                new = new.replace('"soleon@agent-toolkit-for-soleon"', '"{0}@{0}"'.format(name))
            if new != text:
                path.write_bytes(new.encode("utf-8"))
    (target / BUILT_FROM).write_text(json.dumps(_source_of(plugin), indent=2) + "\n", encoding="utf-8")

    manifest_path = target / ".claude-plugin" / "plugin.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["name"] = name
    manifest["description"] = described + ", generated by harness/dev_live.py. " + manifest.get("description", "")
    server = manifest.setdefault("userConfig", {}).setdefault("server_url", {})
    server["default"] = url
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    mcp_path = target / ".mcp.json"
    mcp = json.loads(mcp_path.read_text(encoding="utf-8"))
    for entry in mcp.get("mcpServers", {}).values():
        entry["url"] = url  # literal: no reader of the copy may fall back to dev
    mcp_path.write_text(json.dumps(mcp, indent=2) + "\n", encoding="utf-8")

    market_dir = dest / ".claude-plugin"
    market_dir.mkdir(parents=True, exist_ok=True)
    (market_dir / "marketplace.json").write_text(json.dumps({
        "name": name,
        "owner": {"name": "Generated from agent-toolkit-for-soleon by harness/dev_live.py"},
        "plugins": [{"name": name, "source": "./plugins/" + name,
                     "description": "Soleon plugin pointed at " + pointed_at}],
    }, indent=2) + "\n", encoding="utf-8")
    return target


INSTALLED_PLUGINS = Path.home() / ".claude" / "plugins" / "installed_plugins.json"
PLUGIN_CACHE = Path.home() / ".claude" / "plugins" / "cache"


def refresh_installed_prod(built: Path, installed: Path = INSTALLED_PLUGINS,
                           cache: Path = PLUGIN_CACHE) -> List[str]:
    return refresh_installed(built, PROD_NAME, installed, cache)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _now_iso() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def refresh_installed(built: Path, name: str, installed: Path = INSTALLED_PLUGINS,
                      cache: Path = PLUGIN_CACHE) -> List[str]:
    """Install the freshly built copy as the one Claude Code actually runs.

    Claude Code runs a plugin from its install cache
    (`~/.claude/plugins/cache/<market>/<name>/<version>`), copied when the
    plugin was installed or its version changed, and records that folder and
    version in installed_plugins.json. A rebuild that never reached the cache
    left the 1.0.31 prod copy with hooks the generator had stopped writing
    (2026-11-22). Refilling the recorded folder in place fixed that but kept the
    old version's NAME: the cache's `soleon-pluto/1.0.38` held 1.0.39 and
    `soleon-prod/1.0.31` held 1.0.38 (2026-12-12), so a newer version beside
    it (soleon_newest.py), the freshness check and a person reading the folder
    were all told the wrong version.

    So the copy goes to `<cache>/<market>/<name>/<its version>`, every record of
    the plugin is pointed there (installPath, version, lastUpdated), and the
    folder a record named before is removed once nothing names it, only when it
    is inside the plugin cache: emptied down to its manifest and launcher
    (`retire`), so a session still open on it forwards every hook to the new
    version instead of failing (and blocking) until /reload-plugins.
    Returns the cache folders written."""
    try:
        data = json.loads(installed.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    plugins = data.get("plugins") if isinstance(data.get("plugins"), dict) else {}
    key = "{0}@{0}".format(name)
    entries = plugins.get(key)
    entries = entries if isinstance(entries, list) else [entries]
    version = plugin_version(built)
    written: List[str] = []
    old: List[Path] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        path = Path(str(entry.get("installPath") or ""))
        if not str(entry.get("installPath") or "") or not _inside(path, cache):
            continue  # never touch a folder outside Claude Code's plugin cache
        target = path.parent / version
        if target.resolve() == built.resolve():
            continue
        if str(target) not in written:
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(built, target, ignore=_IGNORE)
            written.append(str(target))
        if path.resolve() != target.resolve():
            old.append(path)
        entry["installPath"] = str(target)
        entry["version"] = version
        entry["lastUpdated"] = _now_iso()
    if not written:
        return []
    tmp = installed.with_name(installed.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(installed))
    still_named = {Path(str(e.get("installPath"))).resolve() for v in plugins.values()
                   for e in (v if isinstance(v, list) else [v]) if isinstance(e, dict) and e.get("installPath")}
    for path in old:
        if path.is_dir() and _inside(path, cache) and path.resolve() not in still_named:
            retire(path, Path(written[0]))
    return written


#: What a retired version folder keeps: its manifest (which marks it as a version folder) and the
#: launcher every hook of a session started from it runs through. Claude Code reads a session's hook
#: list once, so a session open while its folder was emptied would run `python <old>/bin/soleon_newest.py
#: <old>/bin/<script>` against a missing file, and a PreToolUse hook that exits 2 BLOCKS the tool call.
#: The launcher forwards to the same script in the newest version beside it (soleon_newest.py).
RETIRED_KEEP = (".claude-plugin/plugin.json", "bin/soleon_newest.py")


def retire(path: Path, current: Path) -> None:
    """Empty a stale version folder down to RETIRED_KEEP (the launcher taken from `current`)."""
    for item in sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        rel = item.relative_to(path).as_posix()
        if item.is_dir():
            try:
                item.rmdir()  # only once empty
            except OSError:
                pass
        elif rel not in RETIRED_KEEP:
            try:
                item.unlink()
            except OSError:
                pass
    if not any(p.is_file() for p in path.rglob("*")):
        shutil.rmtree(path, ignore_errors=True)  # nothing a session could still run from it
        return
    launcher = current / "bin" / "soleon_newest.py"
    if launcher.is_file() and (path / "bin").is_dir():
        shutil.copyfile(str(launcher), str(path / "bin" / "soleon_newest.py"))


def status() -> dict:
    git("fetch", "--quiet", "origin", "main")
    return {
        "checkout": str(REPO),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "head": git("rev-parse", "--short", "HEAD"),
        "version": plugin_version(),
        "behind_origin_main": int(git("rev-list", "--count", "HEAD..origin/main")),
        "local_changes": bool(git("status", "--porcelain")),
    }


def sync(prod_dir: Optional[Path]) -> dict:
    before = status()
    if before["branch"] != LIVE_BRANCH:
        raise SystemExit("refusing to sync: {} is on {!r}, not {!r}. A live checkout only follows "
                         "origin/main; develop on a branch in another worktree, or switch back with "
                         "`git checkout {}`.".format(REPO, before["branch"], LIVE_BRANCH, LIVE_BRANCH))
    if before["local_changes"]:
        raise SystemExit("refusing to sync: {} has local changes (commit or move them first; "
                         "nothing was touched).".format(REPO))
    if before["behind_origin_main"]:
        git("merge", "--ff-only", "--quiet", "origin/main")
    after = status()
    out = {"from": before["version"], "to": after["version"], "head": after["head"],
           "moved": before["head"] != after["head"]}
    if prod_dir is not None:
        built = build_prod_copy(prod_dir)
        out["prod_copy"] = str(built)
        out["prod_installed_refreshed"] = refresh_installed_prod(built)
    out["env_copies"] = [env_copy(env) for env in env_copies_on_this_machine()]
    return out


def env_copy(env: str) -> dict:
    built = build_env_copy(env)
    return {"env": env, "copy": str(built), "server": env_url(env),
            "installed_refreshed": refresh_installed(built, env_copy_name(env))}


def copies(prod_dir: Optional[Path]) -> dict:
    """Rebuild every copy on this machine (the prod copy and each env copy)
    from this checkout as it is, on whatever branch, and refresh what Claude
    Code runs. `sync` does the same after moving a `live` checkout."""
    out: dict = {"version": plugin_version()}
    if prod_dir is not None and (prod_dir / ".claude-plugin" / "marketplace.json").is_file():
        built = build_prod_copy(prod_dir)
        out["prod_copy"] = str(built)
        out["prod_installed_refreshed"] = refresh_installed_prod(built)
    out["env_copies"] = [env_copy(env) for env in env_copies_on_this_machine()]
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("sync", "prod-copy", "env-copy", "copies", "status"))
    ap.add_argument("--prod-dir", type=Path, default=DEFAULT_PROD_DIR,
                    help="where the prod copy's marketplace lives (default: %(default)s)")
    ap.add_argument("--no-prod-copy", action="store_true", help="sync: skip the prod copy")
    ap.add_argument("--env", help="env-copy: the env to build `soleon-<env>` for (e.g. pluto)")
    opts = ap.parse_args(argv)
    if opts.command == "status":
        result = status()
    elif opts.command == "env-copy":
        if not opts.env:
            ap.error("env-copy needs --env")
        result = env_copy(opts.env)
        result["marketplace"] = str(env_copy_dir(opts.env))
        result["version"] = plugin_version()
    elif opts.command == "prod-copy":
        built = build_prod_copy(opts.prod_dir)
        result = {"prod_copy": str(built), "version": plugin_version(),
                  "prod_installed_refreshed": refresh_installed_prod(built)}
    elif opts.command == "copies":
        result = copies(None if opts.no_prod_copy else opts.prod_dir)
    else:
        result = sync(None if opts.no_prod_copy else opts.prod_dir)
    print(json.dumps(result, indent=2))
    if opts.command != "status":
        print("Run /reload-plugins in Claude Code to load it.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
