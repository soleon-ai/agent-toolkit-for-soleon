#!/usr/bin/env python3
"""Keep a developer's LIVE toolkit checkout current, and build the prod copy from it.

    python3 harness/dev_live.py sync          # fast-forward to origin/main, rebuild the prod copy
    python3 harness/dev_live.py prod-copy     # rebuild the prod copy only
    python3 harness/dev_live.py env-copy --env pluto   # build soleon-pluto, pointed at mcp-pluto.soleon.ai
    python3 harness/dev_live.py status        # what is live, and how far behind origin/main

The live loop (CLAUDE.md, "Developing the toolkit"): the `agent-toolkit-for-soleon` marketplace is
added from a LOCAL checkout of this repo instead of GitHub. Its plugin entry is a
relative path (`./plugins/soleon`), and Claude Code loads such a plugin IN PLACE
(code.claude.com/docs/en/plugins/loading.md, "In-place and copied plugins"), so
an edit there takes effect on `/reload-plugins` with no version bump and no
publish. This script is run from inside that checkout (the repo it lives in).

The prod copy is the same plugin under the name `soleon-prod`, pointed at the
prod server, written as its own one-plugin marketplace (default
~/.claude/soleon-prod-marketplace). It is generated, never hand-edited: a hand
copy of 1.0.9 sat unchanged from 2026-11-02 while the plugin reached 1.0.30.
An env copy (`soleon-<env>`, ~/.claude/soleon-<env>-marketplace) is built the
same way for one env's toolkit server, and `sync` rebuilds every one it finds.

`sync` refuses to move a checkout that has local changes or is not on the
`live` branch; it never discards work. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "plugins" / "soleon"
LIVE_BRANCH = "live"
PROD_URL = "https://mcp.oppizi.com/mcp"
PROD_NAME = "soleon-prod"
DEFAULT_PROD_DIR = Path.home() / ".claude" / "soleon-prod-marketplace"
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
#: one person can work on dev (the main plugin) and their own env side by side
#: without re-pointing the main plugin for every session (Dan, 2026-12-11: a
#: copy for Pluto). `dev` is the main plugin itself and `prod` has its own copy.
_ENV_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,19}[a-z0-9]$")
_NOT_ENV_COPIES = ("dev", "prod")


def env_copy_name(env: str) -> str:
    if not _ENV_RE.match(env) or env in _NOT_ENV_COPIES:
        raise SystemExit("no env copy for {!r}: dev is the main plugin, prod is `prod-copy`, and an env "
                         "name is lowercase letters, digits and hyphens".format(env))
    return "soleon-" + env


def env_url(env: str) -> str:
    return "https://mcp-{}.soleon.ai/mcp".format(env)


def env_copy_dir(env: str) -> Path:
    return Path.home() / ".claude" / (env_copy_name(env) + "-marketplace")


def env_copies_on_this_machine(home: Optional[Path] = None) -> List[str]:
    """The envs whose copy was built here before: `sync` rebuilds each one."""
    root = (home or Path.home()) / ".claude"
    found = []
    for d in sorted(root.glob("soleon-*-marketplace")):
        env = d.name[len("soleon-"):-len("-marketplace")]
        if env not in _NOT_ENV_COPIES and _ENV_RE.match(env) and (d / ".claude-plugin" / "marketplace.json").is_file():
            found.append(env)
    return found


def build_prod_copy(dest: Path, plugin: Path = PLUGIN) -> Path:
    """Write `dest` as a one-plugin marketplace holding `soleon-prod`: the plugin
    files verbatim, with only its name, description and server pointed at prod."""
    return build_copy(dest, PROD_NAME, PROD_URL, "PROD copy (soleon.oppizi.com)", "PROD", plugin)


def build_env_copy(env: str, dest: Optional[Path] = None, plugin: Path = PLUGIN) -> Path:
    """Write the `soleon-{env}` copy: the prod copy's recipe, pointed at the env."""
    name = env_copy_name(env)
    return build_copy(dest or env_copy_dir(env), name, env_url(env),
                      "{} copy ({})".format(env, env_url(env)), env, plugin)


def build_copy(dest: Path, name: str, url: str, described: str, pointed_at: str,
               plugin: Path = PLUGIN) -> Path:
    """Write `dest` as a one-plugin marketplace holding `name`: the plugin files
    verbatim, with only its name, description and server pointed at `url`."""
    target = dest / "plugins" / name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(plugin, target, ignore=_IGNORE)
    # No hooks: they act on every agent pulled into a project, whichever
    # server it came from, so with both plugins installed every save under
    # .soleon/ was pushed twice and every pulled agent re-pointed at this
    # copy (2026-11-20). The main plugin's hooks serve them all.
    shutil.rmtree(target / "hooks", ignore_errors=True)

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


def refresh_installed(built: Path, name: str, installed: Path = INSTALLED_PLUGINS,
                      cache: Path = PLUGIN_CACHE) -> List[str]:
    """Copy the freshly built prod copy over the copy Claude Code actually runs.

    Claude Code runs a plugin from its install cache
    (`~/.claude/plugins/cache/soleon-prod/soleon-prod/<version>`), copied when
    the plugin was installed or its version changed. The prod copy keeps the
    main plugin's version, so a rebuild with the same version never reached
    the cache: the 1.0.31 copy installed on 2026-11-20 kept the hooks the
    generator had stopped writing, and every save under .soleon/ was pushed
    twice, the second push reporting a false conflict (2026-11-22). Returns
    the cache folders refreshed (only ones inside the plugin cache)."""
    try:
        data = json.loads(installed.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = (data.get("plugins") or {}).get("{0}@{0}".format(name))
    refreshed = []
    for entry in entries if isinstance(entries, list) else [entries]:
        path = Path(str((entry or {}).get("installPath") or ""))
        try:
            path.resolve().relative_to(cache.resolve())
        except (OSError, ValueError):
            continue  # never touch a folder outside Claude Code's plugin cache
        if not path.is_dir() or path.resolve() == built.resolve():
            continue
        shutil.rmtree(path)
        shutil.copytree(built, path, ignore=_IGNORE)
        refreshed.append(str(path))
    return refreshed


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


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("sync", "prod-copy", "env-copy", "status"))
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
    else:
        result = sync(None if opts.no_prod_copy else opts.prod_dir)
    print(json.dumps(result, indent=2))
    if opts.command != "status":
        print("Run /reload-plugins in Claude Code to load it.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
