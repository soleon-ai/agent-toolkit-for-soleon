"""Which enabled copy of this plugin acts on a pulled agent.

One machine can have several copies of this plugin enabled at once: the main
`soleon`, and copies built from it for one env each (`soleon-dev`,
`soleon-pluto`, `soleon-prod`; the repo's dev_live.py). Every copy ships the same
hooks, so every hook fires once per enabled copy. Without a rule, each copy
acted on every pulled agent: a save was pushed once per copy, and the
Agent-tool hook of one copy re-materialized an agent pulled with another onto
itself (2026-12-12: flyer-builder, pulled with soleon-pluto, was rewritten twice
to run on soleon-dev, whose server is another env).

The rule: a pulled agent belongs to the copy it was pulled with, named by
`pull.json`'s `pluginRoot` (the folder its tool servers start from). Only that
copy's hooks act on it, so each hook runs once whatever else is enabled, and
the agent never moves to another copy. Two cases have no owner to ask:

* `pluginRoot` is missing (a pull from before it was recorded): every copy
  acts, as every copy did before this rule.
* The owner is not enabled in the user's settings (the main plugin, switched
  off once the env copies were installed): the copy that talks to the agent's
  server adopts it, so its saves, budget and turn records keep working. It is
  NOT moved: its tool servers still start from the folder it was pulled with.

Stdlib only and cheap: every hook asks it before anything else.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Set

_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*$")
_MANIFEST = Path(".claude-plugin") / "plugin.json"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def plugin_name_at(root: Any) -> str:
    """The plugin name of an installed folder: its manifest's `name`, else the
    folder layout (`<cache>/<market>/<name>/<version>`, or `.../plugins/<name>`
    for a marketplace's own copy) when the folder is gone."""
    if not root:
        return ""
    path = Path(str(root))
    manifest = _read_json(path / _MANIFEST)
    if isinstance(manifest, dict) and isinstance(manifest.get("name"), str) and manifest["name"]:
        return manifest["name"]
    return path.parent.name if _VERSION_RE.match(path.name) else path.name


def running_root() -> Path:
    """The plugin folder running this process."""
    return Path(os.environ.get("CLAUDE_PLUGIN_ROOT") or Path(__file__).resolve().parents[1])


def running_name() -> str:
    return plugin_name_at(running_root())


def server_of_root(root: Path) -> str:
    """The Soleon server a plugin folder talks to: the person's option for it
    when this process runs under it, else its `.mcp.json` url, else its
    manifest's default."""
    mcp = _read_json(root / ".mcp.json")
    url = ""
    if isinstance(mcp, dict):
        entry = next(iter((mcp.get("mcpServers") or {}).values()), {})
        url = str((entry or {}).get("url") or "") if isinstance(entry, dict) else ""
    if not url or "${" in url:
        option = os.environ.get("CLAUDE_PLUGIN_OPTION_SERVER_URL", "")
        if option and root == running_root():
            return option
        manifest = _read_json(root / _MANIFEST)
        config = (manifest or {}).get("userConfig") if isinstance(manifest, dict) else None
        url = str((((config or {}).get("server_url") or {}).get("default")) or "")
    return url


def _same_server(a: Any, b: Any) -> bool:
    return bool(a) and bool(b) and str(a).rstrip("/").lower() == str(b).rstrip("/").lower()


def _settings_path() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR") or str(Path.home() / ".claude")
    return Path(base) / "settings.json"


def enabled_plugins(settings: Optional[Path] = None) -> Optional[Set[str]]:
    """Plugin names the user's settings enable (`enabledPlugins`, keyed
    `<name>@<marketplace>`), or None when they cannot be read."""
    data = _read_json(settings or _settings_path())
    if not isinstance(data, dict) or not isinstance(data.get("enabledPlugins"), dict):
        return None
    return {str(k).split("@", 1)[0] for k, v in data["enabledPlugins"].items() if v is True}


def owner_of(pull: Dict[str, Any]) -> str:
    """The name of the copy a pulled agent was pulled with ("" when unrecorded)."""
    return plugin_name_at(pull.get("pluginRoot")) if pull.get("pluginRoot") else ""


def acts_on(agent_dir: Path, pull: Optional[Dict[str, Any]] = None, *, mine: Optional[str] = None,
            server: Optional[str] = None, enabled: Optional[Set[str]] = None,
            settings: Optional[Path] = None) -> bool:
    """True when THIS copy's hooks act on the agent in `agent_dir`."""
    if pull is None:
        pull = _read_json(Path(agent_dir) / "pull.json")
    if not isinstance(pull, dict):
        return True  # unreadable: the hook itself reports it
    owner = owner_of(pull)
    if not owner:
        return True  # a pull that never recorded its copy: every copy acts, as before
    mine = running_name() if mine is None else mine
    if owner == mine:
        return True
    enabled = enabled_plugins(settings) if enabled is None else enabled
    if enabled is None or owner in enabled:
        return False  # its own copy is (or may be) enabled: that copy acts
    server = server_of_root(running_root()) if server is None else server
    return _same_server(pull.get("serverUrl"), server)
