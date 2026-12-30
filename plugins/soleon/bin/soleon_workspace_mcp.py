#!/usr/bin/env python3
"""`soleon-workspace` — a stdio MCP server serving the platform's filesystem
tools against a LOCAL copy of a Soleon agent workspace (spec D9).

    python3 soleon_workspace_mcp.py <workspace-root> [--config-dir <pulled agent dir>] [--readable <dir>]...

The four tools are the platform's filesystem tools (`containers/shared/tools/
filesystem.py`: `read_file`, `write_file`, `edit_file`, `list_dir`) under the
names, descriptions and input schemas the platform's model sees: the pull's
`tools.json` (`kind: workspace`) when it has them, reshaped as the loop
reshapes them (soleon_platform_offer.model_schema), else the copies below.
Answers are worded as the platform words them: numbered lines with
offset/limit pagination, create-only `write_file` unless `overwrite`,
whitespace-tolerant `edit_file` with a best-match diff on miss,
noise-directory filtering in `list_dir`.

Path policy (the platform's `resolve_target`): the model sees the
container's own paths, so they are served here. A relative path and a path
under `/mnt/workspace` (or `/app/workspace`) are in the workspace, the only
place a write may go; `/app/agent-config/skills/...` reads the pulled
agent's skills (`--config-dir`), read only; nothing else under
`/app/agent-config` is readable (the platform keeps config.json, which holds
the evals' answers, closed). `--readable <dir>` adds a READ-ONLY root for
what only this transport produces (Claude Code's own copies of tool results
too large for it). Every refusal is an `Error:` result, never an exception.

Transport: newline-delimited JSON-RPC 2.0 on stdin/stdout. Logs go to stderr
only — stdout is the wire.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import soleon_local_run  # noqa: E402
import soleon_parallel  # noqa: E402

PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "soleon-workspace", "version": "0.4.15"}

#: Container paths the platform prompt and memory files mention; they alias the root.
CONTAINER_WORKSPACE_ALIASES = ("/mnt/workspace", "/app/workspace")
#: The container's agent config dir: its `skills/` is the pulled agent's skills.
CONTAINER_CONFIG_DIR = "/app/agent-config"
#: soleon_agent_document.SKILL_META: the pull's record of a skill, next to its SKILL.md.
SKILL_META_NAME = "skill.json"

#: Per-call page size: the platform tool's own, 128k chars per read. Claude Code
#: spills a text result over 50,000 characters or MAX_MCP_OUTPUT_TOKENS (default
#: 25,000 tokens) to a file and hands the agent an error, which the Traces UI
#: then shows as a failed step; so this was 30k, and a local agent re-read a
#: 32,407-byte skill file in two parts that the platform agent reads in one
#: (flyer-builder, 2026-12-12). Every tool this server lists now raises Claude
#: Code's limit for its own text results to RESULT_META_CHARS
#: (`_meta["anthropic/maxResultSizeChars"]`, used whatever MAX_MCP_OUTPUT_TOKENS
#: is), so a 128k page and its "(Showing lines a-b of N. Use offset=… to
#: continue.)" tail — the platform's own paging mechanic — pass whole.
_READ_MAX_CHARS = 128_000
RESULT_SIZE_META_KEY = "anthropic/maxResultSizeChars"
RESULT_META_CHARS = 150_000


def with_result_size(tool: Dict[str, Any]) -> Dict[str, Any]:
    """A listed tool whose text results Claude Code keeps inline up to RESULT_META_CHARS."""
    meta = dict(tool.get("_meta") or {}) if isinstance(tool.get("_meta"), dict) else {}
    meta[RESULT_SIZE_META_KEY] = RESULT_META_CHARS
    return dict(tool, _meta=meta)
_READ_DEFAULT_LIMIT = 2000
_LIST_DEFAULT_MAX = 200
_IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "dist", "build", ".tox", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".coverage", "htmlcov", "._extracted", "._unpacked",
}

# --- tool surface: the platform's own definitions ------------------------------
# As `list_agent_tools` reports them (`kind: workspace`, the registered schema
# before the loop reshapes it). A pull's tools.json is preferred
# (`platform_tools`); these copies serve a pull without one.

TOOLS: List[Dict[str, Any]] = [
    {
        "name": 'read_file',
        "description": (
            'Read the contents of a file. Returns numbered lines. Use offset and limit to paginate '
            'through large files. Binary documents (PDF, Word, PowerPoint, Excel) ARE readable: their '
            'text is extracted automatically. PDF/Word/PowerPoint also yield embedded images, '
            'referenced by [image N: …] markers whose paths you can read directly; Excel is text/values '
            'only.'
        ),
        "inputSchema": {
            'properties': {
                'path': {
                    'title': 'Path',
                    'type': 'string',
                },
                'offset': {
                    'default': 1,
                    'title': 'Offset',
                    'type': 'integer',
                },
                'limit': {
                    'anyOf': [
                        {
                            'type': 'integer',
                        },
                        {
                            'type': 'null',
                        },
                    ],
                    'default': None,
                    'title': 'Limit',
                },
            },
            'required': ['path'],
            'title': 'read_fileArguments',
            'type': 'object',
        },
    },
    {
        "name": 'write_file',
        "description": (
            'Write text content to a file at the given path; creates parent directories if needed. '
            'Creates a new file: there is no need to check first whether the path exists. If a file is '
            'already there it is left unchanged and the result says so; pass overwrite=true only when '
            "you mean to replace that file's whole content. Text only, and nothing written here is "
            'executed: a script saved with this tool never runs. Binary formats (.xlsx, .pptx, .docx, '
            '.pdf) need their own tool. For generated user deliverables of any file type, choose a '
            'descriptive filename based on the actual subject and purpose, adding a relevant period or '
            'scope when known. Do not default to generic names such as output, result, report, or '
            'spreadsheet. Preserve a filename explicitly requested by the user and names required by an '
            'existing workflow or format. Do not rename input files or temporary working files just for '
            'presentation. '
        ),
        "inputSchema": {
            'properties': {
                'path': {
                    'title': 'Path',
                    'type': 'string',
                },
                'content': {
                    'title': 'Content',
                    'type': 'string',
                },
                'overwrite': {
                    'default': False,
                    'title': 'Overwrite',
                    'type': 'boolean',
                },
            },
            'required': ['path', 'content'],
            'title': 'write_fileArguments',
            'type': 'object',
        },
    },
    {
        "name": 'edit_file',
        "description": (
            'Edit a file by replacing old_text with new_text. Supports minor whitespace/line-ending '
            'differences. Set replace_all=true to replace every occurrence.'
        ),
        "inputSchema": {
            'properties': {
                'path': {
                    'title': 'Path',
                    'type': 'string',
                },
                'old_text': {
                    'title': 'Old Text',
                    'type': 'string',
                },
                'new_text': {
                    'title': 'New Text',
                    'type': 'string',
                },
                'replace_all': {
                    'default': False,
                    'title': 'Replace All',
                    'type': 'boolean',
                },
            },
            'required': ['path', 'old_text', 'new_text'],
            'title': 'edit_fileArguments',
            'type': 'object',
        },
    },
    {
        "name": 'list_dir',
        "description": (
            'List the contents of a directory. Set recursive=true to explore nested structure. Common '
            'noise directories (.git, node_modules, __pycache__, etc.) are auto-ignored.'
        ),
        "inputSchema": {
            'properties': {
                'path': {
                    'title': 'Path',
                    'type': 'string',
                },
                'recursive': {
                    'default': False,
                    'title': 'Recursive',
                    'type': 'boolean',
                },
                'max_entries': {
                    'anyOf': [
                        {
                            'type': 'integer',
                        },
                        {
                            'type': 'null',
                        },
                    ],
                    'default': None,
                    'title': 'Max Entries',
                },
            },
            'required': ['path'],
            'title': 'list_dirArguments',
            'type': 'object',
        },
    },
]


def platform_tools(tools_json: Optional[str]) -> List[Dict[str, Any]]:
    """The four tools as the platform's model sees them: the pulled
    definitions (`kind: workspace` in tools.json) where present, else the
    copies above, each schema reshaped as the platform loop reshapes it."""
    import soleon_platform_offer as offer
    pulled: Dict[str, Dict[str, Any]] = {}
    if tools_json:
        try:
            with open(tools_json, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("result"), dict):
            data = data["result"]
        for entry in (data.get("tools") if isinstance(data, dict) else None) or []:
            if isinstance(entry, dict) and entry.get("kind") == "workspace" and entry.get("name") in _IMPL_NAMES:
                pulled[entry["name"]] = entry
    out = []
    for fallback in TOOLS:
        chosen = pulled.get(fallback["name"]) or fallback
        out.append({"name": fallback["name"], "description": str(chosen.get("description") or ""),
                    "inputSchema": offer.model_schema(json.loads(json.dumps(chosen.get("inputSchema") or {})))})
    return out


_IMPL_NAMES = ("read_file", "write_file", "edit_file", "list_dir")


def _log(msg: str) -> None:
    sys.stderr.write("[soleon-workspace] {}\n".format(msg))
    sys.stderr.flush()


# --- path policy -------------------------------------------------------------

def _posix_absolute(text: str) -> bool:
    """An absolute path as the MODEL means it: the container's `/...` paths
    are absolute on every host, including Windows, where Path("/mnt/x") has no
    drive and would otherwise be joined onto the workspace."""
    return text.startswith("/") or text.startswith("\\") or Path(text).is_absolute()


def container_alias(raw: str, root: Path, config_dir: Optional[Path] = None) -> Optional[Path]:
    """The local path a container path names: `/mnt/workspace/...` and
    `/app/workspace/...` the workspace root, `/app/agent-config/...` the
    pulled agent's dir (when given). None for any other path."""
    text = str(raw).strip().replace("\\", "/") if str(raw).startswith(("/", "\\")) else str(raw).strip()
    for alias in CONTAINER_WORKSPACE_ALIASES:
        if text == alias or text.startswith(alias + "/"):
            return Path(str(root) + text[len(alias):])
    if config_dir is not None and (text == CONTAINER_CONFIG_DIR or text.startswith(CONTAINER_CONFIG_DIR + "/")):
        return Path(str(config_dir) + text[len(CONTAINER_CONFIG_DIR):])
    return None


#: The folder Claude Code keeps a tool answer in when it is too large to show
#: (`<project data dir>/<session>/tool-results/<file>.txt`).
TOOL_RESULTS_DIR = "tool-results"


class Workspace:
    def __init__(self, root: str, readable: Optional[List[str]] = None, config_dir: Optional[str] = None,
                 tool_results: Optional[List[str]] = None):
        self.root = Path(root).expanduser().resolve()
        self.readable = [Path(p).expanduser().resolve() for p in (readable or [])]
        #: Claude Code's project data folders: only their tool-results files are readable (the
        #: same folders hold every session's transcript, which the agent must never read).
        self.tool_results = [Path(p).expanduser().resolve() for p in (tool_results or [])]
        #: The pulled agent's dir, standing in for the container's /app/agent-config.
        self.config_dir = Path(config_dir).expanduser().resolve() if config_dir else None

    @staticmethod
    def _is_under(path: Path, directory: Path) -> bool:
        try:
            path.relative_to(directory)
            return True
        except ValueError:
            return False

    def _config_readable(self, resolved: Path) -> bool:
        """The platform reads only `skills/` of the agent's config, and each
        subagent's `subagents/<id>/skills/`."""
        if self.config_dir is None:
            return False
        if self._is_under(resolved, self.config_dir / "skills"):
            return True
        subagents = self.config_dir / "subagents"
        if self._is_under(resolved, subagents):
            parts = resolved.relative_to(subagents).parts
            return len(parts) >= 2 and parts[1] == "skills"
        return False

    def resolve(self, raw: str, *, write: bool) -> Path:
        """Resolve `raw` as the platform resolves a model's path; raise
        PermissionError with the platform's words when it may not be used."""
        text = str(raw).strip()
        mapped = container_alias(text, self.root, self.config_dir)
        # `~` is never the workspace (relative_to_workspace refuses it); it expands like an absolute path.
        absolute = _posix_absolute(text) or text.startswith("~")
        if mapped is not None:
            p = mapped
        elif absolute:
            p = Path(text).expanduser()
        else:
            p = self.root / text
        resolved = p.resolve()
        if self._is_under(resolved, self.root) and not text.startswith("~"):
            return resolved
        if write:
            raise PermissionError("Path {} is outside writable directory".format(raw))
        if absolute and (self._config_readable(resolved)
                         or any(self._is_under(resolved, d) for d in self.readable)
                         or any(self._is_under(resolved, d) and TOOL_RESULTS_DIR in resolved.relative_to(d).parts
                                for d in self.tool_results)):
            return resolved
        raise PermissionError("Path {} is outside allowed directory".format(raw))

    def hidden(self, resolved: Path) -> bool:
        """A file only the local copy has: each pulled skill's `skill.json`
        (the pull's own record of the skill; the container's skills hold no
        such file)."""
        if self.config_dir is None or resolved.name != SKILL_META_NAME:
            return False
        try:
            parts = resolved.relative_to(self.config_dir / "skills").parts
        except ValueError:
            return False
        return len(parts) == 2

    def rel(self, resolved: Path) -> Optional[str]:
        """The workspace-relative path the platform names a workspace file by."""
        if not self._is_under(resolved, self.root):
            return None
        return resolved.relative_to(self.root).as_posix()


# --- tool implementations (platform behaviour) ---------------------------------

def _read_file(ws: Workspace, path: Optional[str] = None, offset: int = 1,
               limit: Optional[int] = None, **_: Any) -> str:
    try:
        if not path:
            return "Error reading file: Unknown path"
        fp = ws.resolve(path, write=False)
        if not fp.exists() or ws.hidden(fp):
            return "Error: File not found: {}".format(path)
        if not fp.is_file():
            return "Error: Not a file: {}".format(path)
        raw = fp.read_bytes()
        if not raw:
            return "(Empty file: {})".format(path)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return (
                "Error: Cannot read binary file {} locally. The platform extracts PDF/Office "
                "text in the container; this local snapshot serves UTF-8 text only.".format(path)
            )
        all_lines = text.splitlines()
        total = len(all_lines)
        try:
            offset = int(offset or 1)
        except (TypeError, ValueError):
            offset = 1
        if offset < 1:
            offset = 1
        if offset > total:
            return "Error: offset {} is beyond end of file ({} lines)".format(offset, total)
        start = offset - 1
        end = min(start + int(limit or _READ_DEFAULT_LIMIT), total)
        numbered = ["{}| {}".format(start + i + 1, line) for i, line in enumerate(all_lines[start:end])]
        result = "\n".join(numbered)
        if len(result) > _READ_MAX_CHARS:
            trimmed, chars = [], 0
            for line in numbered:
                chars += len(line) + 1
                if chars > _READ_MAX_CHARS:
                    break
                trimmed.append(line)
            end = start + len(trimmed)
            result = "\n".join(trimmed)
        if end < total:
            result += "\n\n(Showing lines {}-{} of {}. Use offset={} to continue.)".format(offset, end, total, end + 1)
        else:
            result += "\n\n(End of file — {} lines total)".format(total)
        return result
    except PermissionError as e:
        return "Error: {}".format(e)
    except Exception as e:  # noqa: BLE001 — surfaced to the model as text, like the platform
        return "Error reading file: {}".format(e)


def _explicit_yes(value: Any) -> bool:
    """filesystem._explicit_yes: only True or the strings true/yes/1 replace a file."""
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().lower() in ("true", "yes", "1")


def _already_exists(rel: str) -> str:
    """filesystem._already_exists: a refused write, deliberately not Error-shaped."""
    return ("Not written: {} already exists, and nothing was changed. To change "
            "part of it, read it and use edit_file; to replace all of it, call "
            "write_file again with overwrite=true.".format(rel))


def _write_file(ws: Workspace, path: Optional[str] = None, content: Optional[str] = None,
                overwrite: Any = False, **_: Any) -> str:
    try:
        if not path:
            raise ValueError("Unknown path")
        if content is None:
            raise ValueError("Unknown content")
        fp = ws.resolve(path, write=True)
        rel = ws.rel(fp)
        if not rel:
            raise ValueError("{} is a folder".format(path))
        if fp.is_dir():
            raise ValueError("{} is a folder".format(path))
        existed = fp.exists()
        if existed and not _explicit_yes(overwrite):
            return _already_exists(rel)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(str(content).encode("utf-8"))  # exactly the content passed, on Windows too
        return ("{} {} with {} characters. The file holds exactly the content you passed, so there is no need "
                "to read it back.".format("Replaced" if existed else "Created", rel, len(str(content))))
    except PermissionError as e:
        return "Error: {}".format(e)
    except Exception as e:  # noqa: BLE001
        return "Error writing file: {}".format(e)


def _find_match(content: str, old_text: str) -> Tuple[Optional[str], int]:
    if old_text in content:
        return old_text, content.count(old_text)
    old_lines = old_text.splitlines()
    if not old_lines:
        return None, 0
    stripped_old = [l.strip() for l in old_lines]
    content_lines = content.splitlines()
    candidates = []
    for i in range(len(content_lines) - len(stripped_old) + 1):
        window = content_lines[i:i + len(stripped_old)]
        if [l.strip() for l in window] == stripped_old:
            candidates.append("\n".join(window))
    if candidates:
        return candidates[0], len(candidates)
    return None, 0


def _not_found_msg(old_text: str, content: str, path: str) -> str:
    lines = content.splitlines(keepends=True)
    old_lines = old_text.splitlines(keepends=True)
    window = len(old_lines)
    best_ratio, best_start = 0.0, 0
    for i in range(max(1, len(lines) - window + 1)):
        ratio = difflib.SequenceMatcher(None, old_lines, lines[i:i + window]).ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, i
    if best_ratio > 0.5:
        diff = "\n".join(difflib.unified_diff(
            old_lines, lines[best_start:best_start + window],
            fromfile="old_text (provided)",
            tofile="{} (actual, line {})".format(path, best_start + 1),
            lineterm="",
        ))
        return "Error: old_text not found in {}.\nBest match ({:.0%} similar) at line {}:\n{}".format(
            path, best_ratio, best_start + 1, diff)
    return "Error: old_text not found in {}. No similar text found. Verify the file content.".format(path)


def _edit_file(ws: Workspace, path: Optional[str] = None, old_text: Optional[str] = None,
               new_text: Optional[str] = None, replace_all: bool = False, **_: Any) -> str:
    try:
        if not path:
            raise ValueError("Unknown path")
        if old_text is None:
            raise ValueError("Unknown old_text")
        if new_text is None:
            raise ValueError("Unknown new_text")
        fp = ws.resolve(path, write=True)
        if not fp.exists():
            return "Error: File not found: {}".format(path)
        raw = fp.read_bytes()
        uses_crlf = b"\r\n" in raw
        content = raw.decode("utf-8").replace("\r\n", "\n")
        match, count = _find_match(content, str(old_text).replace("\r\n", "\n"))
        if match is None:
            return _not_found_msg(str(old_text), content, path)
        if count > 1 and not replace_all:
            return (
                "Warning: old_text appears {} times. "
                "Provide more context to make it unique, or set replace_all=true.".format(count)
            )
        norm_new = str(new_text).replace("\r\n", "\n")
        new_content = content.replace(match, norm_new) if replace_all else content.replace(match, norm_new, 1)
        if uses_crlf:
            new_content = new_content.replace("\n", "\r\n")
        fp.write_bytes(new_content.encode("utf-8"))
        return "Successfully edited {}".format(ws.rel(fp))
    except PermissionError as e:
        return "Error: {}".format(e)
    except Exception as e:  # noqa: BLE001
        return "Error editing file: {}".format(e)


def _list_dir(ws: Workspace, path: Optional[str] = None, recursive: bool = False,
              max_entries: Optional[int] = None, **_: Any) -> str:
    try:
        if path is None:
            raise ValueError("Unknown path")
        dp = ws.resolve(path or ".", write=False)
        if not dp.exists():
            return "Error: Directory not found: {}".format(path)
        if not dp.is_dir():
            return "Error: Not a directory: {}".format(path)
        cap = int(max_entries or _LIST_DEFAULT_MAX)
        items: List[str] = []
        total = 0
        if recursive:
            # By name, case-sensitively, as the platform sorts (a Windows Path sorts case-blind).
            for item in sorted(dp.rglob("*"), key=lambda q: q.relative_to(dp).as_posix()):
                if any(p in _IGNORE_DIRS for p in item.relative_to(dp).parts) or ws.hidden(item):
                    continue
                total += 1
                if len(items) < cap:
                    rel = item.relative_to(dp).as_posix()
                    items.append("{}/".format(rel) if item.is_dir() else rel)
        else:
            for item in sorted(dp.iterdir(), key=lambda q: q.name):
                if item.name in _IGNORE_DIRS or ws.hidden(item):
                    continue
                total += 1
                if len(items) < cap:
                    pfx = "📁 " if item.is_dir() else "📄 "
                    items.append(pfx + item.name)
        if not items and total == 0:
            return "Directory {} is empty".format(path)
        result = "\n".join(items)
        if total > cap:
            result += "\n\n(truncated, showing first {} of {} entries)".format(cap, total)
        return result
    except PermissionError as e:
        return "Error: {}".format(e)
    except Exception as e:  # noqa: BLE001
        return "Error listing directory: {}".format(e)


_IMPL = {
    "read_file": _read_file,
    "write_file": _write_file,
    "edit_file": _edit_file,
    "list_dir": _list_dir,
}

#: The tools a READ-ONLY server (a `spawn_worker` worker's) publishes.
READ_ONLY_TOOLS = ("read_file", "list_dir")


def _local_result(ws: Workspace, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    text = _IMPL[name](ws, **(arguments or {}))
    out: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if text.startswith("Error"):
        out["isError"] = True
    return out


def _result_text(out: Dict[str, Any]) -> str:
    return " ".join(str(p.get("text") or "") for p in out.get("content") or [] if p.get("type") == "text")


class PlatformWorkspace:
    """The agent's workspace ON SOLEON — the one its code execution reads and
    writes. On the platform the file tools and `run_code_file` /
    `write_and_run_code` share one workspace; locally the file tools used to
    serve only the pulled snapshot, so the agent could not open a preview the
    sandbox had just rendered, and the sandbox never saw a file the agent wrote.

    With a platform attached, Soleon's copy is the truth: reads and listings go
    there first and fall back to the snapshot (memory, files from the person's
    own conversations) only when Soleon has no such file; writes and edits land
    on Soleon first, then are mirrored into the snapshot. Paths under a
    read-only root (the pulled skills) never leave this machine.

    `own_folder`: the run serves one of an app's end users (SOLEON_USER), who
    has a folder of its own on Soleon. The snapshot is the person's own draft
    folder, so nothing is read from it or written to it: a file that is not in
    the end user's folder is not there, as on the platform."""

    def __init__(self, ws: Workspace, server, own_folder: bool = False):
        self.ws = ws
        self.server = server  # an AgentToolsServer publishing the four platform file tools
        self.own_folder = own_folder

    def _platform_path(self, raw: Any) -> Optional[str]:
        """The workspace-relative path Soleon resolves, or None when `raw` is
        not in the workspace (a skills path, or outside every root)."""
        try:
            resolved = self.ws.resolve(str(raw or ""), write=False)
        except PermissionError:
            return None
        if not Workspace._is_under(resolved, self.ws.root):
            return None
        rel = resolved.relative_to(self.ws.root).as_posix()
        return rel or "."

    def _platform(self, name: str, arguments: Dict[str, Any], rel: str) -> Dict[str, Any]:
        out = self.server.call(name, dict(arguments, path=rel))
        raw = str(arguments.get("path") or "")
        text = _result_text(out)
        if raw != rel and text.startswith("Error") and text.endswith(" " + rel) and len(out.get("content") or []) == 1:
            # Soleon was sent the workspace-relative path; its refusal names the path the model wrote.
            out = dict(out, content=[{"type": "text", "text": text[:len(text) - len(rel)] + raw}])
        if name == "read_file" and not out.get("isError"):
            out = _fit_read(out, arguments.get("offset"))
        return out

    def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        rel = self._platform_path(arguments.get("path"))
        if rel is None:
            return _local_result(self.ws, name, arguments)
        out = self._platform(name, arguments, rel)
        if self.own_folder:
            return out
        failed = bool(out.get("isError")) or _result_text(out).startswith("Error")
        if name in ("read_file", "list_dir"):
            if not failed:
                return out
            local = _local_result(self.ws, name, arguments)
            return out if local.get("isError") else local
        if failed or _result_text(out).startswith("Not written"):
            return out  # nothing changed on Soleon, so nothing changes here
        # The write landed on Soleon: mirror it into the snapshot (best effort —
        # Soleon's copy is the one that counts, and an edit whose text is only
        # there must not fail here). Soleon already decided whether the file
        # could be replaced, so the copy here follows it.
        local_args = dict(arguments, overwrite=True) if name == "write_file" else arguments
        mirrored = _local_result(self.ws, name, local_args)
        if mirrored.get("isError"):
            _log("{} {}: saved on Soleon, not mirrored locally ({})".format(name, rel, _result_text(mirrored)[:200]))
        return out


_TAIL_RE = None


def _fit_read(out: Dict[str, Any], offset: Any) -> Dict[str, Any]:
    """A platform read_file answer longer than Claude Code passes whole (the platform serves up to
    128k characters a read) is cut at a line, with the platform's own continuation tail, exactly as
    a local read is cut (_READ_MAX_CHARS): the agent pages on with offset, as it would there."""
    import re
    global _TAIL_RE
    parts = out.get("content") or []
    if len(parts) != 1 or parts[0].get("type") != "text" or len(parts[0]["text"]) <= _READ_MAX_CHARS:
        return out
    text = parts[0]["text"]
    if _TAIL_RE is None:
        _TAIL_RE = re.compile(r"\n\n\((?:Showing lines \d+-\d+ of (\d+)\. Use offset=\d+ to continue\.|"
                              r"End of file — (\d+) lines total)\)$")
    m = _TAIL_RE.search(text)
    if not m:
        return out
    total = int(m.group(1) or m.group(2))
    lines = text[:m.start()].split("\n")
    first = re.match(r"^(\d+)\| ", lines[0]) if lines else None
    if not first:
        return out
    start_line = int(first.group(1))
    kept, chars = [], 0
    for line in lines:
        chars += len(line) + 1
        if chars > _READ_MAX_CHARS:
            break
        kept.append(line)
    if not kept:
        return out
    end = start_line + len(kept) - 1
    shown = int(offset) if isinstance(offset, int) and offset >= 1 else start_line
    tail = ("\n\n(Showing lines {}-{} of {}. Use offset={} to continue.)".format(shown, end, total, end + 1)
            if end < total else "\n\n(End of file — {} lines total)".format(total))
    return dict(out, content=[{"type": "text", "text": "\n".join(kept) + tail}])


def call_tool(ws: Workspace, name: str, arguments: Dict[str, Any],
              platform: Optional[PlatformWorkspace] = None,
              tools: Optional[List[str]] = None) -> Dict[str, Any]:
    """MCP `tools/call` result. Platform tools report failures as text that
    starts with `Error:`/`Warning:`; we mirror that AND flag `isError` so an
    MCP client can tell."""
    if name not in _IMPL or (tools is not None and name not in tools):
        return {"content": [{"type": "text", "text": "Unknown tool: {}".format(name)}], "isError": True}
    if platform is not None:
        return platform.call(name, arguments or {})
    return _local_result(ws, name, arguments)


# --- JSON-RPC loop ---------------------------------------------------------------

def handle_message(ws: Workspace, msg: Dict[str, Any], platform: Optional[PlatformWorkspace] = None,
                   tools: Optional[List[str]] = None,
                   listed: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """One request → one response dict (None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        version = params.get("protocolVersion") or PROTOCOL_VERSION
        return {"jsonrpc": "2.0", "id": msg_id, "result": {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        }}
    if method in ("notifications/initialized", "notifications/cancelled", "notifications/roots/list_changed"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        # Marked to run alongside the step's other calls, as on Soleon (soleon_parallel.py);
        # a write and a later read of the same path still run in order.
        surface = listed if listed is not None else platform_tools(None)
        return {"jsonrpc": "2.0", "id": msg_id, "result": {
            "tools": [with_result_size(soleon_parallel.mark_concurrent(t)) for t in surface
                      if tools is None or t["name"] in tools]}}
    if method == "tools/call":
        name = params.get("name") or ""
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": "arguments must be an object"}}
        return {"jsonrpc": "2.0", "id": msg_id, "result": call_tool(ws, name, arguments, platform, tools)}
    if msg_id is None:
        return None  # unknown notification — ignore
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": "Method not found: {}".format(method)}}


def serve(ws: Workspace, stdin=None, stdout=None, platform: Optional[PlatformWorkspace] = None,
          tools: Optional[List[str]] = None, listed: Optional[List[Dict[str, Any]]] = None) -> None:
    """Every `tools/call` on its own thread, as the platform runs a step's
    calls (soleon_parallel.py), a read waiting for an earlier write of its
    path; everything else answered in turn."""
    inp = stdin or sys.stdin.buffer
    write = soleon_parallel.line_writer(stdout or sys.stdout.buffer)
    calls = soleon_parallel.ParallelCalls(write, soleon_parallel.fanout_of(str(ws.root.parent)), log=_log)

    def answer(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            return handle_message(ws, msg, platform, tools, listed)
        except Exception as exc:  # noqa: BLE001 — the loop must survive any single call
            _log("internal error on {}: {}".format(msg.get("method"), exc))
            return {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": str(exc)}}

    for raw in inp:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            _log("dropped a non-JSON line")
            continue
        if not isinstance(msg, dict):
            continue
        if msg.get("method") == "tools/call" and msg.get("id") is not None:
            calls.submit(msg, answer)
            continue
        resp = answer(msg)
        if resp is not None:
            write(resp)
    calls.join()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the local workspace copy (.soleon/agents/<slug>/workspace)")
    ap.add_argument("--readable", action="append", default=[],
                    help="extra READ-ONLY root (repeatable): Claude Code's folder of tool results too large for it")
    ap.add_argument("--tool-results", action="append", default=[],
                    help="Claude Code's project data folder (repeatable): only files in its tool-results/ "
                         "folders are readable")
    ap.add_argument("--config-dir", default=None,
                    help="the pulled agent's dir: what /app/agent-config names (only its skills/ is readable)")
    ap.add_argument("--slug", default=None,
                    help="the pulled agent: with --server-url, file tools work on its workspace ON SOLEON "
                         "(the one code execution uses), falling back to this local snapshot")
    ap.add_argument("--server-url", default=None, help="the Soleon MCP URL the agent was pulled from")
    ap.add_argument("--app-env", default="dev")
    ap.add_argument("--credentials", default=None)
    ap.add_argument("--turn", default=None, help="a local worker's server: the agent turn its calls belong to")
    ap.add_argument("--read-only", action="store_true",
                    help="publish read_file and list_dir only (a spawn_worker worker's server)")
    args = ap.parse_args(argv)
    ws = Workspace(args.root, args.readable, args.config_dir, args.tool_results)
    ws.root.mkdir(parents=True, exist_ok=True)
    tools = list(READ_ONLY_TOOLS) if args.read_only else None
    platform = None
    if args.slug and args.server_url:
        platform = PlatformWorkspace(ws, _platform_file_tools(args),
                                     own_folder=soleon_local_run.user_from_env() is not None)
    _log("serving {} (config: {}; readable: {}; {})".format(
        ws.root, ws.config_dir or "-", ", ".join(str(d) for d in ws.readable) or "-",
        "Soleon's workspace first via " + args.server_url if platform else "local snapshot only"))
    tools_json = os.path.join(str(ws.config_dir or ws.root.parent), "tools.json")
    serve(ws, platform=platform, tools=tools, listed=platform_tools(tools_json))
    return 0


def _platform_file_tools(args: Any):
    """An `AgentToolsServer` publishing exactly the platform's four file tools,
    in the same platform session (conversation + turn) as the agent's other
    tools, so a file the sandbox writes is the file `read_file` opens."""
    import soleon_agent_tools_mcp as tools_mcp
    from soleon_mcp_client import SoleonMcpClient
    agent_dir = os.path.dirname(os.path.abspath(args.root))
    entries = [{"name": n, "kind": "external", "description": "", "inputSchema": t["inputSchema"]}
               for t in TOOLS for n in [t["name"]]]
    turn_file = os.path.join(agent_dir, tools_mcp.TURN_FILE_NAME)
    turn = (tools_mcp.TurnTracker(None, fixed=args.turn, request_path=turn_file) if args.turn
            else tools_mcp.TurnTracker(turn_file))
    client = SoleonMcpClient(args.server_url, credentials_path=args.credentials)
    server = tools_mcp.AgentToolsServer(
        args.slug, entries, client,
        app_env=args.app_env, page_results=False,
        conversation=tools_mcp.ConversationTracker(os.path.join(agent_dir, ".local-conversation.json")),
        turn=turn)
    # The person's request goes with this server's calls too (write_file, edit_file …), where Soleon takes it:
    # without the agent's folder this server never knew that Soleon takes it, and every write of a local
    # run was flagged "Unrequested changes" (2026-12-12, flyer-builder: 35 of 35 writes). Its writes go
    # by themselves whenever the agent-tools server's broker cannot be reached.
    server.call_support = tools_mcp.CallSupport(agent_dir, client)
    if not args.turn:
        # The agent's own file server: its platform calls join the agent-tools server's batch through the
        # session's broker, so a step that writes a note and fetches a page is one request (soleon_parallel.py).
        import soleon_parallel
        server._batcher = soleon_parallel.RemoteBatcher(agent_dir, server._batcher, log=_log)
    return server


if __name__ == "__main__":
    sys.exit(main())
