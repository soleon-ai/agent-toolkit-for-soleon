"""Stdlib-only HTTP client for the Soleon MCP server (`tools/call` over JSON-RPC).

Shared by the two local processes that talk to Soleon OUTSIDE the Claude Code
MCP connection: the `soleon-agent-tools` stdio shim (`soleon_agent_tools_mcp.py`)
and the draft save hook (`soleon_draft_sync.py`). Both need the same three
things and must agree on all of them:

1. **The bearer token Claude Code already holds.** Claude Code stores MCP OAuth
   tokens as one JSON document with an `mcpOAuth` map, keyed
   `"<serverName>|<hash>"`; each entry carries `serverUrl`, `accessToken`, and
   may carry `refreshToken`, `expiresAt` (ms), `clientId`, `clientSecret`.
   On Linux the document is `~/.claude/.credentials.json` (mode 0600). On
   macOS it is the login-Keychain generic password with service
   `Claude Code-credentials` and the login user as account, read with
   `/usr/bin/security find-generic-password -w`; the file is the fallback.
   We pick the entry whose `serverUrl` equals the configured Soleon URL
   (fallback: same host); when several match — a sign-in left behind by an
   older plugin name — the one that expires last wins. `SOLEON_MCP_TOKEN`
   overrides both (tests, CI), and an explicit credentials path means that
   file only.
2. **The wire.** The Soleon MCP is a STATELESS streamable-HTTP server: one
   `POST <server-url>` per call, no `initialize`, no session id. The tool's JSON
   envelope rides `result.content[0].text` (a JSON string); `result.isError`
   marks a failed call. Responses may arrive as `application/json` or as a
   single-event `text/event-stream` — both are handled.
3. **Failure handling.** 429 → exponential backoff (6 attempts). 401 → ONE
   refresh through the AS's `token_endpoint` (discovered from
   `<origin>/.well-known/oauth-authorization-server`) when the entry carries a
   `refreshToken` + `clientId`, the new access token written back into the
   credentials file (mode kept at 0600, every other key preserved), then ONE
   retry; anything else surfaces as `AuthError` with the reconnect instruction.
   A token read from the Keychain is refreshed in memory only: the Keychain
   item is Claude Code's, and Soleon's Cognito-backed refresh grant does not
   rotate the refresh token, so Claude Code's copy stays valid untouched.

Tokens are never logged, never printed, never included in exception text.
"""
from __future__ import annotations

import getpass
import json
import os
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_SERVER_URL = "https://mcp-dev.soleon.ai/mcp"
DEFAULT_CREDENTIALS_PATH = os.path.join("~", ".claude", ".credentials.json")
#: Claude Code's macOS Keychain item (generic password; account = login user).
KEYCHAIN_SERVICE = "Claude Code-credentials"
SECURITY_BIN = "/usr/bin/security"
PROTOCOL_VERSION = "2025-03-26"
TOKEN_ENV_VAR = "SOLEON_MCP_TOKEN"

RECONNECT_INSTRUCTION = (
    "No usable Soleon token. In Claude Code run /mcp, connect (or reconnect) the "
    "soleon server, then retry."
)

_RETRY_429_ATTEMPTS = 6
_TIMEOUT_S = 120


class SoleonClientError(Exception):
    """Base class — every failure this module raises is one of these."""


class MissingTokenError(SoleonClientError):
    """No token in the Keychain, the credentials file or the env for the configured server."""


class AuthError(SoleonClientError):
    """The server rejected the token and it could not be refreshed."""


class ToolError(SoleonClientError):
    """`tools/call` answered `isError: true` (or a JSON-RPC error). `.payload`
    carries the parsed envelope when the text was JSON, else `{"text": ...}`."""

    def __init__(self, message: str, payload: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.payload = payload or {}


class TransportError(SoleonClientError):
    """HTTP-level failure other than 401/429 (5xx, connection refused, ...)."""


# ---------------------------------------------------------------------------
# Credentials (macOS Keychain, else the credentials file)
# ---------------------------------------------------------------------------

def _host(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or "").lower()


def _origin(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return "{}://{}".format(parts.scheme, parts.netloc)


def _parse_secret(text: str) -> Dict[str, Any]:
    """The Keychain secret as a dict. `security -w` prints the password as
    text, or as hex when it holds bytes it cannot print — accept both."""
    text = (text or "").strip()
    try:
        data = json.loads(text)
    except ValueError:
        try:
            data = json.loads(bytes.fromhex(text).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}
    return data if isinstance(data, dict) else {}


def read_keychain(service: str = KEYCHAIN_SERVICE, account: Optional[str] = None,
                  run: Callable[..., Any] = subprocess.run) -> Dict[str, Any]:
    """Claude Code's credentials document from the macOS login Keychain, or {}.

    Tries the login user's account first, then the service alone. The secret
    travels only through the child's stdout pipe — never argv, logs or
    exception text.
    """
    if account is None:
        try:
            account = getpass.getuser()
        except Exception:  # noqa: BLE001 — no user name is just "try the service alone"
            account = ""
    attempts = [["-s", service, "-a", account]] if account else []
    attempts.append(["-s", service])
    for args in attempts:
        try:
            proc = run([SECURITY_BIN, "find-generic-password", *args, "-w"],
                       capture_output=True, text=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError):
            return {}
        if proc.returncode == 0:
            return _parse_secret(proc.stdout)
    return {}


def _expiry_rank(entry: Dict[str, Any], now_ms: float) -> tuple:
    """Sort key among same-server entries: unexpired (latest first), then no
    expiry recorded, then expired (latest first)."""
    expires = entry.get("expiresAt")
    if isinstance(expires, (int, float)) and expires:
        return (2, expires) if expires > now_ms else (0, expires)
    return (1, 0)


class CredentialStore:
    """Read access to Claude Code's credentials — the macOS Keychain item, else
    `~/.claude/.credentials.json` — and write-back to the FILE only.

    Only the `mcpOAuth` entry for ONE server is ever touched, and the whole
    file is rewritten byte-for-byte otherwise (same keys, same order). The
    Keychain item belongs to Claude Code and is never written.

    `keychain`: a zero-argument callable returning the Keychain document; the
    default reads the real Keychain on macOS when no explicit `path` was given
    (an explicit path means that file only — what tests and `--credentials`
    ask for). `use_keychain=False` turns the Keychain off.
    """

    def __init__(self, path: Optional[str] = None,
                 keychain: Optional[Callable[[], Dict[str, Any]]] = None,
                 use_keychain: Optional[bool] = None):
        self.path = os.path.expanduser(path or DEFAULT_CREDENTIALS_PATH)
        if use_keychain is None:
            use_keychain = keychain is not None or (path is None and sys.platform == "darwin")
        self._keychain = (keychain or read_keychain) if use_keychain else None

    def _load(self) -> Dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def find_entry(self, server_url: str) -> Optional[Dict[str, Any]]:
        """The `mcpOAuth` entry for `server_url`, from the Keychain first (macOS)
        and then the file. Returns a dict with the entry's key under `_key` and
        where it came from under `_source` ("keychain" | "file")."""
        sources = []
        if self._keychain is not None:
            sources.append(("keychain", self._keychain))
        sources.append(("file", self._load))
        for source, load in sources:
            hit = self._pick(load().get("mcpOAuth"), server_url)
            if hit is not None:
                hit["_source"] = source
                return hit
        return None

    @staticmethod
    def _pick(oauth: Any, server_url: str) -> Optional[Dict[str, Any]]:
        """Exact `serverUrl` match first, then same host. Several sign-ins for
        one server (a new plugin name next to an old one's leftover) resolve to
        the one that expires last — never just the first in the map."""
        if not isinstance(oauth, dict):
            return None
        want = server_url.rstrip("/")
        now_ms = time.time() * 1000.0
        exact = []
        same_host = []
        for key, entry in oauth.items():
            if not isinstance(entry, dict) or not entry.get("accessToken"):
                continue
            url = str(entry.get("serverUrl") or "").rstrip("/")
            if url == want:
                exact.append((key, entry))
            elif _host(url) and _host(url) == _host(want):
                same_host.append((key, entry))
        pool = exact or same_host
        if not pool:
            return None
        key, entry = max(pool, key=lambda kv: _expiry_rank(kv[1], now_ms))
        out = dict(entry)
        out["_key"] = key
        return out

    def update_access_token(self, key: str, access_token: str,
                            refresh_token: Optional[str] = None,
                            expires_at_ms: Optional[int] = None) -> None:
        """Write the refreshed token(s) back, preserving everything else and
        the file's 0600 mode."""
        data = self._load()
        oauth = data.get("mcpOAuth")
        if not isinstance(oauth, dict) or key not in oauth:
            return
        entry = dict(oauth[key])
        entry["accessToken"] = access_token
        if refresh_token:
            entry["refreshToken"] = refresh_token
        if expires_at_ms is not None:
            entry["expiresAt"] = expires_at_ms
        oauth[key] = entry
        data["mcpOAuth"] = oauth
        tmp = self.path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------
# HTTP transport
# ---------------------------------------------------------------------------

def _read_body(resp: Any, content_type: str, deadline_s: float = _TIMEOUT_S) -> bytes:
    """The response body, read only as far as the answer.

    An event-stream answer is read event by event and returned as soon as one
    carries the JSON-RPC result: a stream the server leaves open (keep-alive
    events) never reaches end-of-file, so `read()` would wait for ever, and the
    socket timeout never fires while bytes keep arriving (2026-11-02: one
    web_fetch held a local agent's tool server for 20 minutes). A stream still
    without its answer after `deadline_s` of wall clock fails loud instead."""
    started = time.monotonic()
    if "text/event-stream" in (content_type or "") and hasattr(resp, "readline"):
        lines: List[bytes] = []
        while True:
            line = resp.readline()
            if not line:
                break
            lines.append(line)
            text = line.decode("utf-8", "replace").strip()
            if text.startswith("data:"):
                try:
                    obj = json.loads(text[5:].strip())
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                    break
            if time.monotonic() - started > deadline_s:
                raise TransportError("Soleon MCP's event stream sent no answer within {} s".format(int(deadline_s)))
        return b"".join(lines)
    return resp.read()  # a JSON body has a length and ends


def _parse_mcp_body(raw: bytes, content_type: str) -> Dict[str, Any]:
    """The JSON-RPC response object from a JSON or single-event SSE body."""
    text = raw.decode("utf-8", "replace")
    if "text/event-stream" in (content_type or "") or text.lstrip().startswith(("event:", "data:", ":")):
        payloads: List[str] = []
        for line in text.splitlines():
            if line.startswith("data:"):
                payloads.append(line[5:].strip())
        for chunk in reversed(payloads):
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                return obj
        raise TransportError("Soleon MCP answered an event stream with no JSON-RPC result")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        raise TransportError("Soleon MCP answered a non-JSON body ({} bytes)".format(len(raw)))
    if not isinstance(obj, dict):
        raise TransportError("Soleon MCP answered a JSON-RPC body that is not an object")
    return obj


def unwrap_tool_result(rpc: Dict[str, Any]) -> Dict[str, Any]:
    """`result.content[].text` → the tool's parsed envelope. Raises ToolError on
    `isError` or a JSON-RPC `error`."""
    if "error" in rpc and rpc["error"] is not None:
        err = rpc["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise ToolError("Soleon MCP error: {}".format(msg), {"error": "jsonrpc_error", "detail": msg})
    result = rpc.get("result")
    if not isinstance(result, dict):
        raise TransportError("Soleon MCP answered without a result object")
    structured = result.get("structuredContent")
    texts: List[str] = []
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
    joined = "\n".join(texts)
    payload: Dict[str, Any]
    if isinstance(structured, dict):
        payload = structured
    else:
        try:
            parsed = json.loads(joined) if joined.strip() else {}
        except json.JSONDecodeError:
            parsed = {"text": joined}
        payload = parsed if isinstance(parsed, dict) else {"value": parsed}
    if result.get("isError"):
        raise ToolError(joined or "tool call failed", payload)
    return payload


#: Renew a token this many seconds before it expires.
_RENEW_EARLY_S = 60.0


def _expiry_of(entry: Optional[Dict[str, Any]]) -> Optional[float]:
    expires = (entry or {}).get("expiresAt")
    if isinstance(expires, bool) or not isinstance(expires, (int, float)) or not expires:
        return None
    return float(expires)


#: Token-verification failures a tool reports as plain text (PyJWT's expiry
#: message through libs/authz, 2026-11-18) or as the invalid-token envelope.
_AUTH_FAILURE_TEXT = ("signature has expired", "token could not be verified", "token has expired")


#: A sleeping environment (env sleep, AHP-846) answers with one of these codes
#: and starts waking; it takes a few minutes. The structured answer carries
#: `code` and `retry_after_seconds`; until every path sends it, the code inside
#: an error's text (a relayed `503 {"code": "ENV_ASLEEP"}`) counts the same.
SLEEP_CODES = ("ENV_ASLEEP", "ENV_WAKING")
WAKE_WAIT_DEFAULT_S = 15.0
#: The longest one wait (a bigger Retry-After is waited in steps, re-asking).
WAKE_WAIT_MAX_S = 60.0
#: How long a call waits for a waking environment in all before it gives up.
WAKE_TOTAL_S = 300.0
_RETRY_KEYS = ("retry_after_seconds", "retryAfterSeconds", "retry_after", "retryAfter")


def _walk(value: Any, depth: int = 0):
    if depth > 6:
        return
    yield value
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v, depth + 1)
    elif isinstance(value, list):
        for v in value[:50]:
            yield from _walk(v, depth + 1)


def sleeping_env(value: Any) -> Optional[Tuple[str, float]]:
    """`(code, seconds to wait)` when `value` (a tool envelope, an error's
    payload or text, an HTTP body) says the environment is asleep or waking,
    else None. The wait is the answer's own `retry_after_seconds` (or a
    Retry-After it carries), else WAKE_WAIT_DEFAULT_S."""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        text = value
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                value = parsed
        except ValueError:
            pass
    else:
        try:
            text = json.dumps(value, default=str)
        except (TypeError, ValueError):
            text = str(value)
    code = next((c for c in SLEEP_CODES if c in text), None)
    if code is None:
        return None
    wait = None
    for node in _walk(value):
        if isinstance(node, dict):
            for key in _RETRY_KEYS:
                raw = node.get(key)
                if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
                    wait = float(raw)
                elif isinstance(raw, str) and raw.strip().isdigit():
                    wait = float(raw.strip())
                if wait is not None:
                    break
        if wait is not None:
            break
    return code, max(1.0, min(WAKE_WAIT_MAX_S, wait if wait is not None else WAKE_WAIT_DEFAULT_S))


def _say_waking(server_url: str, code: str, wait_s: float, waited_s: float) -> None:
    """One line per wait, where a person running the tool sees it."""
    what = "is waking up" if code == "ENV_WAKING" else "is asleep; waking it"
    sys.stderr.write("Soleon: the environment behind {} {} — trying again in {:.0f} s ({:.0f} s waited, "
                     "gives up after {:.0f} s).\n".format(_host(server_url) or server_url, what, wait_s,
                                                           waited_s, WAKE_TOTAL_S))
    sys.stderr.flush()


def _is_auth_failure(exc: Exception) -> bool:
    """The Soleon tool error that means "your token failed verification":
    `mcp_errors.invalid_token_error` (`stage: auth`) or its plain-text form."""
    payload = getattr(exc, "payload", None)
    if isinstance(payload, dict) and payload.get("stage") == "auth":
        return True
    text = " ".join(str(v) for v in ((payload or {}).get("text"), (payload or {}).get("detail"), str(exc)) if v)
    return any(marker in text.lower() for marker in _AUTH_FAILURE_TEXT)


class SoleonMcpClient:
    """`call_tool(name, arguments)` against the stateless Soleon MCP."""

    def __init__(
        self,
        server_url: Optional[str] = None,
        credentials_path: Optional[str] = None,
        token_override: Optional[str] = None,
        sleep: Callable[[float], None] = time.sleep,
        opener: Optional[Callable[..., Any]] = None,
        on_waking: Optional[Callable[[str, str, float, float], None]] = None,
        wake_total_s: float = WAKE_TOTAL_S,
    ):
        self.server_url = (server_url or DEFAULT_SERVER_URL).rstrip("/")
        #: Told each time a call waits for a sleeping environment (server, code, wait, waited so far).
        self._on_waking = on_waking or _say_waking
        self._wake_total_s = wake_total_s
        self.store = CredentialStore(credentials_path)
        self._token_override = token_override if token_override is not None else os.environ.get(TOKEN_ENV_VAR)
        self._sleep = sleep
        self._open = opener or urllib.request.urlopen
        self._next_id = 1
        self._entry: Optional[Dict[str, Any]] = None
        self._token: Optional[str] = None
        #: When the token in use expires (ms since the epoch), when known.
        self._expires_at_ms: Optional[float] = None
        #: The token a refresh already failed for: ONE refresh per token, so a
        #: rejected refresh is never retried, while a long-running process (the
        #: knowledge-base loop runs for hours) renews again after every expiry.
        self._refresh_failed_for: Optional[str] = None
        #: The agent's tool servers run a step's calls together
        #: (soleon_parallel.py): one of them reads or renews the token at a time.
        self._token_lock = threading.RLock()

    # -- token -------------------------------------------------------------

    def _resolve_token(self) -> str:
        with self._token_lock:
            return self._resolve_token_locked()

    def _resolve_token_locked(self) -> str:
        if self._token:
            if not self._token_override and self._expiring():
                # Adopt a token another process saved first; else renew it here.
                if not self._reload_from_store():
                    self._try_refresh()
            return self._token
        if self._token_override:
            self._token = self._token_override
            return self._token
        entry = self.store.find_entry(self.server_url)
        if entry is None:
            raise MissingTokenError(RECONNECT_INSTRUCTION)
        self._entry = entry
        self._token = str(entry["accessToken"])
        self._expires_at_ms = _expiry_of(entry)
        if self._expiring():
            self._try_refresh()
        return self._token

    def _expiring(self) -> bool:
        """The token in use expires within a minute (False when its expiry is unknown)."""
        return bool(self._expires_at_ms) and self._expires_at_ms / 1000.0 <= time.time() + _RENEW_EARLY_S

    def _reload_from_store(self) -> bool:
        """Adopt a token another process saved since this one read it. Claude
        Code and every sibling tools server share one credentials entry, and a
        refresh rotates the refresh token: when another process refreshed first,
        this process's own refresh fails, while the store already holds a
        working token (2026-11-03: a build failed "token rejected" and the very
        next call, 3 s later, worked). True when the store's token is new."""
        if self._token_override:
            return False
        with self._token_lock:
            return self._reload_from_store_locked()

    def _reload_from_store_locked(self) -> bool:
        entry = self.store.find_entry(self.server_url)
        fresh = str(entry.get("accessToken") or "") if entry else ""
        if not fresh or fresh == self._token:
            return False
        expiry = _expiry_of(entry)
        if expiry and expiry / 1000.0 <= time.time():
            return False  # the store holds nothing newer than an expired token
        self._entry, self._token = entry, fresh
        self._expires_at_ms = expiry
        return True

    def _try_refresh(self, seen: Optional[str] = None) -> bool:
        """ONE refresh_token grant per token. True when a new access token is in place.
        `seen`: the token a call was refused with; when another call has renewed
        it meanwhile, that renewal is the answer (no second grant)."""
        with self._token_lock:
            if seen is not None and self._token and self._token != seen:
                return True
            return self._try_refresh_locked()

    def _try_refresh_locked(self) -> bool:
        entry = self._entry
        if not entry or not entry.get("refreshToken") or not entry.get("clientId"):
            return False
        if self._refresh_failed_for is not None and self._refresh_failed_for == self._token:
            return False
        self._refresh_failed_for = self._token
        try:
            meta_url = _origin(self.server_url) + "/.well-known/oauth-authorization-server"
            req = urllib.request.Request(meta_url, headers={"Accept": "application/json"})
            with self._open(req, timeout=30) as resp:
                meta = json.loads(resp.read().decode("utf-8", "replace"))
            token_endpoint = meta.get("token_endpoint") if isinstance(meta, dict) else None
            if not token_endpoint:
                return False
            form = {
                "grant_type": "refresh_token",
                "refresh_token": entry["refreshToken"],
                "client_id": entry["clientId"],
            }
            if entry.get("clientSecret"):
                form["client_secret"] = entry["clientSecret"]
            body = urllib.parse.urlencode(form).encode("ascii")
            req = urllib.request.Request(
                token_endpoint, data=body, method="POST",
                headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            )
            with self._open(req, timeout=30) as resp:
                tok = json.loads(resp.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
            return False
        access = tok.get("access_token") if isinstance(tok, dict) else None
        if not access:
            return False
        expires_in = tok.get("expires_in")
        expires_at_ms = None
        if isinstance(expires_in, (int, float)):
            expires_at_ms = int((time.time() + float(expires_in)) * 1000)
        self._token = str(access)
        self._expires_at_ms = expires_at_ms
        if tok.get("refresh_token"):
            entry["refreshToken"] = tok["refresh_token"]
        if entry.get("_source") != "file":
            return True  # Keychain: Claude Code's item, refreshed in memory only
        try:
            self.store.update_access_token(
                entry["_key"], self._token, tok.get("refresh_token"), expires_at_ms,
            )
        except OSError:
            pass  # the token still works for this process; persisting it is best-effort
        return True

    # -- wire --------------------------------------------------------------

    def _post(self, payload: Dict[str, Any], token: str) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.server_url, data=body, method="POST",
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": PROTOCOL_VERSION,
            },
        )
        with self._open(req, timeout=_TIMEOUT_S) as resp:
            ctype = resp.headers.get("Content-Type", "") if hasattr(resp, "headers") else ""
            raw = _read_body(resp, ctype)
        return _parse_mcp_body(raw, ctype)

    def _wait_for_wake(self, found: Optional[Tuple[str, float]], waited: float) -> Optional[float]:
        """Wait once for a sleeping environment to wake; the new total waited,
        or None when the answer is not a sleeping one or the time is used up."""
        if found is None or waited >= self._wake_total_s:
            return None
        code, wait = found
        wait = min(wait, self._wake_total_s - waited)
        if wait <= 0:
            return None
        self._on_waking(self.server_url, code, wait, waited)
        self._sleep(wait)
        return waited + wait

    @staticmethod
    def _http_sleep_answer(exc: Any, body: bytes) -> Optional[Tuple[str, float]]:
        found = sleeping_env(body)
        if found is None:
            return None
        header = None
        try:
            header = (exc.headers or {}).get("Retry-After") if getattr(exc, "headers", None) is not None else None
        except Exception:  # noqa: BLE001 — a header that cannot be read is no header
            header = None
        if header and str(header).strip().isdigit() and not any(k in body.decode("utf-8", "replace")
                                                                 for k in _RETRY_KEYS):
            return found[0], max(1.0, min(WAKE_WAIT_MAX_S, float(str(header).strip())))
        return found

    def list_tools(self) -> List[Dict[str, Any]]:
        """`tools/list`: the tools the server offers this person, each with its
        input schema. One refresh on a 401, as `call_tool` does; a sleeping
        environment is waited for (up to WAKE_TOTAL_S)."""
        token = self._resolve_token()
        waited = 0.0
        attempt = 0
        while attempt < 2:
            try:
                rpc = self._post({"jsonrpc": "2.0", "id": self._next_id, "method": "tools/list", "params": {}}, token)
            except urllib.error.HTTPError as exc:
                if getattr(exc, "code", 0) == 401 and attempt == 0 and self._try_refresh(seen=token):
                    token = self._token or token
                    attempt += 1
                    continue
                try:
                    body = exc.read() or b""
                except Exception:  # noqa: BLE001 — an unreadable body is an empty one
                    body = b""
                more = self._wait_for_wake(self._http_sleep_answer(exc, body), waited)
                if more is not None:
                    waited = more
                    continue
                raise TransportError("Soleon MCP HTTP {} on tools/list".format(getattr(exc, "code", 0)))
            except urllib.error.URLError as exc:
                raise TransportError("Soleon MCP unreachable: {}".format(getattr(exc, "reason", exc)))
            finally:
                self._next_id += 1
            tools = (rpc.get("result") or {}).get("tools") if isinstance(rpc, dict) else None
            if not isinstance(tools, list):
                raise TransportError("Soleon MCP tools/list answered no tool list")
            return [t for t in tools if isinstance(t, dict)]
        raise AuthError("Soleon rejected the token (401). " + RECONNECT_INSTRUCTION)

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """One `tools/call`; returns the tool's parsed JSON envelope. A sleeping
        environment (ENV_ASLEEP / ENV_WAKING, as a structured answer, an HTTP
        error or an error envelope) is waited for and asked again, honouring its
        retry_after_seconds, for up to WAKE_TOTAL_S in all; one line per wait."""
        token = self._resolve_token()
        attempt = 0
        reloaded = False
        auth_retried = False
        waited = 0.0
        while True:
            rpc_id = self._next_id
            self._next_id += 1
            payload = {
                "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
            try:
                rpc = self._post(payload, token)
            except urllib.error.HTTPError as exc:
                code = getattr(exc, "code", 0)
                body = b""
                try:
                    body = exc.read() or b""
                except Exception:
                    pass
                if code != 401:
                    more = self._wait_for_wake(self._http_sleep_answer(exc, body), waited)
                    if more is not None:
                        waited = more
                        continue
                if code == 401:
                    if self._try_refresh(seen=token):
                        token = self._token or token
                        continue
                    if not reloaded and self._reload_from_store():
                        reloaded = True
                        token = self._token or token
                        continue
                    raise AuthError("Soleon rejected the token (401). " + RECONNECT_INSTRUCTION)
                if code == 429 and attempt < _RETRY_429_ATTEMPTS - 1:
                    self._sleep(min(0.5 * (2 ** attempt), 8.0))
                    attempt += 1
                    continue
                raise TransportError("Soleon MCP HTTP {} on tools/call {}".format(code, name))
            except urllib.error.URLError as exc:
                raise TransportError("Soleon MCP unreachable: {}".format(getattr(exc, "reason", exc)))
            try:
                result = unwrap_tool_result(rpc)
            except ToolError as exc:
                more = self._wait_for_wake(sleeping_env(exc.payload) or sleeping_env(str(exc)), waited)
                if more is not None:
                    waited = more
                    continue
                # A tool that re-verifies the bearer itself (the admin forwards)
                # reports an expired token as a tool error with stage "auth",
                # not as HTTP 401 (2026-11-18: a knowledge-base loop died on
                # "cognito: Signature has expired" after two hours).
                if auth_retried or not _is_auth_failure(exc):
                    raise
                auth_retried = True
                if self._reload_from_store() or self._try_refresh(seen=token):
                    token = self._token or token
                    continue
                raise
            # The server's own error answer (`{error, detail, status}`, never a finished call's result, whose
            # text may mention anything) for a sleeping environment: wait, then ask again.
            if is_platform_error(result):
                more = self._wait_for_wake(sleeping_env(result), waited)
                if more is not None:
                    waited = more
                    continue
            return result


# ---------------------------------------------------------------------------
# Local-control await helper (spec D14 — no client-side timeout)
# ---------------------------------------------------------------------------

#: The platform's cap on model answers in one get_agent_tool_result (agent-infra
#: local_emulation._MODEL_ANSWERS_MAX).
MODEL_ANSWERS_MAX = 32


def await_control(
    client: SoleonMcpClient,
    slug: str,
    envelope: Dict[str, Any],
    *,
    app_env: str = "dev",
    interval_s: float = 1.5,
    sleep: Optional[Callable[[float], None]] = None,
    on_wait: Optional[Callable[[Dict[str, Any]], None]] = None,
    answer_models: Optional[Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]] = None,
    on_steps: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
) -> Dict[str, Any]:
    """Follow a `{state: pending, call_id}` envelope until it is `done` or
    `error`, polling `get_agent_tool_result`. Never gives up — a cold container
    can take minutes and the platform behaviour is to wait for the tool.

    A pending envelope may carry `model_requests`: model calls a code run of
    this call is waiting on, which the platform never answers with its own
    model for a local caller. `answer_models` answers them (headless Claude
    Code, `soleon_local_model.py`) and the answers ride the next poll. Without
    it each one is answered with an error, so the run fails at once instead
    of waiting out its timeout.

    `on_steps` (a call sent with `live_steps`) gets the steps the call's tool
    has finished so far, each once and in order, as soon as the platform has
    them: every poll names the last one it holds."""
    do_sleep = sleep or client._sleep
    after = ["0"]

    def take(answer: Any) -> bool:
        steps = answer.get("live_steps") if isinstance(answer, dict) and on_steps is not None else None
        if not isinstance(steps, list) or not steps:
            return False
        after[0] = str((steps[-1] or {}).get("id") or after[0])
        on_steps(steps)
        return True

    def poll(**more: Any) -> Dict[str, Any]:
        args = {"slug": slug, "app_env": app_env, "call_id": envelope["call_id"], **more}
        if on_steps is not None:
            args["steps_after"] = after[0]
        return client.call_tool("get_agent_tool_result", args)

    more_coming = take(envelope)
    while isinstance(envelope, dict) and envelope.get("state") == "pending":
        requests = envelope.get("model_requests") or []
        if requests:
            answers = answer_models(requests) if answer_models else [
                {"request_id": r.get("request_id"),
                 "error": "this local caller cannot answer model calls"} for r in requests]
            # The platform takes at most MODEL_ANSWERS_MAX answers per call; a
            # batch of code runs (call_agent_tools) can wait on more. Every
            # chunk goes before the next poll is read, so an answer already
            # sent is never asked of the local model again.
            for i in range(0, max(1, len(answers)), MODEL_ANSWERS_MAX):
                sent = answers[i:i + MODEL_ANSWERS_MAX]
                try:
                    answer = poll(model_answers=sent)
                except TransportError:
                    # The answers cost local model time: send them once more
                    # before giving up (an already-stored answer counts as stale).
                    do_sleep(interval_s)
                    answer = poll(model_answers=sent)
                more_coming = take(answer)
                # A later chunk still needs the call's id, which an answer in error may not carry.
                envelope = dict(answer, call_id=envelope["call_id"]) if isinstance(answer, dict) else answer
            continue
        if on_wait:
            on_wait(envelope)
        if not more_coming:  # an answer that brought steps came early: ask for the next ones at once
            do_sleep(interval_s)
        envelope = poll()
        more_coming = take(envelope)
    return resolve_stored_result(client, envelope)


#: Keys the platform strips from a finished op's envelope before answering
#: (agent-infra `capabilities._local_control_respond`); a downloaded envelope
#: is shaped the same way so every caller sees one shape.
_ENVELOPE_BOOKKEEPING = ("op", "callId", "turnId", "sessionId")


def resolve_stored_result(client: SoleonMcpClient, envelope: Any) -> Any:
    """Download a result the platform answered only as a link (AHP-1191).

    A finished op whose result is too large to ride the reply (over 800,000
    characters) answers `result: {}` plus `result_url`. On Soleon the agent
    gets that result whole, so the local agent must too: fetch it and answer
    exactly as if it had arrived inline. The link is a presigned S3 URL, so
    no bearer is sent. A failed download raises; it never reads as an empty
    result."""
    if not isinstance(envelope, dict) or not envelope.get("result_url") or envelope.get("result"):
        return envelope
    url = str(envelope["result_url"])
    try:
        with client._open(urllib.request.Request(url, headers={"Accept": "application/json"}),
                          timeout=300) as resp:
            stored = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise TransportError(
            "could not download the {}-character result of call {} from its result_url ({}). "
            "Retry: get_agent_tool_result answers a fresh link.".format(
                envelope.get("result_chars"), envelope.get("call_id"), exc)) from exc
    if not isinstance(stored, dict):
        raise TransportError("the stored result of call {} is not a JSON object".format(envelope.get("call_id")))
    out = dict(envelope)
    out.pop("next_action", None)  # it said "download result_url" — done
    if out.get("state") == "error":
        out["error"] = stored.get("error") or out.get("error")
        out["detail"] = stored.get("detail") or out.get("detail")
        if stored.get("next_action"):
            out["next_action"] = stored["next_action"]
        return out
    out["result"] = {k: v for k, v in stored.items() if k not in _ENVELOPE_BOOKKEEPING}
    if stored.get("turnId") and not out.get("turn_id"):
        out["turn_id"] = stored["turnId"]
    return out


def is_platform_error(envelope: Any) -> bool:
    """A non-2xx platform envelope (`{error, detail, next_action, status}`) —
    as opposed to a control envelope whose `state` says done/error/pending."""
    return (
        isinstance(envelope, dict)
        and "state" not in envelope
        and "body" not in envelope
        and bool(envelope.get("error"))
    )


def describe_error(envelope: Dict[str, Any]) -> str:
    err = str(envelope.get("error") or "error")
    detail = str(envelope.get("detail") or "")
    nxt = str(envelope.get("next_action") or "")
    out = err
    if detail:
        out += ": " + detail
    if nxt:
        out += " — " + nxt
    return out
