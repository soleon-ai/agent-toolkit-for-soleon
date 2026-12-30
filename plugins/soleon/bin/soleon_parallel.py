"""A step's tool calls run together, as on Soleon.

The platform runs every call of one model step at the same time (agent-infra
`containers/maverick-agent/maverick/agent/loop.py`: `bounded_gather` over
`_in_file_order`), at most the agent's fan-out at once
(`containers/shared/effort.py` `_TOOL_FANOUT_LIMIT`: 2/4/6/8 for
swift/balanced/thorough/exhaustive), and a file call on a path that an EARLIER
call of the same step writes waits for that write to finish.

Locally two things stood in the way, and both are needed:

- Claude Code sends a step's MCP calls together only for tools marked
  `readOnlyHint` (measured 2026-11-23: two 4 s calls took 8 s unmarked, 4 s
  marked). `mark_concurrent` adds the mark. It carries no permission meaning
  here: the pull pre-approves both of the agent's servers by name, and
  approval-gated tools stay unmarked, so they still run one at a time.
- The stdio servers answered one request at a time. `ParallelCalls` runs each
  `tools/call` on its own thread, in the order received, holding back a call
  on a path an earlier call of the batch writes, and writes each answer whole.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import soleon_local_run

#: The platform's fan-out per effort stop (effort.py STOPS / _TOOL_FANOUT_LIMIT).
FANOUT = {"swift": 2, "balanced": 4, "thorough": 6, "exhaustive": 8}
DEFAULT_FANOUT = FANOUT["balanced"]  # effort.py: default and ceiling "balanced"

#: loop.py _FILE_WRITE_TOOLS / _FILE_PATH_TOOLS.
FILE_WRITE_TOOLS = frozenset({"write_file", "edit_file"})
FILE_PATH_TOOLS = FILE_WRITE_TOOLS | {"read_file"}


def fanout_of(agent_dir: Optional[str]) -> int:
    """The agent's fan-out: its own `loop.dimensions.fanout` setting, else its
    effort's default stop (capped by its ceiling, as the platform resolves
    both), else balanced. Reading only the effort held a Swift agent set to
    `widest` to 2 calls at once locally, 8 on Soleon (Dan 2026-12-29)."""
    try:
        with open(os.path.join(agent_dir or "", "config.json"), "r", encoding="utf-8") as fh:
            loop = (json.load(fh) or {}).get("loop") or {}
    except (OSError, ValueError, AttributeError):
        return DEFAULT_FANOUT
    return FANOUT[soleon_local_run.fanout_stop(loop)]


def file_path_of(name: str, arguments: Any) -> Optional[str]:
    """loop.py _file_path_of: the normalised path of a file call, else None."""
    if name not in FILE_PATH_TOOLS or not isinstance(arguments, dict):
        return None
    path = arguments.get("path")
    return path.strip().lstrip("./").rstrip("/") if isinstance(path, str) and path.strip() else None


def mark_concurrent(tool: Dict[str, Any]) -> Dict[str, Any]:
    """A published tool Claude Code may run alongside the step's other calls."""
    return dict(tool, annotations=dict(tool.get("annotations") or {}, readOnlyHint=True))


#: The fan-out place the current call thread holds (`ParallelCalls`), so `platform_wait` can give it up.
_thread = threading.local()


@contextlib.contextmanager
def platform_wait():
    """While a call waits for Soleon it holds no fan-out place here. Soleon applies the agent's fan-out to each
    request it runs (agent-infra containers/shared/local_control.py `call_tools`, `fanout_limit`), and a place
    held here while the call waited kept the step's other calls from reaching the batcher at all: at swift (2)
    one call was on Soleon, one waited to join the next request, and the rest waited for a place, so a step's
    reads went one request each (Pluto 2026-12-06: four reads of one step, 1.7-1.9 s apiece, in a row)."""
    place = getattr(_thread, "place", None)
    if place is None:
        yield
        return
    _thread.place = None
    place.release()
    try:
        yield
    finally:
        place.acquire()
        _thread.place = place


class ParallelCalls:
    """`submit(msg, handle)` runs `handle(msg)` on its own thread and writes
    the answer with `write(resp)`. At most `limit` run at once; a call waits
    (without holding a place) for an earlier call that writes its path."""

    def __init__(self, write: Callable[[Dict[str, Any]], None], limit: int = DEFAULT_FANOUT,
                 log: Callable[[str], None] = lambda _m: None):
        self._write = write
        self._places = threading.BoundedSemaphore(max(1, int(limit)))
        self._lock = threading.Lock()
        self._last_write: Dict[str, threading.Event] = {}
        self._log = log
        self._threads: list = []
        #: Set in a helper's servers only: its step limit (soleon_local_run.StepLimit).
        self._steps = soleon_local_run.StepLimit.from_env()

    def submit(self, msg: Dict[str, Any], handle: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]) -> None:
        params = msg.get("params") or {}
        name = str(params.get("name") or "")
        _trace("received", [{"name": name}])
        path = file_path_of(name, params.get("arguments"))
        with self._lock:
            before = self._last_write.get(path) if path else None
            done = threading.Event() if path and name in FILE_WRITE_TOOLS else None
            if done is not None:
                self._last_write[path] = done
            self._threads = [t for t in self._threads if t.is_alive()]
            t = threading.Thread(target=self._run, args=(msg, handle, before, done, path), daemon=True,
                                 name="call-{}".format(msg.get("id")))
            self._threads.append(t)
        t.start()

    def _run(self, msg, handle, before, done, path) -> None:
        resp: Optional[Dict[str, Any]]
        try:
            if before is not None:
                before.wait()
            with self._places:
                _thread.place = self._places
                try:
                    refused = self._steps.refusal() if self._steps else None
                    resp = {"jsonrpc": "2.0", "id": msg.get("id"), "result": refused} if refused else handle(msg)
                    if self._steps and not refused and resp and "result" in resp:
                        resp = dict(resp, result=self._steps.close(resp["result"]))
                finally:
                    _thread.place = None
        except Exception as exc:  # noqa: BLE001 — one bad call must not kill the server
            self._log("internal error on {}: {}".format(msg.get("method"), type(exc).__name__))
            resp = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": str(exc)}}
        finally:
            if done is not None:
                done.set()
                with self._lock:
                    if self._last_write.get(path) is done:
                        del self._last_write[path]
        if resp is not None:
            self._write(resp)

    def join(self, timeout_s: Optional[float] = None) -> None:
        """Waits for the calls in flight (tests, and a clean end of input)."""
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout_s)


def line_writer(out) -> Callable[[Dict[str, Any]], None]:
    """One JSON-RPC answer per line, never two interleaved."""
    lock = threading.Lock()

    def write(resp: Dict[str, Any]) -> None:
        data = (json.dumps(resp) + "\n").encode("utf-8")
        with lock:
            out.write(data)
            out.flush()
    return write


#: How long the first platform call of a step waits for the step's other calls
#: before it goes: Claude Code sends a step's calls within a few milliseconds.
BATCH_WINDOW_S = 0.05
#: The platform's cap on one batch (agent-infra local_control TOOL_CALLS_MAX).
BATCH_MAX = 16
#: The platform caps a batch's calls at 200,000 characters in all (the same cap
#: as ONE call's args, call_agent_tool): a batch stops below it, with headroom.
BATCH_MAX_CHARS = 180_000

_BATCH_DEFAULT_NEXT = ("Read error/detail; fix the call (or ask the person, for "
                       "approval_required) and retry.")

#: The calls Soleon's queue gives their own lanes (agent-infra lambda/data_invoke/local_call_verbs.py
#: `_SLOW_LOCAL_TOOLS`, `_slow_local_call`): a sandbox code run, a web call, a browser call, an approval. Every
#: other call of a local conversation rides the developer's ONE fast lane, a FIFO group that runs one request at
#: a time.
#: A web call waits on another site, and each goes as its OWN request (`_WEB_LOCAL_TOOLS` there gives each the
#: next slow lane): on Soleon the agent's loop finishes each call of a step on its own, and one request answers
#: only with its slowest call (Carhartt, 2026-12-08: a search that took 2 s came back after 29 s, behind an
#: archived page's download on the fast lane, and the look note written beside it waited as long).
WEB_TOOLS = frozenset({"web_search", "web_fetch"})
SLOW_TOOLS = frozenset({"write_and_run_code", "run_code_file", "approve_pending_action"}) | WEB_TOOLS


#: When set, every platform call's arrival, request and answer is appended to this file (one JSON line each,
#: with wall-clock time), to see how a run's calls reach Soleon. Off by default. A tool server started by an app
#: does not inherit the shell's environment, so a file `batch-trace.on` beside TRACE_DEFAULT turns it on too.
TRACE_ENV = "SOLEON_BATCH_TRACE"
TRACE_DEFAULT = os.path.join(os.path.expanduser("~"), ".claude", "soleon", "batch-trace.jsonl")
_trace_lock = threading.Lock()


def _trace(event: str, calls: List[Dict[str, Any]]) -> None:
    path = os.environ.get(TRACE_ENV) or (
        TRACE_DEFAULT if os.path.exists(os.path.join(os.path.dirname(TRACE_DEFAULT), "batch-trace.on")) else None)
    if not path:
        return
    line = json.dumps({"t": round(time.time(), 3), "pid": os.getpid(), "event": event,
                       "names": [str(c.get("name")) for c in calls]})
    try:
        with _trace_lock, open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass  # a trace that cannot be written changes nothing about the call


def slow_call(name: Any) -> bool:
    """True for a call Soleon queues on a slow lane (`_slow_local_call`)."""
    n = name if isinstance(name, str) else ""
    return n in SLOW_TOOLS or n.startswith("browser_") or "code_execution" in n


def split_batch(envelope: Any, count: int) -> List[Any]:
    """The answer of each call of a finished `call_agent_tools`, shaped exactly
    as `call_agent_tool` answers that call alone. A batch that failed as a whole
    is every call's answer."""
    if not isinstance(envelope, dict) or envelope.get("state") != "done":
        return [envelope] * count
    result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
    results = result.get("results")
    if not isinstance(results, list) or len(results) != count:
        bad = {"status": 200, "state": "error", "call_id": envelope.get("call_id"), "op": "tool_call",
               "error": "batch_result_malformed",
               "detail": "Soleon answered the step's calls without one answer per call.",
               "next_action": "Retry the call."}
        return [bad] * count
    common = {"call_id": envelope.get("call_id"), "op": "tool_call", "session_id": envelope.get("session_id")}
    if envelope.get("turn_id"):
        common["turn_id"] = envelope["turn_id"]
    out = []
    for r in results:
        r = r if isinstance(r, dict) else {"error": "batch_result_malformed", "detail": str(r)[:200]}
        if r.get("error"):
            out.append({"status": 200, "state": "error", **common, "error": r["error"],
                        "detail": r.get("detail") or "", "next_action": r.get("next_action") or _BATCH_DEFAULT_NEXT,
                        **{k: v for k, v in r.items() if k in ("tool", "missing", "preview", "elapsed_ms")}})
        else:
            out.append({"status": 200, "state": "done", **common, "result": r})
    return out


class PlatformBatcher:
    """A step's platform calls go to Soleon as ONE `call_agent_tools` request,
    which runs them together in one turn, as the agent's own loop runs a step's
    calls on the platform. A call alone goes as `call_agent_tool`, as before.

    `run(call)` blocks until that call's answer is in. `call` is the
    `call_agent_tool` arguments of one call (slug, app_env, name, args,
    approved, conversation, turn, ...). `send_one(call)` and
    `send_batch(calls)` make the request and follow it to its end (polling
    included); `send_batch` raises `BatchUnsupported` when the platform has no
    such op, and the calls then go one by one from then on.

    Claude Code starts each call as soon as the model has written it, so a
    step's calls arrive about half a second apart, not within the window. A
    quick call (`slow_call` false) that arrives while another quick call of
    the turn is on Soleon therefore waits for it and goes with every other
    call that arrived meanwhile, as ONE request: Soleon's fast lane would run
    them one at a time anyway, about 1.2 s each (Pluto 2026-12-06: four notes
    of a step came back 2.8, 3.7, 4.6 and 5.8 s after they were written; a
    read_file spent 0.26 s being dispatched, 0.6 s in InvokeAgentRuntime).
    A slow call never shares a request with quick ones: the request would
    take a slow lane and its notes would wait for the build."""

    def __init__(self, send_one: Callable[[Dict[str, Any]], Any],
                 send_batch: Callable[[List[Dict[str, Any]]], Any],
                 window_s: float = BATCH_WINDOW_S, log: Callable[[str], None] = lambda _m: None):
        self._send_one = send_one
        self._send_batch = send_batch
        self._window_s = window_s
        self._log = log
        self._lock = threading.Lock()
        self._pending: List[Dict[str, Any]] = []
        #: the turn's quick calls waiting for the request on Soleon to finish, by `_key`
        self._fast: Dict[tuple, List[Dict[str, Any]]] = {}
        self._supported = True

    @staticmethod
    def _key(call: Dict[str, Any]) -> tuple:
        return tuple(call.get(k) for k in ("slug", "app_env", "conversation", "turn", "user"))

    def run(self, call: Dict[str, Any]) -> Any:
        _trace("arrive", [call])
        try:
            with platform_wait():
                return self._run(call)
        finally:
            _trace("answered", [call])

    def _run(self, call: Dict[str, Any]) -> Any:
        # An approved call, or one made under an extraction job, is the
        # person's yes or a job's own op: it goes alone, as before.
        if not self._supported or call.get("approved") or any(k.startswith("extraction") for k in call):
            return self._send_one(call)
        if call.get("name") in WEB_TOOLS:
            _trace("send", [call])
            return self._send_one(call)  # its own request, its own slow lane (WEB_TOOLS)
        slot = {"call": call, "done": threading.Event(), "answer": None, "error": None}
        if slow_call(call.get("name")):
            with self._lock:
                self._pending.append(slot)
                leader = len(self._pending) == 1
            if leader:
                time.sleep(self._window_s)
                with self._lock:
                    group, self._pending = self._pending, []
                self._flush(group)
        else:
            key = self._key(call)
            with self._lock:
                queue = self._fast.get(key)
                start = queue is None
                if start:
                    queue = self._fast[key] = []
                queue.append(slot)
            if start:
                threading.Thread(target=self._drain, args=(key,), daemon=True, name="fast-lane").start()
        slot["done"].wait()
        if slot["error"] is not None:
            raise slot["error"]
        return slot["answer"]

    def _drain(self, key: tuple) -> None:
        """Send the turn's quick calls, one request at a time, each holding every call that arrived while the
        one before it was on Soleon; ends when none is waiting."""
        time.sleep(self._window_s)
        while True:
            with self._lock:
                group = self._fast.get(key) or []
                if not group:
                    self._fast.pop(key, None)
                    return
                self._fast[key] = []
            try:
                self._flush(group)
            except Exception as exc:  # noqa: BLE001 — every waiting call must get an answer, and the lane go on
                for s in group:
                    if not s["done"].is_set():
                        s["error"] = exc
                        s["done"].set()

    @staticmethod
    def _chunks(slots: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """The step's calls in batches the platform accepts: at most BATCH_MAX calls and BATCH_MAX_CHARS of
        arguments each (two 120 KB writes pass alone and must not fail together)."""
        out: List[List[Dict[str, Any]]] = []
        cur: List[Dict[str, Any]] = []
        size = 0
        for s in slots:
            n = len(json.dumps(s["call"].get("args"), default=str))
            if cur and (len(cur) >= BATCH_MAX or size + n > BATCH_MAX_CHARS):
                out.append(cur)
                cur, size = [], 0
            cur.append(s)
            size += n
        if cur:
            out.append(cur)
        return out

    def _flush(self, group: List[Dict[str, Any]]) -> None:
        threads = []
        started: set = set()
        try:
            by_key: Dict[tuple, List[Dict[str, Any]]] = {}
            for s in group:
                by_key.setdefault(self._key(s["call"]), []).append(s)
            for slots in by_key.values():
                for chunk in self._chunks(slots):
                    t = threading.Thread(target=self._send, args=(chunk,), daemon=True, name="batch")
                    t.start()
                    threads.append(t)
                    started.update(id(s) for s in chunk)
        except Exception as exc:  # noqa: BLE001 — every waiting call must get an answer
            for s in group:
                if id(s) not in started:
                    s["error"] = exc
                    s["done"].set()
        finally:
            for t in threads:
                t.join()

    def _send(self, slots: List[Dict[str, Any]]) -> None:
        _trace("send", [s["call"] for s in slots])
        try:
            if len(slots) == 1 or not self._supported:
                for s in slots:
                    self._deliver(s, lambda c=s["call"]: self._send_one(c))
                return
            try:
                envelope = self._send_batch([s["call"] for s in slots])
            except BatchUnsupported as exc:
                self._log("the platform runs no batches ({}); calls go one by one".format(exc))
                self._supported = False
                threads = [threading.Thread(target=self._deliver, args=(s, lambda c=s["call"]: self._send_one(c)),
                                            daemon=True) for s in slots]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                return
            except Exception as exc:  # noqa: BLE001 — every call of the batch gets the batch's failure
                for s in slots:
                    s["error"] = exc
                    s["done"].set()
                return
            self._log("{} calls ran together ({})".format(
                len(slots), ", ".join(str(s["call"].get("name")) for s in slots)))
            for s, answer in zip(slots, split_batch(envelope, len(slots))):
                s["answer"] = answer
                s["done"].set()
        finally:
            for s in slots:
                s["done"].set()

    @staticmethod
    def _deliver(slot: Dict[str, Any], send: Callable[[], Any]) -> None:
        try:
            slot["answer"] = send()
        except Exception as exc:  # noqa: BLE001 — raised in the caller's thread
            slot["error"] = exc
        finally:
            slot["done"].set()


class BatchUnsupported(Exception):
    """The platform has no `call_agent_tools` / `tool_calls` op (an older Soleon)."""


def batch_refused(text: str) -> bool:
    """A platform answer saying it runs no batches: the MCP server has no `call_agent_tools`, a control route
    or the data verb refuses the op (`BAD_OP`), or the agent's container predates it ("local_control.op
    must be one of ...")."""
    t = text or ""
    return ("call_agent_tools" in t and ("nknown tool" in t or "Tool not found" in t or "no such tool" in t)) \
        or "BAD_OP" in t or ("local_control.op must be one of" in t and "tool_calls" not in t.split("one of", 1)[-1])


# --- One batch for the agent's two servers -----------------------------------------------------------------
# The file tools (soleon-workspace) and the other tools (soleon-agent-tools) are two processes, so a step that
# writes a note and fetches a page made two requests, and Soleon's queue ran them one after the other. The
# agent-tools server hosts a broker on 127.0.0.1; the workspace server hands its platform calls to it, so the
# step's calls from both servers join one batch. Without a broker (an older server, a worker) each server
# batches its own calls, as before.

def broker_file(agent_dir: str, parent: Optional[int] = None) -> str:
    """Where the broker of THIS Claude Code session (the servers' common parent) is announced."""
    return os.path.join(agent_dir, ".batch-broker-{}.json".format(session_pid() if parent is None else parent))


#: Process images that start Python on Windows and stay alive as the interpreter's parent: a virtual
#: environment's Scripts\python.exe is a redirector that runs the base interpreter as its CHILD, and the
#: `py` launcher does the same.
_LAUNCHERS = ("python.exe", "pythonw.exe", "python3.exe", "py.exe", "pyw.exe")
_SESSION_PID: List[int] = []


def session_pid(processes: Optional[Dict[int, Tuple[int, str]]] = None) -> int:
    """The process both of a session's tool servers descend from: the parent, past any Python launcher.

    Each server of an agent started from a venv's python.exe on Windows has its OWN launcher process as
    its parent, so `os.getppid()` differed between the two, the workspace server never found the agent
    server's broker, and the two batched alone (2026-12-12, Dan's machine: the venv launcher sat between
    Claude Code and each server). `processes`: pid -> (parent pid, image name), read from Windows when
    not given; elsewhere the parent is the session."""
    pid = os.getppid()
    if processes is None:
        if os.name != "nt":
            return pid
        if _SESSION_PID:
            return _SESSION_PID[0]  # a process's ancestors do not change: one snapshot per process
        _SESSION_PID.append(session_pid(_windows_processes()))
        return _SESSION_PID[0]
    for _hop in range(4):
        entry = processes.get(pid)
        if entry is None or entry[1].lower() not in _LAUNCHERS or not entry[0]:
            return pid
        pid = entry[0]
    return pid


def _windows_processes() -> Dict[int, Tuple[int, str]]:
    """pid -> (parent pid, image name) of every process (Toolhelp snapshot); {} when it cannot be read."""
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                        ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                        ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                        ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                        ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
        if not snap or snap == wintypes.HANDLE(-1).value:
            return {}
        out: Dict[int, Tuple[int, str]] = {}
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                out[int(entry.th32ProcessID)] = (int(entry.th32ParentProcessID), str(entry.szExeFile))
                ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snap)
        return out
    except Exception:  # noqa: BLE001 — unreadable: the parent stands, as before
        return {}


#: The exception classes a broker call may raise, by name, re-raised as the same class on the other side.
_ERRORS: Dict[str, Any] = {}


def register_errors(*classes: Any) -> None:
    for c in classes:
        _ERRORS[c.__name__] = c


class BatchBroker:
    """Serves `PlatformBatcher.run` to the session's other server: one JSON line in ({token, call}), one out
    ({answer} or {error: {type, message, payload}}). Only callers holding the token in the announcement file
    (readable by this user only) are served."""

    def __init__(self, agent_dir: str, batcher: "PlatformBatcher", log: Callable[[str], None] = lambda _m: None):
        import socket
        self._batcher = batcher
        self._log = log
        self._token = os.urandom(16).hex()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(32)
        self.port = self._sock.getsockname()[1]
        self.path = broker_file(agent_dir)
        tmp = "{}.{}.tmp".format(self.path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"port": self.port, "token": self._token, "pid": os.getpid()}, fh)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)

    def start(self) -> "BatchBroker":
        threading.Thread(target=self._accept, daemon=True, name="batch-broker").start()
        return self

    def close(self) -> None:
        try:
            self._sock.close()
        finally:
            try:
                os.remove(self.path)
            except OSError:
                pass

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True, name="batch-broker-call").start()

    def _serve(self, conn) -> None:
        with conn:
            def send(obj) -> None:
                conn.sendall((json.dumps(obj, default=str) + "\n").encode("utf-8"))
            try:
                conn.settimeout(BROKER_HANDSHAKE_S)  # a caller that never sends its line holds nothing
                req = json.loads(conn.makefile("rb").readline().decode("utf-8") or "{}")
                conn.settimeout(None)
                if req.get("token") != self._token:
                    raise PermissionError("wrong broker token")
                send({"accepted": True})
                out = {"answer": self._batcher.run(req["call"])}
            except Exception as exc:  # noqa: BLE001 — the caller re-raises it as the same class
                out = {"error": {"type": type(exc).__name__, "message": str(exc),
                                 "payload": getattr(exc, "payload", None)}}
            try:
                send(out)
            except OSError as exc:
                self._log("batch broker: could not answer a call ({})".format(exc))


#: How long either side waits for the other's first line: a caller that reaches a port the broker no longer
#: holds (a stale announcement, the port reused by something else) falls back instead of waiting forever.
BROKER_HANDSHAKE_S = 5.0


def _read_line(conn) -> str:
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = conn.recv(65536)
        if not chunk:
            break
        buf += chunk
    return buf.decode("utf-8")


class RemoteBatcher:
    """`run(call)` through the session's broker, so this server's calls join the other server's batch; the
    local batcher when there is no broker (or it cannot be reached)."""

    def __init__(self, agent_dir: str, local: "PlatformBatcher", log: Callable[[str], None] = lambda _m: None):
        self._agent_dir = agent_dir
        self._local = local
        self._log = log

    def _broker(self) -> Optional[Dict[str, Any]]:
        try:
            with open(broker_file(self._agent_dir), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) and data.get("port") and data.get("token") else None
        except (OSError, ValueError):
            return None

    def run(self, call: Dict[str, Any]) -> Any:
        with platform_wait():
            return self._run(call)

    def _run(self, call: Dict[str, Any]) -> Any:
        import socket
        b = self._broker()
        if b is None:
            return self._local.run(call)
        try:
            conn = socket.create_connection(("127.0.0.1", int(b["port"])), timeout=2)
        except OSError as exc:
            self._log("batch broker unreachable ({}); this server batches alone".format(exc))
            return self._local.run(call)
        with conn:
            reader = conn.makefile("rb")
            try:
                conn.sendall((json.dumps({"token": b["token"], "call": call}) + "\n").encode("utf-8"))
                conn.settimeout(BROKER_HANDSHAKE_S)
                first = json.loads(reader.readline().decode("utf-8") or "{}")
            except (OSError, ValueError) as exc:
                self._log("batch broker gave no answer ({}); this server batches alone".format(exc))
                return self._local.run(call)
            if first.get("accepted") is not True:
                out = first  # refused before the call ran (a wrong token): its error below
            else:
                conn.settimeout(None)  # the call runs as long as the platform takes
                out = json.loads(reader.readline().decode("utf-8") or "{}")
        if "answer" in out:
            return out["answer"]
        err = out.get("error") or {"type": "RuntimeError", "message": "the batch broker answered nothing"}
        cls = _ERRORS.get(err.get("type"))
        if cls is None:
            raise RuntimeError("{}: {}".format(err.get("type"), err.get("message")))
        try:
            exc = cls(err.get("message"), err.get("payload")) if err.get("payload") is not None else cls(err.get("message"))
        except TypeError:
            exc = cls(err.get("message"))
        raise exc
