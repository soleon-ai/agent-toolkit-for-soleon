"""A sleeping Soleon environment (ENV_ASLEEP / ENV_WAKING) is waited for, never failed on (2026-12-12).

bin/soleon_mcp_client.py: every caller (the agent's tool servers, soleon_call.py, the pull's reads, the
hooks) waits and asks again, honouring the answer's retry_after_seconds (15 s when it names none), for up
to WAKE_TOTAL_S in all, with one line per wait. A fake opener stands in for the server; no network."""
from __future__ import annotations

import io
import json
import sys
import urllib.error

import pytest

from _local_emulation_fixtures import BIN

sys.path.insert(0, str(BIN))
import soleon_call  # noqa: E402
import soleon_mcp_client as client_mod  # noqa: E402

URL = "https://mcp-pluto.soleon.ai/mcp"


class _Resp(io.BytesIO):
    headers = {"Content-Type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _rpc_ok(payload, is_error=False):
    return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps(payload)}],
                                                  "isError": is_error}}


def _http_error(code, body, headers=None):
    return urllib.error.HTTPError(URL, code, "err", headers or {}, io.BytesIO(json.dumps(body).encode()))


class Opener:
    """Answers each POST from a script: a dict (a JSON-RPC body) or an exception to raise."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def __call__(self, req, timeout=None):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Resp(json.dumps(answer).encode())


def _client(opener, **kw):
    waits, said = [], []
    client = client_mod.SoleonMcpClient(URL, token_override="t", sleep=waits.append, opener=opener,
                                        on_waking=lambda *a: said.append(a), **kw)
    return client, waits, said


ASLEEP = {"error": "This environment is asleep.", "code": "ENV_ASLEEP", "retry_after_seconds": 20}


def test_a_structured_503_is_waited_for_with_its_own_retry_after():
    opener = Opener(_http_error(503, ASLEEP), _http_error(503, {"code": "ENV_WAKING", "retry_after_seconds": 10}),
                    _rpc_ok({"ok": True}))
    client, waits, said = _client(opener)
    assert client.call_tool("get_agent", {"slug": "x"}) == {"ok": True}
    assert waits == [20.0, 10.0] and opener.calls == 3
    assert [(s[1], s[2], s[3]) for s in said] == [("ENV_ASLEEP", 20.0, 0.0), ("ENV_WAKING", 10.0, 20.0)]


def test_todays_generic_answer_with_the_code_in_its_detail_waits_the_default():
    """The MCP server relays the install's `503 {"code": "ENV_ASLEEP"}` as an error envelope today."""
    relayed = {"error": "upstream_error", "status": 503,
               "detail": 'HTTP 503: {"error": "This environment is asleep.", "code": "ENV_ASLEEP"}'}
    opener = Opener(_rpc_ok(relayed), _rpc_ok(relayed, is_error=True), _rpc_ok({"agents": []}))
    client, waits, said = _client(opener)
    assert client.call_tool("list_agents", {}) == {"agents": []}
    assert waits == [client_mod.WAKE_WAIT_DEFAULT_S] * 2 and len(said) == 2


def test_the_wait_stops_after_the_total_and_the_last_answer_stands():
    opener = Opener(*[_http_error(503, ASLEEP) for _ in range(40)])
    client, waits, _said = _client(opener, wake_total_s=50)
    with pytest.raises(client_mod.TransportError):
        client.call_tool("get_agent", {})
    assert waits == [20.0, 20.0, 10.0] and sum(waits) == 50


def test_a_platform_error_envelope_comes_back_after_the_total():
    opener = Opener(*[_rpc_ok({"error": "x", "detail": "ENV_WAKING"})] * 10)
    client, waits, _said = _client(opener, wake_total_s=30)
    assert client.call_tool("get_agent", {}) == {"error": "x", "detail": "ENV_WAKING"}
    assert sum(waits) == 30


def test_a_finished_result_that_mentions_the_code_is_never_retried():
    """A tool's own result can say anything (a file that names ENV_ASLEEP): only the server's error is a wait."""
    done = {"state": "done", "result": "docs: the website answers ENV_ASLEEP while asleep"}
    opener = Opener(_rpc_ok(done))
    client, waits, _said = _client(opener)
    assert client.call_tool("call_agent_tool", {}) == done and waits == [] and opener.calls == 1


def test_other_errors_are_not_waited_for():
    client, waits, _said = _client(Opener(_http_error(502, {"error": "bad gateway"})))
    with pytest.raises(client_mod.TransportError):
        client.call_tool("get_agent", {})
    assert waits == []


def test_a_retry_after_header_counts_when_the_body_names_none():
    opener = Opener(_http_error(503, {"code": "ENV_ASLEEP"}, {"Retry-After": "7"}), _rpc_ok({"ok": 1}))
    client, waits, _said = _client(opener)
    assert client.call_tool("get_agent", {}) == {"ok": 1} and waits == [7.0]


def test_a_huge_retry_after_is_waited_in_steps():
    opener = Opener(_http_error(503, {"code": "ENV_ASLEEP", "retry_after_seconds": 900}), _rpc_ok({"ok": 1}))
    client, waits, _said = _client(opener)
    client.call_tool("get_agent", {})
    assert waits == [client_mod.WAKE_WAIT_MAX_S]


def test_tools_list_waits_too():
    tools = {"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "get_agent"}]}}
    opener = Opener(_http_error(503, ASLEEP), tools)
    client, waits, _said = _client(opener)
    assert client.list_tools() == [{"name": "get_agent"}] and waits == [20.0]


def test_soleon_call_list_goes_through_the_waiting_client(capsys):
    tools = {"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "get_agent"}, {"name": "list_agents"}]}}
    opener = Opener(_http_error(503, ASLEEP), tools)
    waits = []

    def factory(url, credentials_path=None):
        return client_mod.SoleonMcpClient(url, token_override="t", sleep=waits.append, opener=opener)

    assert soleon_call.main(["--list", "--server-url", URL], client_factory=factory) == 0
    out = capsys.readouterr()
    assert out.out.split() == ["get_agent", "list_agents"] and waits == [20.0]
    # One line per wait, where the person running it sees it.
    assert "mcp-pluto.soleon.ai is asleep; waking it" in out.err and "trying again in 20 s" in out.err


@pytest.mark.parametrize("value, want", [
    ({"code": "ENV_ASLEEP"}, ("ENV_ASLEEP", 15.0)),
    ({"error": {"code": "ENV_WAKING", "retryAfterSeconds": "30"}}, ("ENV_WAKING", 30.0)),
    ('{"code": "ENV_WAKING", "retry_after_seconds": 0.2}', ("ENV_WAKING", 1.0)),
    ("Soleon MCP error: ENV_ASLEEP", ("ENV_ASLEEP", 15.0)),
    ({"error": "not_found"}, None),
    ("", None),
])
def test_sleeping_env_reads_the_code_and_the_wait(value, want):
    assert client_mod.sleeping_env(value) == want
