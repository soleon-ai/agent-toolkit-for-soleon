"""A pulled copy remembers whose draft it holds (`pull.json` `pulledAs`), and a save
or a refresh under another person's sign-in is refused (2026-12-11).

Drafts are per person. A second plugin copy signed in to Pluto as another
account; the client took that newer sign-in, and Flyer Builder's draft (a day
of edits) looked deleted: it was the first person's draft all along. A refresh
then would have replaced the local copy with the other person's view."""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from _local_emulation_fixtures import BIN, PLUGIN, PULL_ASSETS, SERVER_URL, SLUG, draft_envelope, make_pulled_dir

sys.path.insert(0, str(BIN))
import soleon_agent_document as doc  # noqa: E402
import soleon_draft_sync as save_hook  # noqa: E402
import soleon_mcp_client as client_mod  # noqa: E402
import soleon_pull_refresh as refresh  # noqa: E402

ALICE = "c4381448-c061-70c8-997a-585dcbd61f58"
BOB = "547834d8-b001-70c4-7797-2351a51bd880"


def _token(sub):
    seg = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return "{}.{}.sig".format(seg({"alg": "none"}), seg({"sub": sub, "username": sub}))


class Client:
    """A client signed in as `who`; records every tool call."""

    def __init__(self, who):
        self.who, self.calls = who, []

    def __call__(self, server_url):
        self.server_url = server_url
        return self

    def person(self):
        return self.who

    def call_tool(self, name, arguments):
        self.calls.append(name)
        if name == "get_agent_draft":
            return draft_envelope(True, "1726560000000")
        raise AssertionError("no call may follow a refused check: " + name)


def _materialize(root: Path, agent_dir: Path, token=None) -> dict:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(root), "USERPROFILE": str(root)}
    if token:
        env[client_mod.TOKEN_ENV_VAR] = token
    proc = subprocess.run(
        [sys.executable, str(PULL_ASSETS / "pull_agent.py"), "materialize", "--slug", SLUG, "--dir", str(agent_dir),
         "--server-url", SERVER_URL, "--model", "sonnet", "--plugin-root", str(PLUGIN),
         "--agents-dir", str(root / ".claude" / "agents")],
        capture_output=True, text=True, timeout=60, cwd=str(root), env=env)
    assert proc.returncode == 0, proc.stderr
    return json.loads((agent_dir / "pull.json").read_text(encoding="utf-8"))


def test_the_token_names_its_person_and_nothing_else_does():
    assert client_mod.token_person(_token(ALICE)) == ALICE
    for not_a_token in ("", "abc", "a.b", "a.!!!.c", _token("")):
        assert client_mod.token_person(not_a_token) is None
    assert client_mod.person_of(object()) is None  # a double that cannot say is never checked


def test_a_pull_records_who_it_was_pulled_as(tmp_path):
    pull = _materialize(tmp_path, make_pulled_dir(tmp_path), token=_token(ALICE))
    assert pull["pulledAs"] == ALICE


def test_a_pull_with_no_sign_in_records_nobody(tmp_path):
    assert _materialize(tmp_path, make_pulled_dir(tmp_path))["pulledAs"] is None


def _pulled_as(tmp_path, who) -> Path:
    agent_dir = make_pulled_dir(tmp_path)
    _materialize(tmp_path, agent_dir, token=_token(who))
    return agent_dir


def test_a_save_under_another_person_is_refused_before_anything_is_sent(tmp_path, capsys):
    agent_dir = _pulled_as(tmp_path, ALICE)
    (agent_dir / "SOUL.md").write_text("# Demo\n\nBe terse.\n", encoding="utf-8")
    bob = Client(BOB)
    payload = {"hook_event_name": "PostToolUse", "tool_name": "Write",
               "tool_input": {"file_path": str(agent_dir / "SOUL.md")}, "tool_response": {}}
    code = save_hook.main(io.StringIO(json.dumps(payload)), client_factory=bob)
    err = capsys.readouterr().err
    assert code == save_hook.EXIT_BLOCK and bob.calls == []
    assert "Saving SOUL.md was stopped" in err and ALICE[:8] in err and BOB[:8] in err
    assert "drafts are per person" in err


def test_a_refresh_under_another_person_leaves_the_local_copy_alone(tmp_path):
    agent_dir = _pulled_as(tmp_path, ALICE)
    before = (agent_dir / "SOUL.md").read_text(encoding="utf-8")
    bob = Client(BOB)
    message = refresh.check_agent(agent_dir, client_factory=bob)
    assert message and "was stopped" in message and bob.calls == []
    assert (agent_dir / "SOUL.md").read_text(encoding="utf-8") == before


def test_the_same_person_or_an_older_copy_is_not_checked():
    pull = {"slug": SLUG, "pulledAs": ALICE, "serverUrl": SERVER_URL}
    assert doc.other_person(pull, ALICE, "Saving") is None
    assert doc.other_person(pull, None, "Saving") is None              # the sign-in cannot say
    assert doc.other_person({"slug": SLUG}, BOB, "Saving") is None     # pulled before pulledAs existed
