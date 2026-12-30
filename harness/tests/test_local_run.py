"""A local run matches the platform's (Dan 2026-12-29): the exact model, a stop
when another one answers, and a helper's length, effort and calls at once."""
from __future__ import annotations

import json
import sys

import pytest
from _local_emulation_fixtures import BIN, SLUG

sys.path.insert(0, str(BIN))
import soleon_agent_tools_mcp as shim  # noqa: E402
import soleon_local_run as lr  # noqa: E402
import soleon_message_budget as mb  # noqa: E402

PLATFORM = "us.anthropic.claude-opus-5-5"


@pytest.mark.parametrize("asked, runs_on", [
    ("opus", "claude-opus-5-5"),             # the family name never picks the version
    ("claude-opus-5-6", "claude-opus-5-5"),  # an earlier pull's version follows the platform
    ("sonnet", "sonnet"),                    # another family is the person's own choice
])
def test_the_local_model_is_the_platforms_exact_one(asked, runs_on):
    assert lr.resolve_model(asked, PLATFORM) == runs_on


def test_another_version_is_another_model():
    assert lr.wrong_models(["claude-opus-5-5[1m]", "<synthetic>"], "claude-opus-5-5") == []
    assert lr.wrong_models(["claude-opus-5-6"], "claude-opus-5-5") == ["claude-opus-5-6"]
    assert lr.wrong_models(["claude-opus-5-6"], "opus") == []


@pytest.mark.parametrize("answered, stopped", [("claude-opus-5-5", False), ("claude-opus-5-6", True)])
def test_a_run_on_another_model_is_stopped_at_its_next_tool_call(tmp_path, answered, stopped):
    (tmp_path / "pull.json").write_text(json.dumps({"slug": SLUG, "model": "claude-opus-5-5"}))
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(json.dumps({"type": "assistant", "message": {"model": answered}}) + "\n")
    expected = lr.expected_model(tmp_path, SLUG)
    assert bool(lr.wrong_models(lr.transcript_models(str(transcript)), expected)) is stopped


def test_an_earlier_answer_on_the_agents_former_model_does_not_stop_a_follow_up():
    said = lambda kind, **m: {"type": kind, "message": m}  # noqa: E731
    records = [said("user", content="make it"), said("assistant", model="claude-opus-5-5"),
               said("user", content="now bluer"), said("assistant", model="claude-opus-5-6"),
               said("user", content=[{"type": "tool_result", "content": "r"}]),
               said("assistant", model="claude-opus-5-6")]
    assert lr.models_since_the_request(records) == ["claude-opus-5-6"] * 2


@pytest.mark.parametrize("thinking, line", [
    ("Two cards fit. **Next** I need the 3.5 in offer block", "Next I need the 3.5 in offer block"),
    ("- See [their page](https://a.co/x) and https://b.co/y?k=1 first.\n", "See their page and first."),
    ("The key is AKIAABCDEFGHIJKLMNOP.", "The key is [REDACTED]."),
    ("word " * 60, ("word " * 31).strip() + "\u2026"),
    ("", None), ("...\n", None),
])
def test_the_thinking_line_is_the_platforms(thinking, line):
    assert lr.thinking_line(thinking) == line


def test_thinking_shows_only_with_the_agents_own_setting(tmp_path):
    assert not lr.shows_thinking(tmp_path)
    for value, shown in (("off", False), ("on", True)):
        (tmp_path / "config.json").write_text(json.dumps({"loop": {"liveThinking": value}}))
        assert lr.shows_thinking(tmp_path) is shown


def _helper(tmp_path, answered):
    (tmp_path / "config.json").write_text(json.dumps({"loop": {"tokenBudgetEnabled": False}}))
    seen = {}

    def popen(cmd, **opts):
        import io
        seen["cmd"], seen["env"] = cmd, opts["env"]
        result = {"type": "result", "subtype": "success", "is_error": False, "result": "done",
                  "modelUsage": {answered: {"inputTokens": 1, "outputTokens": 1}}}

        class Process:
            stdout, stderr, returncode = io.StringIO(json.dumps(result) + "\n"), io.StringIO(""), 0

            def wait(self, timeout=None):
                return 0
        return Process()
    entry = {"name": "mcp_x_read", "subagentPair": True, "localWorker": {"prompt": "p", "members": ["a"], "maxIterations": 8}}
    runner = shim.LocalWorkerRunner(slug=SLUG, tools_path=str(tmp_path / "tools.json"), server_url="https://s/mcp",
                                    model="claude-opus-5-5", effort="low", binary="claude", popen=popen)
    return runner.run(entry, "look", approved=False), seen


def test_a_helper_runs_at_the_agents_effort_without_claude_codes_own_additions(tmp_path):
    out, seen = _helper(tmp_path, "claude-opus-5-5")
    assert out["content"][0]["text"] == "done"
    assert seen["cmd"][seen["cmd"].index("--effort") + 1] == "low"
    assert {k: seen["env"].get(k) for k in lr.RUN_ENV} == lr.RUN_ENV
    assert seen["env"][lr.CAP_ENV] == "8"


def test_a_helper_answered_by_another_model_is_an_error(tmp_path):
    out, _ = _helper(tmp_path, "claude-opus-5-6")
    assert out["isError"] and "claude-opus-5-6" in out["content"][0]["text"]


def test_a_helper_closes_at_its_step_limit_as_on_the_platform(tmp_path):
    limit = lr.StepLimit(str(tmp_path / "steps"), 8)
    result = {"content": [{"type": "text", "text": "r"}]}
    limit.note(6)
    assert limit.refusal() is None and limit.close(result) == result
    limit.note(7)  # the next pass is the last: its closing note comes with these results
    assert limit.refusal() is None and limit.close(result)["content"][-1]["text"] == lr.WIND_DOWN_NOTE
    limit.note(8)
    assert limit.refusal()["isError"]


@pytest.mark.parametrize("fanout, stop", [("widest", "exhaustive"), ("narrow", "swift"), (None, "swift")])
def test_calls_at_once_follow_the_agents_own_setting(fanout, stop):
    loop = {"effort": {"default": "swift", "ceiling": "swift"}, "dimensions": {"fanout": fanout} if fanout else {}}
    assert lr.fanout_stop(loop) == stop


def test_an_app_names_the_conversation_a_run_belongs_to():
    assert lr.conversation_from_env({lr.CONVERSATION_ENV: "a" * 24}) == "a" * 24
    assert lr.conversation_from_env({lr.CONVERSATION_ENV: "../x"}) is None
