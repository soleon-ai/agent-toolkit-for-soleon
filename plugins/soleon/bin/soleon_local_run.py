#!/usr/bin/env python3
"""What makes a LOCAL run of a pulled agent match the platform's (Dan 2026-12-29).

Four things a local run got from Claude Code, and nobody had chosen:

* **The model.** The pull stored the family name ("opus") and Claude Code
  decided which version that is. Its 2.1.354 build moved "opus" from 5.5 to 5.6,
  so 106 local flyer runs answered on another model than the platform agent's,
  and nothing said so. A pull now names the platform's exact model
  (`resolve_model`), and a run answered by another one is stopped and reported
  (`wrong_model`).
* **Text and a tool of its own** (`RUN_ENV`): an environment note about this
  computer, a page of instructions for publishing web pages, the `advisor`
  tool, and tool descriptions cut near 4,100 characters.
* **Its thinking blank** (`RUN_ARGS`, `thinking_line`): the platform asks the
  model for a summary of its thinking and, with the agent's Live thinking on,
  shows the latest sentence while it works.
* **A helper's effort and length** (`StepLimit`): on the platform a helper works
  at the agent's effort and closes at its step limit with one last answer made
  from what it has.

Stdlib only, Python 3.9-compatible, like every script the plugin ships.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------

#: The Claude families Claude Code knows by name.
FAMILIES = ("opus", "sonnet", "haiku", "fable")

_BEDROCK_CLAUDE = re.compile(r"^(?:[a-z-]+\.)?anthropic\.(claude-[a-z0-9-]+?)(?:-v\d+(?::\d+)?)?$")
_PLAIN_CLAUDE = re.compile(r"^claude-[a-z0-9-]+$")


def exact_model(platform_model: Any) -> Optional[str]:
    """The model id Claude Code takes for a platform model id
    (`us.anthropic.claude-opus-5-5` -> `claude-opus-5-5`), or None when it is
    not a Claude model of a family Claude Code runs."""
    text = str(platform_model or "").strip().lower()
    found = _BEDROCK_CLAUDE.match(text)
    model = found.group(1) if found else (text if _PLAIN_CLAUDE.match(text) else None)
    return model if model and any(f in model for f in FAMILIES) else None


def resolve_model(requested: str, platform_model: Any) -> str:
    """The model a local run uses. The platform's exact one whenever the request
    is for its family, or names an exact version (an earlier pull's: the local
    copy follows the platform when its model changes). Another FAMILY is the
    person's own choice and stays as asked."""
    requested = str(requested or "").strip()
    exact = exact_model(platform_model)
    if exact and (requested.startswith("claude-") or requested in exact.split("-")):
        return exact
    return requested


def is_exact(model: Any) -> bool:
    return isinstance(model, str) and model.startswith("claude-")


def same_model(answered: Any, expected: str) -> bool:
    """`claude-opus-5-5`, `claude-opus-5-5[1m]` and a dated
    `claude-opus-5-5-20260401` are one model; `claude-opus-5-6` is another."""
    text = str(answered or "").strip().lower()
    return re.match(re.escape(expected) + r"(?:-\d{8})?(?:\[[a-z0-9]+\])?$", text) is not None


def wrong_models(answered: Iterable[Any], expected: Any) -> List[str]:
    """The models in `answered` that are not the expected one ([] when nothing
    exact is expected: the person picked another family)."""
    if not is_exact(expected):
        return []
    real = {str(m) for m in answered if m and not str(m).startswith("<")}  # "<synthetic>": Claude Code's own text
    return sorted(m for m in real if not same_model(m, expected))


def wrong_model_message(wrong: List[str], expected: str) -> str:
    return ("this local run was answered by {} but the agent is set to {}, so nothing it made shows what the "
            "agent does on Soleon".format(" and ".join(wrong), expected))


def _json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def expected_model(agent_dir: Path, agent_type: Any = None) -> Optional[str]:
    """The exact model this run must answer on: the pull's, or for a run of a
    configured subagent (`<slug>--<id>`) that subagent's own."""
    model = _json(Path(agent_dir) / "pull.json").get("model")
    _slug, mark, sub = str(agent_type or "").partition("--")
    if mark:
        spec = (_json(Path(agent_dir) / "delegates.json").get("delegates") or {}).get(sub)
        model = (spec or {}).get("model") or model
    return model if is_exact(model) else None


def is_message(rec: Any) -> bool:
    """A transcript line that is a message of the conversation. Claude Code also keeps copies of what it sent
    (`api-request-blob`, each with a `message` of its own): read as messages, every step of a run counted twice."""
    return (isinstance(rec, dict) and isinstance(rec.get("message"), dict)
            and rec.get("type", rec["message"].get("role")) in ("user", "assistant"))


def models_since_the_request(records: Iterable[Any]) -> List[str]:
    """The model of each answer since the newest request in a run's transcript
    records. A continued conversation keeps its earlier answers, and those may
    rightly be another model's: the agent's model was changed in between."""
    out: List[str] = []
    for rec in records:
        message = rec.get("message") if isinstance(rec, dict) else None
        if not isinstance(message, dict) or rec.get("isMeta"):  # a held reply's note is not a request
            continue
        if rec.get("type") == "assistant" and message.get("model"):
            out.append(str(message["model"]))
        elif rec.get("type") == "user":
            content = message.get("content")
            if isinstance(content, str) or not any(
                    isinstance(p, dict) and p.get("type") == "tool_result" for p in content or []):
                out = []
    return out


def transcript_models(path: Optional[str], tail_bytes: int = 262_144) -> List[str]:
    """`models_since_the_request` of a transcript file (its last part only: this
    runs before a tool call)."""
    if not path or not os.path.isfile(path):
        return []
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(max(0, size - tail_bytes))
        lines = fh.read().split(b"\n")
    records = []
    for line in lines:
        if b'"assistant"' not in line and b'"user"' not in line:
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            continue  # the first line of the part is cut, or a line is still being written
    return models_since_the_request(records)


# ---------------------------------------------------------------------------
# Claude Code's own additions
# ---------------------------------------------------------------------------

#: Read by the Claude Code process a run is started in, so an app that drives a
#: local run (Flyer Studio) and every helper started here pass it; a session a
#: person opened keeps its own environment.
RUN_ENV = {
    "CLAUDE_CODE_DISABLE_ENVIRONMENT_INFO": "1",
    "CLAUDE_CODE_DISABLE_ARTIFACT": "1",
    "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
    "CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH": "100000",
    "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
    # The platform's containers run in UTC. Claude Code tells the agent the date on this computer's clock, which
    # in the evening was the day before the one in the message's own "Sent at:" line.
    "TZ": "UTC",
}

#: The options an app starts the run's Claude Code with, beside `RUN_ENV`: the platform asks for the thinking
#: `summarized` (Claude Code: blank), and with `--output-format stream-json` the agent's own blocks arrive as they
#: are finished, its thinking among them (`thinking_line`).
RUN_ARGS = ("--thinking-display", "summarized", "--forward-subagent-text")

#: The platform conversation a run belongs to, when an app names it: on Soleon
#: each new design (thread) is its own conversation.
CONVERSATION_ENV = "SOLEON_CONVERSATION"


def conversation_from_env(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    value = str((os.environ if env is None else env).get(CONVERSATION_ENV) or "").strip()
    return value if re.match(r"^[0-9a-f]{24}$", value) else None


#: The end user an app's run serves, as `user` is on an API request: on Soleon each end user has an empty
#: workspace of its own. Every local run of a person's agents shared ONE, so a flyer run started among the files
#: of 200 earlier flyers (Dan 2026-12-29). Named here, the run works in that end user's own folder on Soleon.
USER_ENV = "SOLEON_USER"


def user_from_env(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    return str((os.environ if env is None else env).get(USER_ENV) or "").strip() or None


def user_argument(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """`{"user": ...}` for a platform call of this run, or {}: the person's own draft folder."""
    user = user_from_env(env)
    return {"user": user} if user else {}


# ---------------------------------------------------------------------------
# live thinking (agent-infra containers/shared/thinking_line.py: copy the rules together)
# ---------------------------------------------------------------------------

THINKING_MAX = 160
_SENTENCE_END = re.compile("[.!?]+[\"'\u2019\u201d)\\]]*(?=\\s)|\n")
_MARKUP = re.compile(r"[*_`#]+")
_BULLET = re.compile("^\\s*(?:[-\u2022]|\\d+[.)])\\s+")
#: payload_scrub._PATTERNS and progress_state.clean_message: no secret, link or mention in the line.
_SECRETS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.S),
    re.compile(r"(?i)\bauthorization\s*:\s*bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}"),
    re.compile(r"\bxox[bp]-[A-Za-z0-9-]+"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{13,}\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}\b"),
)
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_ANGLE = re.compile(r"<[@!#][^>]*>|<[^>|\s]+\|([^>]*)>")
_DROPPED = re.compile(r"(?:https?://|www\.)\S+|@(?:channel|here|everyone)\b|"
                      r"\[(?:ATTACHMENT|SCREENSHOT|NAVIGATE|REACTION)[^\]]*\]?", re.I)


def shows_thinking(agent_dir: Path) -> bool:
    """The agent's Live thinking setting (`loop.liveThinking`: exactly "on")."""
    loop = _json(Path(agent_dir) / "config.json").get("loop")
    return isinstance(loop, dict) and loop.get("liveThinking") == "on"


def _redacted(text: str) -> str:
    for pattern in _SECRETS:
        text = pattern.sub("[REDACTED]", text)
    return text


def thinking_line(thinking: Any) -> Optional[str]:
    """The line a person sees for a piece of the agent's thinking summary: its latest complete sentence as one
    plain line, or None. Claude Code hands a sub-agent's thinking over when that block is finished, so the end
    of the text ends a sentence here."""
    text = _redacted(str(thinking or "").strip()) + "\n"
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    for start, end in reversed(list(zip([0] + ends[:-1], ends))):
        piece = " ".join(_MARKUP.sub("", _BULLET.sub("", text[start:end])).split())
        if not any(ch.isalnum() for ch in piece):
            continue
        piece = _ANGLE.sub(lambda m: m.group(1) or "", _MD_LINK.sub(lambda m: m.group(1), _redacted(piece)))
        piece = " ".join(_DROPPED.sub("", piece).split())
        if len(piece) > THINKING_MAX:
            cut = piece[:THINKING_MAX - 1]
            space = cut.rfind(" ")
            piece = (cut[:space] if space >= THINKING_MAX // 2 else cut).rstrip(" ,;:-") + "\u2026"
        return piece if any(ch.isalnum() for ch in piece) else None
    return None


# ---------------------------------------------------------------------------
# a helper's length
# ---------------------------------------------------------------------------

#: maverick `worker._default_worker_scope` and `delegation._iteration_cap`:
#: min(15, shared/effort.py `_WORKER_ITER_CAP[_VERIFICATION_ON_LEVEL]`) = 8 at every effort.
HELPER_STEP_CAP = 8
#: maverick loop.SUBTASK_ITERATION_WIND_DOWN_NOTE, word for word.
WIND_DOWN_NOTE = (
    "You have reached your step budget. Give your best final "
    "answer NOW using everything you have already gathered — a "
    "concise, useful synthesis. Do not call any tools."
)
STEPS_ENV = "SOLEON_HELPER_STEPS"
CAP_ENV = "SOLEON_HELPER_STEP_CAP"


class StepLimit:
    """A helper's step limit, kept by its tool servers. The runner writes how
    many model calls the helper has made to `path`; on the platform the LAST of
    `cap` passes offers no tools and carries the closing note, so here the note
    comes with the results of the pass before it, and a call made in the last
    pass all the same is refused with the same words."""

    def __init__(self, path: str, cap: int):
        self.path, self.cap = path, cap

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> Optional["StepLimit"]:
        env = os.environ if env is None else env
        path, cap = env.get(STEPS_ENV), env.get(CAP_ENV)
        return cls(path, int(cap)) if path and str(cap or "").isdigit() and int(cap) > 1 else None

    def env(self) -> Dict[str, str]:
        return {STEPS_ENV: self.path, CAP_ENV: str(self.cap)}

    def note(self, steps: int) -> None:
        try:
            with open(self.path, "w", encoding="ascii") as fh:
                fh.write(str(steps))
        except OSError:
            pass  # --max-turns still ends the helper

    def steps(self) -> int:
        try:
            with open(self.path, "r", encoding="ascii") as fh:
                return int(fh.read().strip() or 0)
        except (OSError, ValueError):
            return 0

    def refusal(self) -> Optional[Dict[str, Any]]:
        if self.steps() < self.cap:
            return None
        return {"content": [{"type": "text", "text": WIND_DOWN_NOTE}], "isError": True}

    def close(self, result: Any) -> Any:
        """`result` (an MCP tool result) with the closing note after it, once
        the next pass is the last."""
        if self.steps() < self.cap - 1 or not isinstance(result, dict) or not isinstance(result.get("content"), list):
            return result
        return dict(result, content=list(result["content"]) + [{"type": "text", "text": WIND_DOWN_NOTE}])


# ---------------------------------------------------------------------------
# calls at once
# ---------------------------------------------------------------------------

STOPS = ("swift", "balanced", "thorough", "exhaustive")
#: shared/loop_contract.py PIN_SYNONYMS["fanout"].
FANOUT_PINS = {"narrow": "swift", "normal": "balanced", "wide": "thorough", "widest": "exhaustive"}


def fanout_stop(loop: Any) -> str:
    """The stop the agent's fan-out sits at when a turn starts: its own
    `dimensions.fanout` when that is set (a range starts at its low end), else
    the effort's default (shared/effort.py `_resolved_level`, escalation 0)."""
    loop = loop if isinstance(loop, dict) else {}
    effort = loop.get("effort") if isinstance(loop.get("effort"), dict) else {}
    level = effort.get("default") if effort.get("default") in STOPS else "balanced"
    ceiling = effort.get("ceiling") if effort.get("ceiling") in STOPS else None
    if ceiling and STOPS.index(level) > STOPS.index(ceiling):
        level = ceiling

    def pin(raw: Any) -> Optional[str]:
        value = FANOUT_PINS.get(raw.strip().lower(), raw.strip().lower()) if isinstance(raw, str) else None
        return value if value in STOPS else None

    dims = loop.get("dimensions") if isinstance(loop.get("dimensions"), dict) else {}
    raw = dims.get("fanout")
    return ((pin(raw.get("default")) or pin(raw.get("ceiling"))) if isinstance(raw, dict) else pin(raw)) or level
