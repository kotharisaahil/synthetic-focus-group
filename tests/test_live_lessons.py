"""Problems found by reading a real run (OpenAI, 3 people, 1 topic), each with a test so it stays fixed."""

import random
import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

import sfg.cli as cli
import sfg.llm as llm_module
from sfg.config import DEFAULT_MODELS, load_study
from sfg.llm import LLM, LLMError, out_of_credit, rate_limit_wait
from sfg.metrics import compute_metrics
from sfg.mock import MockProvider
from sfg.report import report_html
from sfg.session import _pick_responders, run_study

STUDENTS = Path(__file__).resolve().parents[1] / "examples" / "first-year-students.yaml"


class RateLimitError(Exception):
    status_code = 429

    def __init__(self, message="slow down", headers=None, code=None):
        super().__init__(message)
        self.response = type("R", (), {"headers": headers or {}})()
        self.code = code


class Limited(MockProvider):
    """An account allowed 3 calls a minute, on a pretend clock that only moves when someone waits."""

    def __init__(self):
        self.now, self.accepted, self.lock = 0.0, [], threading.Lock()

    def sleep(self, seconds):
        with self.lock:
            self.now += seconds

    def complete(self, **kw):
        with self.lock:
            recent = [t for t in self.accepted if self.now - t < 60]
            if len(recent) >= 3:
                raise RateLimitError(headers={"retry-after": "20"})
            self.accepted.append(self.now)
        return super().complete(**kw)


def _quick():
    s = load_study(STUDENTS)
    return s.model_copy(update={"groups": 1, "group_size": 3, "guide": s.guide[:1]})


def test_a_slow_account_finishes_instead_of_failing():
    provider, told = Limited(), []
    llm = LLM(provider, DEFAULT_MODELS["mock"], sleep=provider.sleep)
    llm.on_slowed = lambda limit: told.append(1)
    result = run_study(_quick(), llm)
    assert result.analysis.headline and llm.slowed > 5
    assert told == [1]  # said once, not on every call
    assert result.asked_again == 0  # waiting is not a bad reply


def test_waiting_has_a_limit():
    class Never(MockProvider):
        def complete(self, **kw):
            raise RateLimitError()

    slept = []
    with pytest.raises(LLMError, match="after 4 attempts"):
        LLM(Never(), DEFAULT_MODELS["mock"], sleep=slept.append).text("participant", "s", "u")
    assert llm_module.RATE_LIMIT_PATIENCE <= sum(slept) < llm_module.RATE_LIMIT_PATIENCE * 1.2


def test_an_empty_account_is_named_at_once():
    class Broke(MockProvider):
        name = "openai"

        def complete(self, **kw):
            raise RateLimitError("You exceeded your current quota", code="insufficient_quota")

    slept = []
    with pytest.raises(LLMError, match="no API credit left"):
        LLM(Broke(), DEFAULT_MODELS["mock"], sleep=slept.append).text("participant", "s", "u")
    assert slept == []


def test_only_rate_limits_are_waited_out():
    assert rate_limit_wait(RateLimitError(headers={"retry-after": "7"})) == 7
    assert rate_limit_wait(RateLimitError(headers={"retry-after": "soon"})) == llm_module.RATE_LIMIT_WAIT
    assert rate_limit_wait(RateLimitError(headers={"retry-after": "99999"})) == 120
    assert rate_limit_wait(ConnectionError("dropped")) is None and not out_of_credit(RateLimitError())


def test_people_in_a_group_get_different_backstory_prompts():
    s = load_study(STUDENTS).model_copy(update={"groups": 3, "group_size": 12})
    s = s.model_copy(update={"guide": s.guide[:1], "ratings": []})
    llm = LLM(MockProvider(), DEFAULT_MODELS["mock"])
    run_study(s, llm)
    by_group = {}
    for c in llm.calls:
        if c.role == "backstory":
            text = c.messages[0]["content"]
            by_group.setdefault(c.meta["persona"]["group"], []).append(text.split("based on this: ")[1].split(".")[0])
    assert len(by_group) == 3 and all(len(set(a)) == 12 for a in by_group.values())


def test_nobody_in_a_small_group_is_skipped():
    result = run_study(_quick(), LLM(MockProvider(), DEFAULT_MODELS["mock"]))
    people = result.personas
    for last in people:
        got = _pick_responders(people, [], last.name, random.Random(1))
        assert len(got) == 3 and got[-1] is last  # still answers, just not twice in a row


def test_three_people_are_never_reported_as_no_issues():
    result = run_study(_quick(), LLM(MockProvider(), DEFAULT_MODELS["mock"]))
    metrics = compute_metrics(result)
    assert any(f.level == "warn" and "Only 3 participants" in f.message for f in metrics.flags)
    html = report_html(result, metrics)
    assert "no issues found" not in html and "1 topics" not in html
    assert not any("topic budget" in f.message or "Guardrails" in f.message for f in metrics.flags)
    assert result.turns[-1].text != "Thanks, everyone. Let's move on."


def test_unchanged_ratings_are_said_plainly():
    result = run_study(_quick(), LLM(MockProvider(), DEFAULT_MODELS["mock"]))
    pre = {r.persona_id: r.rating for r in result.ratings if r.phase == "pre"}
    for r in result.ratings:
        r.rating = pre[r.persona_id]
    html = report_html(result, compute_metrics(result))
    assert "No one changed their answer." in html and "+0.0" not in html


def test_quick_run_on_a_slow_account_warns_how_long_the_full_study_takes(monkeypatch, tmp_path):
    provider = Limited()
    provider.name = "openai"
    monkeypatch.setattr(cli, "make_provider", lambda name: provider)
    monkeypatch.setattr(cli.time, "monotonic", lambda: provider.now)
    real = cli.LLM
    monkeypatch.setattr(cli, "LLM", lambda *a, **k: real(*a, **{**k, "sleep": provider.sleep}))
    out = CliRunner().invoke(cli.app, ["run", str(STUDENTS), "--quick", "--yes", "--provider", "openai", "--out", str(tmp_path)])
    text = " ".join(out.output.split())
    assert out.exit_code == 0, out.output
    assert "is limiting how fast your account can go" in text and "At this pace the full study would take about" in text
