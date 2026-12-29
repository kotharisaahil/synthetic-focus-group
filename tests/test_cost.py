from pathlib import Path

import pytest

from sfg.config import DEFAULT_MODELS, load_study
from sfg.cost import actual_cost, estimate, price_of

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "oat-milk-concept.yaml"

# Token counts recorded in docs/sample-report.html, from a live run of the example.
LIVE = {
    "claude-haiku-4-5-20251001": {"input": 483_838, "output": 15_308},
    "claude-sonnet-5": {"input": 126_790, "output": 13_851},
}


@pytest.fixture
def before_evidence_check(monkeypatch):
    """These runs were recorded before each theme's evidence got its own check."""
    monkeypatch.setattr("sfg.agents.check_evidence", lambda study, llm, analysis: analysis)


def test_estimate_is_close_to_a_recorded_live_run(before_evidence_check):
    e = estimate(load_study(EXAMPLE), "anthropic")
    assert e.dollars == pytest.approx(actual_cost(LIVE), rel=0.25)
    for model, used in LIVE.items():
        assert e.tokens[model]["input"] == pytest.approx(used["input"], rel=0.25)


def test_estimate_is_close_to_a_recorded_openai_run(before_evidence_check):
    """--quick on the students example, December 27, 2026: 3 people, 1 topic."""
    used = {"gpt-6.1-terra": {"input": 12_003, "output": 1_060}, "gpt-6.2-sol": {"input": 3_382, "output": 1_231}}
    s = load_study(EXAMPLE.with_name("first-year-students.yaml"))
    topic = s.guide[0].model_copy(update={"max_turns": 4})
    e = estimate(s.model_copy(update={"groups": 1, "group_size": 3, "guide": [topic]}), "openai")
    assert e.dollars * 0.7 <= actual_cost(used) <= e.dollars * 1.5  # inside the range people are shown


def test_every_default_model_has_a_price():
    for provider in ("anthropic", "openai"):
        assert all(price_of(m) for m in DEFAULT_MODELS[provider].values())


def test_longest_model_name_wins_and_unknown_models_have_no_price():
    assert price_of("claude-opus-5-6") != price_of("claude-opus-5")
    assert price_of("someone-elses-model") is None
    assert actual_cost({"someone-elses-model": {"input": 1, "output": 1}}) is None


def test_unknown_price_is_said_not_guessed():
    s = load_study(EXAMPLE)
    s.models.participant = "my-own-model"
    text = estimate(s, "anthropic").text()
    assert "$" not in text and "my-own-model" in text


def test_cost_grows_with_the_study():
    s = load_study(EXAMPLE)
    small, big = (estimate(s.model_copy(update={"groups": g}), "anthropic").dollars for g in (1, 10))
    assert 7 < big / small < 11
