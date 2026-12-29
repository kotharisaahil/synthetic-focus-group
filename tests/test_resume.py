"""A run cut short by sleep, a dropped connection, or Ctrl+C can be carried on without paying twice."""

import json
import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sfg import cli, llm as llm_module
from sfg.config import DEFAULT_MODELS
from sfg.llm import LLM, LLMError
from sfg.mock import MockProvider

STUDENTS = str(Path(__file__).resolve().parents[1] / "examples" / "first-year-students.yaml")
runner = CliRunner()


class Counting(MockProvider):
    """The mock, optionally refusing every call after the first few."""

    def __init__(self, limit=None):
        self.n, self.limit, self._count = 0, limit, threading.Lock()

    def complete(self, **kw):
        with self._count:
            if self.limit is not None and self.n >= self.limit:
                class AuthenticationError(Exception):
                    pass

                raise AuthenticationError("stopped here")
            self.n += 1
        return super().complete(**kw)


def _run(monkeypatch, provider, *args):
    monkeypatch.setattr(cli, "make_provider", lambda name: provider)
    return runner.invoke(cli.app, list(args))


def _story(folder):
    data = json.loads(next(Path(folder).glob("*/data.json")).read_text())
    return {k: data[k] for k in ("personas", "turns", "ratings", "analysis", "usage")}


@pytest.mark.parametrize("stop_at", [3, 20, 60, 120])
def test_resumed_run_ends_up_identical_and_repeats_nothing(tmp_path, monkeypatch, stop_at):
    whole = Counting()
    assert _run(monkeypatch, whole, "run", STUDENTS, "--mock", "--out", str(tmp_path / "whole")).exit_code == 0
    out = _run(monkeypatch, Counting(stop_at), "run", STUDENTS, "--mock", "--out", str(tmp_path / "cut"))
    assert out.exit_code == 1 and "sfg resume" in out.output
    failed = next((tmp_path / "cut").glob("*-failed"))
    assert "stopped here" in (failed / "error.txt").read_text()

    rest = Counting()
    out = _run(monkeypatch, rest, "resume", "--out", str(tmp_path / "cut"))
    assert out.exit_code == 0, out.output
    assert f"Carrying on after {stop_at} calls" in out.output and "were kept from before" in out.output
    assert rest.n == whole.n - stop_at  # nothing paid for twice
    assert _story(tmp_path / "cut") == _story(tmp_path / "whole")
    folder = next((tmp_path / "cut").iterdir())
    assert not folder.name.endswith("-failed") and not (folder / "error.txt").exists()
    assert len((folder / "calls.jsonl").read_text().splitlines()) == whole.n
    assert "no interrupted run" in _run(monkeypatch, rest, "resume", "--out", str(tmp_path / "cut")).output


def test_a_run_can_be_interrupted_twice_and_killed_mid_line(tmp_path, monkeypatch):
    _run(monkeypatch, Counting(30), "run", STUDENTS, "--mock", "--out", str(tmp_path))
    log = next(tmp_path.glob("*/calls.jsonl"))
    log.write_text(log.read_text() + '{"role": "participant", "mod')  # power went out while writing
    assert _run(monkeypatch, Counting(30), "resume", "--out", str(tmp_path)).exit_code == 1
    log = next(tmp_path.glob("*/calls.jsonl"))
    assert len([json.loads(x) for x in log.read_text().splitlines()]) == 60
    assert _run(monkeypatch, Counting(), "resume", str(log.parent)).exit_code == 0


def test_the_overridden_study_is_what_gets_resumed(tmp_path, monkeypatch):
    _run(monkeypatch, Counting(5), "run", STUDENTS, "--mock", "--groups", "1", "--size", "4", "--seed", "99", "--out", str(tmp_path))
    assert _run(monkeypatch, Counting(), "resume", "--out", str(tmp_path)).exit_code == 0
    study = json.loads(next(tmp_path.glob("*/data.json")).read_text())["study"]
    assert (study["groups"], study["group_size"], study["seed"]) == (1, 4, 99)


def test_older_failed_runs_say_they_cannot_be_resumed(tmp_path, monkeypatch):
    old = tmp_path / "x-20260101-000000-failed"
    old.mkdir()
    (old / "calls.jsonl").write_text("")
    out = _run(monkeypatch, Counting(), "resume", str(old))
    assert out.exit_code == 1 and "can't be resumed" in out.output


class Flaky:
    name = "openai"

    def __init__(self, error, times):
        self.error, self.times = error, times

    def complete(self, **kw):
        if self.times:
            self.times -= 1
            raise self.error
        return "hello", {}


def _llm(provider, slept):
    return LLM(provider, DEFAULT_MODELS["mock"], sleep=slept.append)


def test_a_dropped_connection_is_waited_out_but_not_forever():
    slept, told = [], []
    llm = _llm(Flaky(ConnectionError("no route"), 20), slept)
    llm.on_offline = lambda: told.append(1)
    assert llm.text("participant", "s", "u") == "hello" and told == [1] and sum(slept) == 20 * llm_module.OFFLINE_WAIT
    with pytest.raises(LLMError):
        _llm(Flaky(ConnectionError("no route"), 10_000), []).text("participant", "s", "u")


def test_limits_are_reported_in_the_providers_words_and_daily_ones_stop_the_run():
    class RateLimitError(Exception):
        status_code = 429

    said, slept = [], []
    llm = _llm(Flaky(RateLimitError("Rate limit reached for gpt-x in organization org-1 on requests per min (RPM): Limit 3, Used 3, Requested 1."), 1), slept)
    llm.on_slowed = said.append
    assert llm.text("participant", "s", "u") == "hello" and said == ["requests per min (RPM): 3"]
    with pytest.raises(LLMError, match="limit for the day .requests per day .RPD.: 200"):
        _llm(Flaky(RateLimitError("Rate limit reached for gpt-x on requests per day (RPD): Limit 200, Used 200, Requested 1."), 9), slept).text("participant", "s", "u")
