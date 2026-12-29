"""Any topic, any audience: studies with no product, no ratings, and people described in plain words."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import sfg.cli as cli
from sfg.config import DEFAULT_MODELS, load_study
from sfg.interview import Interview, load_run
from sfg.llm import LLM
from sfg.metrics import compute_metrics
from sfg.mock import MockProvider
from sfg.report import report_html, report_md, rewrite_report
from sfg.review import ai_review, audience_brief, quick_notes
from sfg.session import run_study
from sfg.starter import Answers, parse_people, study_yaml, write_study

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
runner = CliRunner()


def _llm():
    return LLM(MockProvider(), DEFAULT_MODELS["mock"])


@pytest.fixture
def students():
    s = load_study(EXAMPLES / "first-year-students.yaml")
    return s.model_copy(update={"groups": 1, "group_size": 4, "guide": s.guide[:2]})


# -- nothing to react to -----------------------------------------------------------


def test_a_study_without_a_concept_never_mentions_one(students):
    llm = _llm()
    result = run_study(students, llm)
    for c in llm.calls:
        sent = c.system + " ".join(m["content"] for m in c.messages)
        assert "None" not in sent and "reacting to:" not in sent and "product category" not in sent
    assert all(students.topic in c.system for c in llm.calls if c.role in ("participant", "moderator"))
    html = report_html(result, compute_metrics(result))
    assert "What the group talked about" in html and "read the description" not in html


def test_a_study_without_ratings_runs_end_to_end(students, tmp_path):
    study = students.model_copy(update={"ratings": []})
    llm = _llm()
    result = run_study(study, llm)
    assert not any(c.role == "rating" for c in llm.calls)
    metrics = compute_metrics(result)
    for text in (report_html(result, metrics), report_md(result, metrics)):
        assert "Ratings before and after" not in text and "private ratings" not in text
    rewrite_report(result, metrics, tmp_path)
    back = load_run(tmp_path)
    assert "no private cards" in Interview(back, back.personas[0], llm).system


def test_replies_that_had_to_be_asked_again_are_reported(students):
    class Clumsy(MockProvider):
        def complete(self, **kw):
            if kw["meta"]["role"] == "rating" and kw["meta"]["attempt"] == 0 and kw["meta"]["persona"]["id"] == "G1-P1":
                return "I'd rather not say"
            return super().complete(**kw)

    result = run_study(students, LLM(Clumsy(), DEFAULT_MODELS["mock"]))
    assert result.asked_again == 2  # one card before, one after
    assert any(f.check == "replies" and "2 replies were" in f.message for f in compute_metrics(result).flags)


# -- starting a study ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("nurses 60, doctors 40", {"nurses": 60, "doctors": 40}),
        ("nurses: 3; ward managers: 1", {"nurses": 75, "ward managers": 25}),
        ("parents, teachers, students", {"parents": 33.4, "teachers": 33.3, "students": 33.3}),
        ("over 65 50%, under 65 50%", {"over 65": 50, "under 65": 50}),
    ],
)
def test_people_can_be_described_in_plain_words(text, expected):
    got = parse_people(text)
    assert got == pytest.approx(expected) and sum(got.values()) == pytest.approx(100)


@pytest.mark.parametrize("text", ["", "nurses 60, doctors", "nurses 0, doctors 0"])
def test_unclear_people_are_questioned(text):
    with pytest.raises(ValueError):
        parse_people(text)


AWKWARD = 'What\'s "fair": a # tricky\nquestion, isn\'t it? {ñ}'


@pytest.mark.parametrize("stimulus", [None, AWKWARD])
@pytest.mark.parametrize("questions", [[], [AWKWARD, "How did it go?"]])
@pytest.mark.parametrize("who", ["people", "us-adults", "own"])
def test_every_kind_of_starter_runs(tmp_path, stimulus, questions, who):
    a = Answers(objective=AWKWARD, topic="shift work: nights & weekends", stimulus=stimulus, questions=questions)
    if who == "people":
        a.people = {'nurses "on call"': 60, "yes": 40}
    elif who == "us-adults":
        a.panel_file = "us-adults"
    else:
        own = tmp_path / "my list.csv"
        own.write_text("id,Job Title,town,notes\n" + "".join(f"{i},{'nurse' if i % 2 else 'porter'},{'A' if i % 3 else 'B'},note {i}\n" for i in range(20)))
        a.panel_file = str(own)
    path = tmp_path / "s.yaml"
    write_study(a, path)
    s = load_study(path)
    assert s.objective == " ".join(AWKWARD.split()) and (s.stimulus is None) == (stimulus is None)
    if who == "own":
        assert [d.display for d in s.population] == ["Job Title", "town", "openness to change"]  # not the notes
    out = runner.invoke(cli.app, ["run", str(path), "--mock", "--quick", "--out", str(tmp_path / "runs")])
    assert out.exit_code == 0, out.output


def test_new_asks_checks_and_never_overwrites(tmp_path):
    path = tmp_path / "study.yaml"
    typed = "\nWhy do nurses leave?\nworking nights\n\n7\n1\nnurses 60, doctors\nnurses 60, doctors 40\nWhat was your last night shift like?\n\n"
    out = runner.invoke(cli.app, ["new", str(path)], input=typed)
    assert out.exit_code == 0, out.output
    assert "This one is needed" in out.output and "Give a share for every kind" in out.output
    s = load_study(path)
    assert s.stimulus is None and [t.question for t in s.guide] == ["What was your last night shift like?"]
    assert s.population[0].options == {"nurses": 60, "doctors": 40}
    before = path.read_text()
    assert runner.invoke(cli.app, ["new", str(path)]).exit_code == 1 and path.read_text() == before


# -- checking a study ------------------------------------------------------------------


def _worded(study, question, rating=None):
    s = study.model_copy(deep=True)
    s.guide[0].question = question
    if rating:
        s.ratings[0].question = rating
    return [n.problem for n in quick_notes(s)]


def test_quick_notes_catch_common_mistakes(students):
    assert "yes or no" in _worded(students, "Did you enjoy your first week?")[0]
    assert "hints at the answer" in _worded(students, "What made your amazing first week so special?")[0]
    assert "more than one question" in _worded(students, "How was it? What would you change?")[0]
    assert "take in" in _worded(students, "What " + "very " * 40 + "long thing?")[0]
    assert "quick and affordable" in _worded(students, "How was it?", "How quick and affordable is it?")[0]


def test_quick_notes_leave_good_questions_and_other_languages_alone(students):
    assert _worded(students, "It costs more now. How does that land?") == []
    assert quick_notes(students.model_copy(update={"language": "Spanish"})) == []
    for f in EXAMPLES.glob("*.yaml"):
        assert quick_notes(load_study(f)) == [], f.name


def test_ai_review_sees_what_is_known_and_what_is_assumed():
    s = load_study(EXAMPLES / "city-bus-fares.yaml")
    brief = audience_brief(s)
    assert "household income: from the panel (income) [known about each person]" in brief
    assert "how they usually get around" in brief and "[assumed by the researcher]" in brief
    llm = _llm()
    assert ai_review(s, llm).issues
    assert s.objective in llm.calls[0].messages[0]["content"] and brief in llm.calls[0].messages[0]["content"]


def test_check_shows_the_people_who_will_actually_take_part(tmp_path):
    f = str(EXAMPLES / "first-year-students.yaml")
    out = runner.invoke(cli.app, ["check", f, "--review", "--provider", "mock"])
    assert out.exit_code == 0 and "AI review" in out.output, out.output
    assert "$" in runner.invoke(cli.app, ["check", f]).output
    runner.invoke(cli.app, ["run", f, "--mock", "--out", str(tmp_path)])
    for p in load_run(next(tmp_path.iterdir())).personas:
        assert f"{p.name}:" in out.output


# -- nothing is spent without a yes ----------------------------------------------------


@pytest.fixture
def paid(monkeypatch):
    """A provider that counts calls and would cost money."""

    class Paid(MockProvider):
        name = "anthropic"
        calls = 0

        def complete(self, **kw):
            type(self).calls += 1
            return super().complete(**kw)

    monkeypatch.setattr(cli, "make_provider", lambda name: Paid())
    return Paid


ARGS = ["run", str(EXAMPLES / "first-year-students.yaml"), "--quick"]


@pytest.mark.parametrize("typed, code", [("no\n", 0), ("\n", 0), ("what?\n", 0), ("", 1)])
def test_anything_but_yes_spends_nothing(paid, tmp_path, typed, code):
    out = runner.invoke(cli.app, [*ARGS, "--out", str(tmp_path)], input=typed)
    assert out.exit_code == code and paid.calls == 0 and "Nothing was run" in out.output
    assert "Cost: roughly $" in out.output and not list(tmp_path.iterdir())


def test_yes_runs_the_people_on_screen_and_again_changes_them(paid, tmp_path):
    out = runner.invoke(cli.app, [*ARGS, "--out", str(tmp_path)], input="again\nyes\n")
    assert out.exit_code == 0 and paid.calls > 0, out.output
    first, second = out.output.split("who's in the room")[1:3]
    result = load_run(next(tmp_path.iterdir()))
    assert result.study.seed == 12
    assert all(f"{p.name}:" in second for p in result.personas) and not all(f"{p.name}:" in first for p in result.personas)


def test_scripts_can_skip_the_question(paid, tmp_path):
    out = runner.invoke(cli.app, [*ARGS, "--yes", "--out", str(tmp_path)])
    assert out.exit_code == 0 and paid.calls > 0


def test_starter_text_is_readable():
    text = study_yaml(Answers(objective="Why?", topic="night shifts", people={"nurses": 100}))
    assert text.startswith("# What you want to learn") and "Add more traits the same way" in text
