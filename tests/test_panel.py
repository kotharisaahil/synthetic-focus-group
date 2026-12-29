"""Recruiting from a panel: real rows, filters, clear failures, and the Twin-2K-500 importer."""

import csv
import random
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import sfg.cli as cli
from sfg.agents import ParticipantAgent
from sfg.config import DEFAULT_MODELS, Study, load_study
from sfg.interview import Interview, load_run
from sfg.llm import LLM
from sfg.metrics import compute_metrics
from sfg.mock import MockProvider
from sfg.panel import PanelError, category_order, load_panel, read_panel_file
from sfg.report import panel_text, report_html, rewrite_report
from sfg.sampling import MALE_NAMES, NEUTRAL_NAMES, draw_people
from sfg.session import run_study
from sfg.twins import CHOICES, COLUMNS, Catalog, build_rows, write_panel

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "city-bus-fares.yaml"
runner = CliRunner()


@pytest.fixture
def panel_study():
    return load_study(EXAMPLE)


def _with_panel(study, **changes):
    data = study.model_dump()
    data["panel"].update(changes)
    return Study.model_validate(data)


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


# -- recruiting ----------------------------------------------------------------


def test_participants_are_whole_people_not_mixed_traits(panel_study):
    by_id = {r["id"]: r for r in read_panel_file(panel_study.panel.file).rows}
    people = draw_people(panel_study, 40, random.Random(1))
    assert len({p.panel_id for p in people}) == 40  # nobody is recruited twice
    for p in people:
        row = by_id[p.panel_id]
        assert (p.attributes["age"], p.attributes["income"]) == (row["age"], row["income"])
        assert p.attributes["spending_style"] == float(row["spending_style"])
        assert p.panel_profile == row["profile"]
        assert p.attributes["travel_mode"]  # not in the panel, so drawn from the study file


def test_recruiting_is_reproducible(panel_study):
    a, b = (draw_people(panel_study, 12, random.Random(42)) for _ in range(2))
    assert a == b


def test_filters_by_value_and_by_range(panel_study):
    s = _with_panel(panel_study, where={"region": ["south", "West"], "household_size": [2], "green_values": {"min": 3}})
    panel = load_panel(s)
    rows = {r["id"]: r for r in panel.source.rows}
    assert 0 < len(panel.people) < len(rows)
    for p in panel.people:
        r = rows[p.id]
        assert r["region"] in ("South", "West") and r["household_size"] == "2" and float(r["green_values"]) >= 3
    assert "region: south or West" in panel.filters and "green_values at least 3" in panel.filters


def test_people_missing_a_needed_answer_are_skipped_and_counted(panel_study, tmp_path):
    rows = [dict(r) for r in read_panel_file(panel_study.panel.file).rows]
    rows[0].update(age="30-49", income="")
    rows[1].update(age="30-49", region="")  # the study doesn't use region
    s = _with_panel(panel_study, file=_write(tmp_path / "p.csv", rows))
    panel = load_panel(s)
    ids = {p.id for p in panel.people}
    assert panel.incomplete == 1 and rows[0]["id"] not in ids and rows[1]["id"] in ids


def test_built_in_names_follow_recorded_sex(panel_study):
    s = panel_study.model_copy(update={"groups": 4, "group_size": 10, "guide": panel_study.guide[:1]})
    result = run_study(s, LLM(MockProvider(), DEFAULT_MODELS["mock"]))
    rows = {r["id"]: r for r in read_panel_file(s.panel.file).rows}
    for p in result.personas:
        first = p.name.split()[0]
        assert first in NEUTRAL_NAMES or (first in MALE_NAMES) == (rows[p.panel_id]["sex"] == "Male")


# -- failures are caught before any model call -----------------------------------


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"file": "/nowhere/p.csv"}, "No panel file"),
        ({"where": {"shoe_size": [9]}}, "no column named shoe_size"),
        ({"where": {"age": ["30 to 49"]}}, "Values found: 18-29"),
        ({"id_column": "region"}, "their own value"),
    ],
)
def test_panel_mistakes_are_explained(panel_study, changes, message):
    with pytest.raises(PanelError, match=message):
        load_panel(_with_panel(panel_study, **changes))


def test_scores_outside_the_scale_are_rejected(panel_study):
    data = panel_study.model_dump()
    next(d for d in data["population"] if d["name"] == "spending_style")["high"] = 5
    with pytest.raises(PanelError, match="outside the 1 to 5 scale"):
        load_panel(Study.model_validate(data))


def test_too_few_people_stops_the_run_with_the_filters_named(tmp_path):
    out = runner.invoke(cli.app, ["run", str(EXAMPLE), "--mock", "--groups", "50", "--out", str(tmp_path)])
    text = " ".join(out.output.split())
    assert out.exit_code == 1 and "needs 300 participants, but only 265" in text and "age: 18-29" in text
    assert not list(tmp_path.iterdir())


def test_panel_section_and_panel_attributes_need_each_other(panel_study, study):
    with pytest.raises(ValidationError, match="no panel section"):
        Study.model_validate({**panel_study.model_dump(), "panel": None})
    with pytest.raises(ValidationError, match="no population attribute reads from it"):
        Study.model_validate({**study.model_dump(), "panel": {"file": "x.csv"}})


# -- what participants and readers see ---------------------------------------------


def test_profile_reaches_the_session_and_the_interview(panel_study, tmp_path):
    out = runner.invoke(cli.app, ["run", str(EXAMPLE), "--mock", "--quick", "--out", str(tmp_path)])
    assert out.exit_code == 0, out.output
    run_dir = next(tmp_path.iterdir())
    result = load_run(run_dir)
    p, llm = result.personas[0], LLM(MockProvider(), DEFAULT_MODELS["mock"])
    assert p.panel_profile
    assert p.panel_profile in ParticipantAgent(p, result.study, llm).system
    assert p.panel_profile in Interview(result, p, llm).system
    assert runner.invoke(cli.app, ["ask", str(run_dir), "--all", "Why?"]).exit_code == 0


def test_profile_can_be_left_out(panel_study):
    people = draw_people(_with_panel(panel_study, use_profile=False), 5, random.Random(1))
    assert all(p.panel_profile == "" for p in people)


def test_text_with_braces_in_a_profile_is_safe(panel_study, tmp_path):
    rows = [{**r, "profile": "Said {this} and {0}, over\ntwo lines"} for r in read_panel_file(panel_study.panel.file).rows]
    s = _with_panel(panel_study, file=_write(tmp_path / "p.csv", rows))
    s = s.model_copy(update={"groups": 1, "group_size": 3, "guide": s.guide[:1]})
    result = run_study(s, LLM(MockProvider(), DEFAULT_MODELS["mock"]))
    assert "Said {this} and {0}, over\ntwo lines" in result.personas[0].system_prompt(s)


def test_report_separates_panel_traits_from_assumptions_and_survives_a_missing_file(panel_study, tmp_path):
    s = panel_study.model_copy(update={"guide": panel_study.guide[:1]})
    result = run_study(s, LLM(MockProvider(), DEFAULT_MODELS["mock"]))
    s.panel.file = "/moved/away.csv"
    metrics = compute_metrics(result)
    html = report_html(result, metrics)
    assert "306 real survey respondents" in html and "265 qualified" in html and "CC BY 4.0" in html
    assert ">Household income</button>" in html  # panel categories can be compared
    note = next(f for f in metrics.flags if f.check == "panel")
    assert "how they usually get around" in note.message and "household income" not in note.message
    rewrite_report(result, metrics, tmp_path)
    assert load_run(tmp_path).panel == result.panel


def test_bands_sort_by_size_not_alphabet():
    bands = ["$100,000 or more", "$30,000-$50,000", "Less than $30,000", "$50,000-$75,000"]
    assert category_order(bands) == ["Less than $30,000", "$30,000-$50,000", "$50,000-$75,000", "$100,000 or more"]
    assert category_order(["More than 4", "4", "1"]) == ["1", "4", "More than 4"]
    assert category_order(["West", "Midwest"]) == ["Midwest", "West"]


def test_panel_show(tmp_path):
    out = runner.invoke(cli.app, ["panel", "show", "us-adults"])
    assert out.exit_code == 0 and "real survey respondents" in " ".join(out.output.split())
    assert runner.invoke(cli.app, ["panel", "show", str(tmp_path / "none.csv")]).exit_code == 1


def test_reports_never_call_undescribed_or_invented_people_real(panel_study, tmp_path):
    rows = read_panel_file(panel_study.panel.file).rows
    s = _with_panel(panel_study, file=_write(tmp_path / "mine.csv", rows))
    assert "306 people." in panel_text(load_panel(s).info())
    (tmp_path / "mine.yaml").write_text("name: Test people\nreal_people: false\n")
    assert "Test people: 306 invented people" in panel_text(load_panel(s).info())


# -- the bundled sample of Twin-2K-500 -------------------------------------------------


def test_bundled_people_are_complete_and_keep_real_patterns(panel_study):
    rows = read_panel_file(panel_study.panel.file).rows
    assert list(rows[0]) == COLUMNS and len(rows) == 306
    assert all(r[c] for r in rows for c in COLUMNS)
    bands = category_order({r["income"] for r in rows})

    def income(size):
        got = [bands.index(r["income"]) for r in rows if r["household_size"] == size]
        return sum(got) / len(got)

    # People living alone report less household income. Independent draws can't produce this.
    assert income("1") + 0.5 < income("2")


def test_profiles_leave_out_purchases_and_health(panel_study):
    text = " ".join(r["profile"] for r in read_panel_file(panel_study.panel.file).rows).casefold()
    assert not any(w in text for w in ("purchase the product", "priced at", "depress", "percentile", "nan"))


# -- Twin-2K-500 importer ------------------------------------------------------------
# Made-up answers in the dataset's real layout: options are stored by position, scores by name.

AGREE = ["Disagree strongly", "Disagree a little", "Neither agree nor disagree", "Agree a little", "Agree strongly"]
OFTEN = ["Never", "Rarely", "Sometimes", "Often", "Always"]
LABELS = {
    "region": ["Northeast (PA, NY)", "Midwest (ND, SD)", "South (TX, OK, AR)"],
    "sex": ["Male", "Female"],
    "age": ["18-29", "30-49", "50-64", "65+"],
    "income": ["Less than $30,000", "$30,000-$50,000"],
    "household_size": ["1", "2", "3", "4", "More than 4"],
}


def _catalog(**changed_text):
    def ask(qid, text, options):
        return {"QuestionID": qid, "QuestionText": changed_text.get(qid, f"<b>So, {text}?</b>"), "Options": options, "csv_columns": [qid]}

    def grid(qid, first, n):
        rows = [first] + [f"Statement {i}" for i in range(2, n + 1)]
        return {"QuestionID": qid, "QuestionText": "How true?", "Rows": rows, "Columns": AGREE, "csv_columns": [f"{qid}_{i + 1}" for i in range(n)]}

    return Catalog(
        [ask(qid, words.upper(), LABELS.get(c, ["Other"])) for c, (qid, words) in CHOICES.items()]
        + [ask("QID31", "your spending habits", [str(i) for i in range(1, 12)])]
        + [ask("QID32", "some have trouble limiting their spending", OFTEN), ask("QID33", "others have trouble spending money", OFTEN)]
        + [grid("QID235", "It matters that the products I use do not harm the environment.", 6), grid("QID35", "I avoid accumulating lots of stuff", 12)]
        + [ask("QID11", "an unrelated question that reuses an ID", ["Wrong"])]
    )


def _person(pid, **override):
    a = {"pid": str(pid), **{qid: "1" for qid, _ in CHOICES.values()}}
    a.update(QID11="3", QID12="2", QID13=str(pid % 4 + 1), QID23="5.0", QID31="11", QID32="4", QID33="1")
    a.update({f"QID235_{i}": "4" for i in range(1, 7)}, **{f"QID35_{i}": "3" for i in range(1, 13)})
    a.update({"QID235_1": "5", "QID35_1": "1"}, **override)
    return a


def _scores(n):
    one = {str(i): {"score_GREEN": "3.6666666666666665", "score_minimalism": "4.0", "score_extraversion": str(1 + i / 10), "score_agreeableness": "4",
                    "score_conscientiousness": "4", "score_openness": "4", "score_neuroticism": "4"} for i in range(n)}
    return one, {str(i): {"score_CNFU-S": "2.5", "score_maximization": "3.0"} for i in range(n)}


def _import(n=20, catalog=None, **override):
    return build_rows([_person(i, **override) for i in range(n)], catalog or _catalog(), *_scores(n))


def test_twin_answers_become_a_panel_row():
    row = _import()[19]
    assert list(row) == COLUMNS
    assert (row["id"], row["region"], row["sex"], row["household_size"]) == ("19", "South", "Female", "More than 4")
    assert (row["spending_style"], row["green_values"], row["uniqueness"]) == (11, 3.7, 2.5)
    p = row["profile"]
    assert "Has trouble limiting spending: often" in p and "much more outgoing than most" in p
    assert 'Strongly agrees: "It matters that the products' in p and 'Strongly disagrees: "I avoid accumulating' in p
    assert "Statement 2" not in p and "worry" not in p  # middling answers and average traits aren't worth saying


def test_unanswered_questions_stay_blank_instead_of_guessed():
    row = _import(QID13="", QID31="nan", QID23="9")[0]
    assert (row["age"], row["spending_style"], row["household_size"]) == ("", "", "")


def test_people_without_scores_are_kept_but_left_blank():
    one, three = _scores(5)
    del one["2"]
    row = build_rows([_person(i) for i in range(5)], _catalog(), one, three)[2]
    assert row["green_values"] == "" and row["uniqueness"] == 2.5


def test_import_stops_if_the_dataset_changes(tmp_path):
    with pytest.raises(PanelError, match="QID13 is no longer about 'how old are you'"):
        _import(catalog=_catalog(QID13="What is your favourite colour?"))
    with pytest.raises(PanelError, match="no value for age"):
        write_panel(_import(QID13=""), tmp_path / "t.csv")
    assert not list(tmp_path.iterdir())


def test_failed_download_is_reported_without_a_traceback(tmp_path, monkeypatch):
    def offline():
        raise RuntimeError("proxy said no")

    monkeypatch.setattr("sfg.twins.download", offline)
    out = runner.invoke(cli.app, ["panel", "import-twins", "--out", str(tmp_path / "t.csv")])
    assert out.exit_code == 1 and "Couldn't import the dataset" in out.output and "proxy said no" in out.output


def test_imported_twins_work_in_the_example_study(panel_study, tmp_path):
    out = tmp_path / "panels" / "twins.csv"
    filled = write_panel(_import(20), out)
    assert all(share == 1 for share in filled.values())
    panel = load_panel(_with_panel(panel_study, file=str(out)))
    assert len(panel.people) == 15 and panel.info()["real_people"] is True and "CC BY 4.0" in panel.info()["citation"]
