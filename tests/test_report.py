"""The report states facts worked out from checked quotes and ratings, never from the model's own tally."""

import re
from pathlib import Path

import pytest

from sfg.agents import Analysis, Quote, Theme, combine_quotes, validate_quotes
from sfg.config import DEFAULT_MODELS, load_study
from sfg.findings import answers, follow_ups, movement_text, moves, raised_by, splits, turn_of
from sfg.interview import load_run
from sfg.llm import LLM
from sfg.metrics import compute_metrics
from sfg.mock import MockProvider
from sfg.report import report_html, report_md, write_run
from sfg.session import run_study

STUDENTS = Path(__file__).resolve().parents[1] / "examples" / "first-year-students.yaml"


@pytest.fixture
def result():
    return run_study(load_study(STUDENTS), LLM(MockProvider(), DEFAULT_MODELS["mock"]))


def _html(result):
    return report_html(result, compute_metrics(result))


def test_people_are_counted_from_quotes_that_check_out(result):
    said = {}
    for t in result.turns:
        if t.kind == "participant":
            said.setdefault(t.speaker, t.text)
    a, b, c = list(said)[:3]
    raw = Analysis(headline="h", summary="s", themes=[
        Theme(title="Small", description="", quotes=[Quote(speaker=a, quote=said[a])]),
        Theme(title="Wide", description="", quotes=[
            Quote(speaker=a, quote=said[a]), Quote(speaker=b, quote=said[b]), Quote(speaker=b, quote=said[b][:20]),
            Quote(speaker=c, quote="Something nobody in the room ever said."),
        ]),
        Theme(title="Invented", description="", quotes=[Quote(speaker=c, quote="Also never said.")]),
    ])
    result.analysis = validate_quotes(raw, result.turns, result.names)
    assert [t.title for t in result.analysis.themes] == ["Wide", "Small"]  # widest first, unsupported gone
    assert raised_by(result, result.analysis.themes[0]) == "2 of 12 people"
    assert result.analysis.themes_removed == 1 and result.analysis.quotes_removed == 2
    html = _html(result)
    assert "<strong>2</strong> of 12 people" in html and "Invented" not in html
    assert "1 theme was left out" in html


def test_combined_themes_keep_everyone_from_each_group():
    per_group = {
        g: Analysis(headline="", summary="", themes=[Theme(title="t", description="", quotes=[Quote(speaker=f"P{g}", quote="x")])])
        for g in (1, 2)
    }
    final = Analysis(headline="", summary="", themes=[Theme(title="both", description="", sources=["1.1", " 2.1", "9.9"])])
    assert combine_quotes(final, per_group).themes[0].people == ["P1", "P2"]


def test_links_in_the_page_all_lead_somewhere(result):
    html = _html(result)
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    links = set(re.findall(r'href="#([^"]+)"', html))
    assert links and links <= set(ids)
    q = result.analysis.themes[0].quotes[0]
    assert q.quote in result.turns[turn_of(result, q.speaker, q.quote)].text


def test_every_way_of_comparing_holds_everyone_once(result):
    found = splits(result)
    assert {"living", "background", "outgoing", "_group"} <= {s.key for s in found}
    for s in found:
        names = [p.name for seg in s.segments for p in seg.people]
        assert sorted(names) == sorted(result.names)
    html = _html(result)
    for s in found:
        assert f'data-by="{s.key}"' in html and f'data-view="{s.key}"' in html


def test_big_studies_show_kinds_of_people_not_a_row_each(result):
    big = run_study(result.study.model_copy(update={"groups": 3, "group_size": 10}), LLM(MockProvider(), DEFAULT_MODELS["mock"]))
    html = _html(big)
    assert 'class="share"' in html and "How many people chose each answer" in html and 'class="dot"' not in html


def test_movement_and_follow_ups_come_from_the_ratings(result):
    item = result.study.ratings[0]
    for r in result.ratings:
        r.rating = 4
    assert "No one changed" in movement_text(moves(result, item), item)
    star = result.personas[3]
    next(r for r in result.ratings if r.persona_id == star.id and r.phase == "post").rating = 7
    assert movement_text(moves(result, item), item) == "Average 4.0 before, 4.2 after, on a 1 to 7 scale. 1 went up, 11 stayed the same."
    first = follow_ups(result)[0]
    assert first.person is star and "went from 4 to 7" in first.reason


def test_answers_ignore_questions_that_do_not_exist(result):
    result.analysis.answers[0].topic = 99
    assert 0 not in answers(result) and 98 not in answers(result) and 1 in answers(result)


def test_model_text_cannot_break_the_page(result):
    bad = '<script>alert(1)</script>" onclick="x'
    result.analysis.headline = result.analysis.themes[0].title = result.analysis.themes[0].meaning = bad
    result.analysis.next_steps = result.analysis.disagreements = [bad]
    result.personas[0].backstory = bad
    html = _html(result)
    assert "<script>alert" not in html and html.count("<script>") == 1 and '" onclick="x' not in html


def test_markdown_tells_the_same_story(result):
    md = report_md(result, compute_metrics(result))
    for part in ("## Main themes", "of 12 people", "## Suggested actions", "## Responses by question", "## Reliability checks"):
        assert part in md


def test_the_report_opens_with_findings_and_ends_with_the_caveats(result):
    html = _html(result)
    top, end = html[html.index("<header"):html.index("Main themes</h2>")], html[html.index("<footer>"):]
    assert "AI participants" in top and "practice run" not in top and "real people" not in top
    assert "AI-generated" in end and "practice run" in end


def test_the_font_travels_inside_the_report(result):
    html = _html(result)
    assert html.count("url(data:font/woff2;base64,") == 2 and 'font:16px/1.55 "Plus Jakarta Sans"' in html
    assert not re.search(r"""(src|href)=["']?https?:|url\(["']?https?:""", html)  # nothing is fetched from the web


def _messages(result):
    return " ".join(f.message for f in compute_metrics(result).flags)


def test_ratings_that_never_move_or_only_echo_the_setup_are_flagged(result):
    """From the first full live run: 12 people, no changes, and a 0.95 correlation with one trait."""
    by_id = {p.id: p for p in result.personas}
    for r in result.ratings:
        r.rating = by_id[r.persona_id].attributes["outgoing"]
    text = _messages(result)
    assert "no one changed their rating" in text and "almost exactly (correlation +1.00)" in text
    assert "2 issues found" in _html(result)
    next(r for r in result.ratings if r.phase == "post").rating += 1 if result.ratings[0].rating < 7 else -1
    assert "no one changed" not in _messages(result)


def test_tone_is_only_shown_when_it_tells_themes_apart(result):
    for t in result.analysis.themes:
        t.tone = "mixed"
    assert 'class="tone"' not in _html(result)
    result.analysis.themes[0].tone = "positive"
    assert 'class="tone"' in _html(result)


class Strict(MockProvider):
    """Throws out the first quote under every theme, as a checker would for someone who said the opposite."""

    def _check(self, meta):
        return '{"supports": %s, "leave_out": [1]}' % list(range(2, meta["quotes"] + 1))


def test_people_whose_words_do_not_support_a_theme_are_not_counted(result):
    checked = run_study(load_study(STUDENTS), LLM(Strict(), DEFAULT_MODELS["mock"]))
    before = {t.title: t.people for t in result.analysis.themes}
    for t in checked.analysis.themes:
        assert t.people == before[t.title][1:]
    assert checked.analysis.quotes_unsupported == len(before)
    assert "didn't support the theme" in _messages(checked)


def test_new_findings_reuse_the_conversation_and_leave_the_rest_alone(result, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from sfg import cli

    run = tmp_path / "r"
    write_run(result, compute_metrics(result), [], run)
    monkeypatch.setattr(cli, "make_provider", lambda name: Strict())
    out = CliRunner().invoke(cli.app, ["report", str(run), "--new-findings"])
    assert out.exit_code == 0, out.output
    again = load_run(run)
    assert again.analysis.quotes_unsupported and again.turns == result.turns and again.ratings == result.ratings
    assert again.finished == result.finished
    calls = (run / "calls.jsonl").read_text().splitlines()
    assert 2 <= len(calls) <= 7  # the findings plus one check per theme, nothing else


def test_survey_data_is_shown_next_to_the_ratings(result, tmp_path):
    item = result.study.ratings[0]
    path = tmp_path / "survey.csv"
    path.write_text("item_id,value,share\n" + "".join(f"{item.id},{v},{s}\n" for v, s in ((1, 20), (4, 40), (7, 40))))
    assert "Compared with your survey data" not in _html(result)
    result.study.benchmark = str(path)
    html = _html(result)
    assert "Compared with your survey data" in html and "<td>4.6</td>" in html  # the survey's average
