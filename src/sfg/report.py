"""Write a run to disk: transcript, findings, structured data, a call log, and an HTML report."""

from __future__ import annotations

import json
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any

from .findings import (
    MOCK_NOTICE, answers, cautions, follow_ups, movement_text, moves, notes, panel_text, raised_by, spec_text, who,
)
from .llm import CallRecord
from .metrics import Metrics
from .page import report_html
from .session import SessionResult

def transcript_md(result: SessionResult) -> str:
    study = result.study
    out = [f"# Transcript: {study.title}", ""]
    if result.provider == "mock":
        out += [f"> {MOCK_NOTICE}", ""]
    for g in sorted({p.group for p in result.personas}):
        out.append(f"## Group {g}")
        out.append("")
        for p in (p for p in result.personas if p.group == g):
            out.append(f"- **{p.name}** ({p.summary(study)})")
        out.append("")
        current = None
        for t in (t for t in result.turns if t.group == g):
            if t.topic != current:
                current = t.topic
                out += ["", f"### {study.guide[t.topic].title}", ""]
            who = f"**{t.speaker}**" if t.kind == "participant" else "*Moderator*"
            out.append(f"{who}: {t.text}  ")
            if t.note:
                out.append(f"  _(guardrail: {t.note})_  ")
        out.append("")
    return "\n".join(out)


def report_md(result: SessionResult, metrics: Metrics) -> str:
    """The findings as plain text, in the same order as the HTML report."""
    a, study = result.analysis, result.study
    people = {p.name: p for p in result.personas}
    warn, info = cautions(metrics), notes(metrics)
    out = [f"# {study.title}", "", study.objective.strip(), ""]
    out += [f"## {a.headline}", "", a.summary, "", "## Main themes", ""]
    for th in a.themes:
        tone = f", {th.tone}"
        out += [f"### {th.title} ({raised_by(result, th)}{tone})", "", th.description, ""]
        if th.meaning:
            out += [f"**Relevance:** {th.meaning}", ""]
        for q in th.quotes:
            about = who(study, people[q.speaker], result.personas) if q.speaker in people else ""
            out += [f'> "{q.quote}" (**{q.speaker}**{", " + about if about else ""})', ""]
    for title, lines in (
        ("Differences of opinion", a.disagreements),
        ("Suggested actions", a.next_steps),
        ("Open questions", a.open_questions),
        ("Suggested follow-up interviews", [f"**{f.person.name}**: {f.reason}" for f in follow_ups(result)]),
    ):
        if lines:
            out += [f"## {title}", ""] + [f"- {x}" for x in lines] + [""]
    said = answers(result)
    if said:
        out += ["## Responses by question", ""]
        for i, t in enumerate(study.guide):
            out += [f"**{t.title}** ({t.question})", "", said.get(i, ""), ""]
    rated = [(item, moves(result, item)) for item in study.ratings]
    if any(ms for _, ms in rated):
        out += ["## Ratings before and after the discussion", "", "Participants answered privately both times.", ""]
        for item, ms in rated:
            if ms:
                out += [f"**{item.question}** {movement_text(ms, item)}", "", "| Person | Before | After |", "|---|---|---|"]
                out += [f"| {m.person.name} | {m.pre} | {m.post} |" for m in ms] + [""]
    out += ["## Reliability checks", ""] + ([f"- Issue: {x}" for x in warn] + [f"- {x}" for x in info] or ["- No issues found."])
    out += ["", "## Method", "", f"- Groups: {study.groups} of {study.group_size} participants, seed {study.seed}",
            f"- Provider: {result.provider}; models: {', '.join(f'{k}={v}' for k, v in result.models.items())}"]
    if result.panel:
        out.append(f"- Panel: {panel_text(result.panel)}")
    out += ["", "| Trait | Target mix |", "|---|---|"]
    out += [f"| {d.display} | {spec_text(d)} |" for d in study.population]
    out += ["", "Participants are AI-generated, so check findings with real people before relying on them."]
    if result.provider == "mock":
        out += ["", MOCK_NOTICE]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def run_data(result: SessionResult, metrics: Metrics) -> dict[str, Any]:
    return {
        "study": result.study.model_dump(),
        "provider": result.provider,
        "models": result.models,
        "personas": [p.to_dict() for p in result.personas],
        "ratings": [r.to_dict() for r in result.ratings],
        "turns": [t.to_dict() for t in result.turns],
        "analysis": result.analysis.model_dump(),
        "metrics": metrics.to_dict(),
        "guardrail_events": result.guardrail_events,
        "usage": result.usage,
        "panel": result.panel,
        "asked_again": result.asked_again,
        "finished": result.finished,
    }


def _write_reports(result: SessionResult, metrics: Metrics, out_dir: Path) -> dict[str, Path]:
    files = {
        "report_html": ("report.html", report_html(result, metrics, shlex.quote(str(out_dir)))),
        "report_md": ("report.md", report_md(result, metrics)),
        "transcript": ("transcript.md", transcript_md(result)),
        "data": ("data.json", json.dumps(run_data(result, metrics), indent=2, default=str)),
    }
    for name, text in files.values():
        (out_dir / name).write_text(text, encoding="utf-8")
    return {key: out_dir / name for key, (name, _) in files.items()}


def write_run(result: SessionResult, metrics: Metrics, calls: list[CallRecord], out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.finished = result.finished or datetime.now().isoformat(timespec="minutes")
    paths = _write_reports(result, metrics, out_dir)
    paths["calls"] = out_dir / "calls.jsonl"
    with paths["calls"].open("w", encoding="utf-8") as f:
        for c in calls:
            f.write(json.dumps(c.to_dict(), default=str) + "\n")
    return paths


def rewrite_report(result: SessionResult, metrics: Metrics, out_dir: Path) -> dict[str, Path]:
    """Regenerate the report files for an existing run, leaving its call log untouched."""
    out_dir = Path(out_dir)
    return _write_reports(result, metrics, out_dir)
