"""Look over a study before money is spent on it.

Two passes. `quick_notes` is instant and free: plain rules for the mistakes that show up most
in discussion guides. `ai_review` asks the analyst model for a proper read, including whether
the people being recruited can answer the question the study is asking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from . import prompts
from .config import PANEL_TYPES, Study
from .llm import LLM

YES_NO = re.compile(r"^(do|does|did|is|are|was|were|can|could|would|will|have|has|had|should)\b", re.I)
OPEN = re.compile(r"\b(how|what|why|when|where|which|who|walk me|tell me|describe)\b", re.I)
LEADING = re.compile(
    r"(don't you|wouldn't you|isn't it|aren't you|won't you|do you agree|wouldn't it be|"
    r"\bobviously\b|\bclearly\b|\bof course\b|how much do you (love|like|enjoy|hate|dislike)|"
    r"\b(amazing|wonderful|terrible|awful|exciting|innovative)\b)",
    re.I,
)
TWO_THINGS = re.compile(r"\b(\w+)\s+(and|or)\s+(\w+)\b", re.I)
MAX_WORDS = 35


@dataclass
class Note:
    where: str
    problem: str


def _wording(where: str, text: str) -> list[Note]:
    notes = []
    m = LEADING.search(text)
    if m:
        notes.append(Note(where, f"\"{m.group(0)}\" hints at the answer you want. Try neutral wording."))
    if len(text.split()) > MAX_WORDS:
        notes.append(Note(where, f"{len(text.split())} words is a lot to take in when it's read aloud. Try splitting it."))
    return notes


def quick_notes(study: Study) -> list[Note]:
    """Rule-based notes on the wording. English only; other languages get no notes rather than wrong ones."""
    if study.language.strip().lower() != "english":
        return []
    notes: list[Note] = []
    for t in study.guide:
        where = f'"{t.title}"'
        q = t.question.strip()
        last = re.split(r"(?<=[.!?])\s+", q)[-1]  # questions often follow a sentence of setup
        if YES_NO.match(last) and not OPEN.search(q):
            notes.append(Note(where, "Can be answered with yes or no. Starting with \"how\" or \"what\" gets people talking."))
        if q.count("?") > 1:
            notes.append(Note(where, "Asks more than one question at once. Keep the first and make the rest probes."))
        notes += _wording(where, q)
        for p in t.probes:
            notes += _wording(f"{where}, probe", p)
    for r in study.ratings:
        where = f'Private rating "{r.display}"'
        m = TWO_THINGS.search(r.question)
        if m:
            notes.append(Note(where, f"\"{m.group(0)}\" may be two things. If someone could rate them differently, ask about one."))
        notes += _wording(where, r.question)
    return notes


# ---------------------------------------------------------------------------
# Review by a model
# ---------------------------------------------------------------------------


class Issue(BaseModel):
    where: str
    problem: str
    suggestion: str


class Review(BaseModel):
    verdict: str
    audience: str
    issues: list[Issue] = Field(default_factory=list)


def audience_brief(study: Study) -> str:
    """Who is being recruited, and which facts about them are known and which are assumed."""
    from .report import spec_text

    lines = []
    if study.panel:
        from .panel import load_panel
        from .report import panel_text

        lines.append(f"Recruited from a file of people. {panel_text(load_panel(study).info())}")
    for d in study.population:
        origin = "known about each person" if d.type in PANEL_TYPES else "assumed by the researcher"
        lines.append(f"- {d.display}: {spec_text(d)} [{origin}]")
    return "\n".join(lines)


def ai_review(study: Study, llm: LLM) -> Review:
    guide = "\n".join(
        f"{i}. {t.title}: {t.question}" + "".join(f"\n   probe: {p}" for p in t.probes) for i, t in enumerate(study.guide, 1)
    )
    ratings = "\n".join(
        f"- {r.display}: {r.question} ({r.low} = {r.low_label}, {r.high} = {r.high_label})" for r in study.ratings
    )
    return llm.json(
        "review",
        prompts.REVIEW_SYSTEM + prompts.language_note(study.language, "the review"),
        prompts.REVIEW_USER.format(
            objective=study.objective,
            about=study.about,
            audience=audience_brief(study),
            guide=guide,
            ratings=ratings or "(none)",
        ),
        Review,
        temperature=0.2,
        max_tokens=4000,
        meta={"first_question": study.guide[0].title},
    )
