"""Facts the report states, worked out by code from the session itself.

Who raised a theme, who moved, and who is worth a second conversation are all counted here
from quotes and ratings that were checked, not taken from the model's own summary.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Optional

from .agents import Theme, quote_is_verbatim
from .config import (
    PANEL_TYPES, AnyScale, CategoricalDim, LognormalDim, NormalDim, PanelCategoryDim, PanelScaleDim, RatingItem,
    ScaleDim, Study, UniformDim,
)
from .metrics import Metrics
from .panel import category_order
from .personas import Persona
from .sampling import format_range, format_value
from .session import SessionResult

MOCK_NOTICE = (
    "This is a practice run. The responses are placeholder text, not output from a language model."
)


def spec_text(dim) -> str:
    """Plain-language description of how a dimension is distributed."""
    if isinstance(dim, UniformDim):
        return f"evenly spread, {format_range(dim, dim.min, dim.max)}"
    if isinstance(dim, NormalDim):
        return f"centered on {format_value(dim, dim.mean)} (SD {dim.sd:g})"
    if isinstance(dim, LognormalDim):
        return f"typical {format_value(dim, dim.median)}, top 10% above {format_value(dim, dim.p90)}"
    if isinstance(dim, CategoricalDim):
        return ", ".join(f"{k} ({v:g}%)" for k, v in dim.options.items())
    if isinstance(dim, ScaleDim):
        return f"{dim.low} to {dim.high} scale, centered on {dim.mean:g} (SD {dim.sd:g}); {dim.low} = {dim.low_label}, {dim.high} = {dim.high_label}"
    if isinstance(dim, PanelScaleDim):
        return f"from the panel ({dim.column}); {dim.low} = {dim.low_label}, {dim.high} = {dim.high_label}"
    if dim.type in PANEL_TYPES:
        return f"from the panel ({dim.column})"
    return ""


def panel_text(panel: dict[str, Any]) -> str:
    """One paragraph on where participants came from."""
    who = {True: "real survey respondents", False: "invented people, for demonstration only"}.get(panel["real_people"], "people")
    out = f"{panel['name']}: {panel['size']:,} {who}. {panel['eligible']:,} qualified for this study"
    out += f" ({panel['filters']})." if panel["filters"] else "."
    if panel["incomplete"]:
        out += f" {panel['incomplete']:,} otherwise qualified but were missing an answer this study needs."
    if panel["citation"]:
        out += f" Source: {panel['citation']}"
    return out


# -- people ------------------------------------------------------------------------


def who(study: Study, person: Persona, everyone: list[Persona]) -> str:
    """A few words on who is speaking, e.g. 'at home with family, international student'."""
    out = []
    for d in study.population:
        if isinstance(d, (CategoricalDim, PanelCategoryDim)) and len({p.attributes[d.name] for p in everyone}) > 1:
            value = str(person.attributes[d.name])
            if len(value) > 3 and value[0].isalpha():  # "Yes" or "18 or 19" means little without its label
                out.append(value)
    return ", ".join(out[:2])


@dataclass
class Segment:
    label: str
    people: list[Persona]


@dataclass
class Split:
    """One way of dividing the participants, e.g. by where they live."""

    key: str
    label: str
    segments: list[Segment]


MAX_SEGMENTS = 8


def splits(result: SessionResult) -> list[Split]:
    """Every useful way to compare participants: their traits, then the group they sat in."""
    people, out = result.personas, []
    for d in result.study.population:
        values = {p.id: p.attributes[d.name] for p in people}
        if isinstance(d, (CategoricalDim, PanelCategoryDim)):
            order = list(d.options) if isinstance(d, CategoricalDim) else category_order(set(values.values()))
            segments = [Segment(str(o), [p for p in people if values[p.id] == o]) for o in order]
        elif isinstance(d, AnyScale):
            mid = (d.low + d.high) / 2
            segments = [
                Segment(f"Low: {d.low_label}", [p for p in people if values[p.id] < mid]),
                Segment("In the middle", [p for p in people if values[p.id] == mid]),
                Segment(f"High: {d.high_label}", [p for p in people if values[p.id] > mid]),
            ]
        else:
            continue
        segments = [s for s in segments if s.people]
        if 2 <= len(segments) <= MAX_SEGMENTS and len(segments) < len(people):
            out.append(Split(d.name, d.display, segments))
    if 2 <= result.study.groups <= MAX_SEGMENTS:
        groups = sorted({p.group for p in people})
        out.append(Split("_group", "group", [Segment(f"Group {g}", [p for p in people if p.group == g]) for g in groups]))
    return out


# -- themes ------------------------------------------------------------------------


def raised_by(result: SessionResult, theme: Theme) -> str:
    n = len(theme.people)
    return f"{n} of {len(result.personas)} people"


def turn_of(result: SessionResult, speaker: str, quote: str) -> Optional[int]:
    """Where in the conversation a quote was said (position in result.turns)."""
    for i, t in enumerate(result.turns):
        if t.speaker == speaker and t.kind == "participant" and quote_is_verbatim(quote, t.text):
            return i
    return None


# -- ratings -----------------------------------------------------------------------


@dataclass
class Move:
    person: Persona
    pre: int
    post: int
    why_pre: str
    why_post: str

    @property
    def change(self) -> int:
        return self.post - self.pre


def moves(result: SessionResult, item: RatingItem) -> list[Move]:
    found = {(r.persona_id, r.phase): r for r in result.ratings if r.item_id == item.id}
    out = []
    for p in result.personas:
        pre, post = found.get((p.id, "pre")), found.get((p.id, "post"))
        if pre and post:
            out.append(Move(p, pre.rating, post.rating, pre.reason, post.reason))
    return out


def mean(xs: list[int]) -> float:
    return statistics.mean(xs)


def movement_text(ms: list[Move], item: RatingItem) -> str:
    """'On average 3.8 before and 4.4 after, on a 1 to 7 scale. 7 went up, 1 went down, 4 stayed put.'"""
    pre, post = f"{mean([m.pre for m in ms]):.1f}", f"{mean([m.post for m in ms]):.1f}"
    up, down = sum(m.change > 0 for m in ms), sum(m.change < 0 for m in ms)
    same = len(ms) - up - down
    if same == len(ms):
        return f"Average {pre} on a {item.low} to {item.high} scale. No one changed their answer."
    average = f"Average {pre} before and after" if pre == post else f"Average {pre} before, {post} after"
    parts = [f"{n} {what}" for n, what in ((up, "went up"), (down, "went down"), (same, "stayed the same")) if n]
    return f"{average}, on a {item.low} to {item.high} scale. {', '.join(parts)}."


# -- who to talk to next -------------------------------------------------------------


@dataclass
class FollowUp:
    person: Persona
    reason: str


def follow_ups(result: SessionResult, limit: int = 3) -> list[FollowUp]:
    """The people a researcher would call back: who changed most, who stood apart, who said least."""
    if len(result.personas) <= limit:
        return []
    out: list[FollowUp] = []

    def add(person: Persona, reason: str) -> None:
        if len(out) < limit and person.id not in {f.person.id for f in out}:
            out.append(FollowUp(person, reason))

    rated = [(item, m) for item in result.study.ratings for m in moves(result, item)]
    span = {i.id: i.high - i.low for i in result.study.ratings}
    if rated:
        item, m = max(rated, key=lambda x: abs(x[1].change) / span[x[0].id])
        if abs(m.change) >= 0.25 * span[item.id]:
            add(m.person, f"Largest change in rating: {item.display} went from {m.pre} to {m.post}")
        averages = {i.id: mean([m.pre for it, m in rated if it.id == i.id]) for i in result.study.ratings if any(it.id == i.id for it, _ in rated)}
        item, m = max(rated, key=lambda x: abs(x[1].pre - averages[x[0].id]) / span[x[0].id])
        if abs(m.pre - averages[item.id]) >= 0.25 * span[item.id]:
            side = "above" if m.pre > averages[item.id] else "below"
            add(m.person, f"First rating furthest from the average: {item.display} of {m.pre}, {side} the average of {averages[item.id]:.1f}")
    for theme in reversed(result.analysis.themes):
        if len(theme.people) == 1:
            person = next(p for p in result.personas if p.name == theme.people[0])
            add(person, f"The only participant to mention this theme: {theme.title}")
    words = {p.id: sum(len(t.text.split()) for t in result.turns if t.speaker == p.name) for p in result.personas}
    quiet = min(result.personas, key=lambda p: words[p.id])
    if words[quiet.id] < 0.6 * mean(list(words.values())):
        add(quiet, "Spoke the least during the discussion")
    return out


def cautions(metrics: Metrics) -> list[str]:
    return [f.message for f in metrics.flags if f.level == "warn"]


def notes(metrics: Metrics) -> list[str]:
    return [f.message for f in metrics.flags if f.level != "warn"]


def answers(result: SessionResult) -> dict[int, str]:
    """The analyst's short answer to each guide question, by position in the guide (from 0)."""
    n = len(result.study.guide)
    out: dict[int, str] = {}
    for a in result.analysis.answers:
        if 1 <= a.topic <= n:
            out.setdefault(a.topic - 1, a.answer)
    return out


def plural(n: int, one: str, many: str = "") -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"
