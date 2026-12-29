"""The three agents: participants, the moderator, and the analyst.

Division of labor: the model supplies judgment (what to ask, what to say, what it means);
code supplies guarantees (everyone is heard, turn budgets hold, quotes are real).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, create_model

from . import prompts
from .config import RatingItem, Study, Topic
from .llm import LLM, parallel_map
from .personas import Persona

# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    group: int
    topic: int  # 0-based index into the guide
    speaker: str  # participant name or "Moderator"
    kind: Literal["moderator", "participant"]
    text: str
    action: Optional[str] = None
    addressed: Optional[str] = None
    note: Optional[str] = None  # guardrail intervention, if any

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_turns(turns: list[Turn], empty: str = "(nothing yet)") -> str:
    if not turns:
        return empty
    return "\n".join(f"{t.speaker}: {t.text}" for t in turns)


def clean_utterance(text: str, name: str, others: tuple[str, ...] = ()) -> str:
    """Tidy a participant reply.

    Strips a leading 'Name:' label and wrapping quotes, and cuts the reply off if the model
    starts writing lines for other people in the room (a common failure in group role-play).
    """
    t = text.strip()
    # handles "Maya: ...", "**Maya**: ..." and "**Maya:** ..."
    t = re.sub(rf"^\**\s*{re.escape(name)}\s*\**\s*:\s*\**\s*", "", t, flags=re.IGNORECASE)
    speakers = [re.escape(s) for s in (*others, "Moderator")]
    cut = re.search(rf"\n\s*\**\s*(?:{'|'.join(speakers)})\s*\**\s*:", t, flags=re.IGNORECASE)
    if cut:
        t = t[: cut.start()].strip()
    if len(t) >= 2 and t[0] in "\"“" and t[-1] in "\"”":
        t = t[1:-1].strip()
    return t


# ---------------------------------------------------------------------------
# Participant
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def rating_schema(low: int, high: int) -> type[BaseModel]:
    return create_model(
        f"Rating_{low}_{high}",
        rating=(int, Field(ge=low, le=high)),
        reason=(str, Field(min_length=1)),
    )


OWN_LINES_KEPT = 5  # how many of their own earlier statements a participant is reminded of


class ParticipantAgent:
    def __init__(self, persona: Persona, study: Study, llm: LLM, roommates: tuple[str, ...] = ()) -> None:
        self.persona = persona
        self.study = study
        self.llm = llm
        self.roommates = roommates
        self.system = persona.system_prompt(study) + prompts.language_note(study.language)

    def speak(self, context: list[Turn], own_earlier: list[str], utterance: str, addressed: bool, meta: dict) -> str:
        """Reply to the moderator.

        `context` is the recent discussion in this participant's own group. `own_earlier` holds
        things they said before that window, so they stay consistent across topics.
        """
        own = own_earlier[-OWN_LINES_KEPT:]
        user = prompts.PARTICIPANT_TURN.format(
            own_lines=prompts.OWN_LINES.format(lines="\n".join(f"- {line}" for line in own)) if own else "",
            transcript=format_turns(context),
            addressed=" to you" if addressed else " to the group",
            utterance=utterance,
            name=self.persona.name,
            anchors=self.persona.anchors(self.study),
        )
        raw = self.llm.text(
            "participant",
            self.system,
            user,
            temperature=self.persona.temperature,
            max_tokens=800,
            meta={**meta, "persona": self.persona.meta(self.study)},
        )
        return clean_utterance(raw, self.persona.name, self.roommates)

    def rate(
        self,
        item: RatingItem,
        phase: Literal["pre", "post"],
        meta: dict,
        discussion: str = "",
        own_pre: int | None = None,
    ) -> tuple[int, str]:
        """Private rating card. The post-discussion card includes everything the participant heard
        and their own opening answer, so any change reflects the conversation rather than noise."""
        if phase == "post" and (not discussion or own_pre is None):
            raise ValueError("post-discussion ratings need the discussion and the opening rating")
        template = prompts.RATING_PRE if phase == "pre" else prompts.RATING_POST
        user = template.format(
            question=item.question,
            low=item.low,
            high=item.high,
            low_label=item.low_label,
            high_label=item.high_label,
            transcript=discussion,
            own_pre=own_pre,
            anchors=self.persona.anchors(self.study),
        )
        reply = self.llm.json(
            "rating",
            self.system,
            user,
            rating_schema(item.low, item.high),
            temperature=self.persona.temperature,
            max_tokens=600,
            meta={
                **meta,
                "phase": phase,
                "item": item.model_dump(),
                "persona": self.persona.meta(self.study),
            },
        )
        return reply.rating, reply.reason


# ---------------------------------------------------------------------------
# Moderator
# ---------------------------------------------------------------------------


class ModeratorAction(BaseModel):
    action: Literal["ask_group", "ask_participant", "probe", "next_topic"]
    text: str = Field(min_length=1)
    participant: Optional[str] = None


def resolve_name(candidate: Optional[str], names: list[str]) -> Optional[str]:
    if not candidate:
        return None
    c = candidate.strip().lower()
    if not c:
        return None
    for n in names:
        if n.lower() == c:
            return n
    for n in names:
        if n.split()[0].lower() == c.split()[0]:
            return n
    return None


def enforce(
    action: ModeratorAction, names: list[str], unheard: list[str], used: int, budget: int
) -> tuple[ModeratorAction, Optional[str]]:
    """Apply the hard rules the model is only asked to follow."""
    if action.action in ("ask_participant", "probe"):
        match = resolve_name(action.participant, names)
        if match is None:
            return (
                ModeratorAction(action="ask_group", text=action.text),
                f"moderator named unknown participant '{action.participant}'; asked the group instead",
            )
        action = action.model_copy(update={"participant": match})
    if action.action == "next_topic" and unheard and used < budget:
        target = unheard[0]
        return (
            ModeratorAction(
                action="ask_participant",
                participant=target,
                text=f"Before we move on, {target}, we haven't heard from you on this yet. What's your take?",
            ),
            f"held the topic open because {target} had not spoken",
        )
    return action, None


class ModeratorAgent:
    def __init__(self, study: Study, llm: LLM, names: list[str]) -> None:
        self.study = study
        self.llm = llm
        self.names = names
        self.system = prompts.MODERATOR_SYSTEM.format(
            objective=study.objective,
            about=study.about,
            roster=", ".join(names),
        ) + prompts.language_note(study.language, "everything you say to participants")

    def decide(
        self, topic: Topic, index: int, used: int, unheard: list[str], topic_turns: list[Turn]
    ) -> ModeratorAction:
        user = prompts.MODERATOR_TURN.format(
            index=index + 1,
            total=len(self.study.guide),
            title=topic.title,
            question=topic.question,
            probes="; ".join(topic.probes) or "(none; use your judgment)",
            used=used,
            budget=topic.max_turns,
            unheard=", ".join(unheard) if unheard else "everyone has spoken",
            transcript=format_turns(topic_turns, empty="(topic not opened yet: open it with the guide question)"),
        )
        return self.llm.json(
            "moderator",
            self.system,
            user,
            ModeratorAction,
            temperature=0.4,
            max_tokens=1500,
            meta={
                "topic": topic.model_dump(),
                "topic_index": index,
                "used": used,
                "budget": topic.max_turns,
                "unheard": unheard,
                "names": self.names,
                "recent_speakers": [t.speaker for t in topic_turns if t.kind == "participant"][-3:],
            },
        )


# ---------------------------------------------------------------------------
# Analyst
# ---------------------------------------------------------------------------


class Quote(BaseModel):
    speaker: str
    quote: str


class Theme(BaseModel):
    title: str
    description: str
    meaning: str = ""  # so what: why it matters for the question being asked
    tone: str = "mixed"  # positive, negative, or mixed
    quotes: list[Quote] = Field(default_factory=list)  # one per person who raised it, strongest first
    sources: list[str] = Field(default_factory=list)  # large studies: the group findings this combines

    @property
    def people(self) -> list[str]:
        """Who raised it. Counted from checked quotes, never from the model's own tally."""
        return list(dict.fromkeys(q.speaker for q in self.quotes))


class Answer(BaseModel):
    topic: int  # 1-based position in the discussion guide
    answer: str


class Analysis(BaseModel):
    headline: str
    summary: str
    themes: list[Theme]
    answers: list[Answer] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    quotes_removed: int = 0
    themes_removed: int = 0
    quotes_unsupported: int = 0


class EvidenceCheck(BaseModel):
    supports: list[int] = Field(default_factory=list)
    leave_out: list[int] = Field(default_factory=list)


_PUNCT = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})


def _norm(s: str) -> str:
    s = s.translate(_PUNCT).lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip().strip("\"'").strip()


def quote_is_verbatim(quote: str, spoken: str) -> bool:
    """True if the quote appears in what the speaker said. Ellipses may mark omitted words."""
    fragments = [f.strip(" .,;:") for f in re.split(r"\.\.\.|…", _norm(quote))]
    fragments = [f for f in fragments if f]
    if not fragments:
        return False
    hay = _norm(spoken)
    pos = 0
    for frag in fragments:
        found = hay.find(frag, pos)
        if found < 0:
            return False
        pos = found + len(frag)
    return True


def validate_quotes(analysis: Analysis, turns: list[Turn], names: list[str]) -> Analysis:
    """Drop any quote that is not verbatim from the named participant."""
    spoken: dict[str, str] = {}
    for t in turns:
        if t.kind == "participant":
            spoken[t.speaker] = spoken.get(t.speaker, "") + " \n " + t.text
    removed = 0
    themes = []
    for theme in analysis.themes:
        kept = []
        for q in theme.quotes:
            # With big panels, two people can share a first name ("Maya" and "Maya K.").
            # Accept the quote only if it verifies against one of the people it could mean.
            said = q.speaker.strip().lower()
            candidates = [n for n in names if n.lower() == said] or [
                n for n in names if said and n.split()[0].lower() == said.split()[0]
            ]
            who = next((n for n in candidates if quote_is_verbatim(q.quote, spoken.get(n, ""))), None)
            if who:
                kept.append(Quote(speaker=who, quote=q.quote.strip().strip('"“”')))
            else:
                removed += 1
        if kept:
            themes.append(theme.model_copy(update={"quotes": kept}))
    # Most widely raised first. A theme nobody can be quoted on is an opinion of the model's, so it goes.
    themes.sort(key=lambda t: len(t.people), reverse=True)
    return analysis.model_copy(update={
        "themes": themes,
        "quotes_removed": analysis.quotes_removed + removed,
        "themes_removed": analysis.themes_removed + len(analysis.themes) - len(themes),
    })


def combine_quotes(final: Analysis, per_group: dict[int, Analysis]) -> Analysis:
    """Give each combined theme the quotes of the group themes it came from, so nobody drops out of the count."""
    found = {f"{g}.{i}": t for g, a in per_group.items() for i, t in enumerate(a.themes, 1)}
    themes = []
    for theme in final.themes:
        quotes = list(theme.quotes)
        for source in theme.sources:
            if source.strip() in found:
                quotes += found[source.strip()].quotes
        unique = {(q.speaker, q.quote): q for q in quotes}
        themes.append(theme.model_copy(update={"quotes": list(unique.values())}))
    return final.model_copy(update={"themes": themes})


def check_evidence(study: Study, llm: LLM, analysis: Analysis) -> Analysis:
    """A second reading of every theme: does each quote show the theme is true for the person who said it?

    A quote can be word for word and still not belong, e.g. "I'm fine starting a chat" under "wanted
    help starting conversations". Those are dropped before anyone is counted.
    """

    def supported(theme: Theme) -> Theme:
        listed = "\n".join(f'{i}. {q.speaker}: "{q.quote}"' for i, q in enumerate(theme.quotes, 1))
        verdict = llm.json(
            "check", prompts.CHECK_SYSTEM,
            prompts.CHECK_USER.format(title=theme.title, description=theme.description, quotes=listed),
            EvidenceCheck, temperature=0.0, max_tokens=1500, meta={"quotes": len(theme.quotes)},
        )
        out = set(verdict.leave_out) - set(verdict.supports)
        return theme.model_copy(update={"quotes": [q for i, q in enumerate(theme.quotes, 1) if i not in out]})

    checked = parallel_map(supported, analysis.themes, study.models.max_parallel_calls)
    themes = sorted((t for t in checked if t.quotes), key=lambda t: len(t.people), reverse=True)
    return analysis.model_copy(update={
        "themes": themes,
        "quotes_unsupported": sum(len(t.quotes) for t in analysis.themes) - sum(len(t.quotes) for t in checked),
        "themes_removed": analysis.themes_removed + len(checked) - len(themes),
    })


# Above this much transcript, analyze each group separately, then combine (about 30k tokens).
ANALYST_SINGLE_PASS_CHARS = 120_000
ANALYST_SINGLE_PASS_PEOPLE = 36  # and above this many people, one reply can't quote everyone


def _analyst_call(study: Study, llm: LLM, user: str, lines: list[Turn], names: list[str]) -> Analysis:
    return llm.json(
        "analyst",
        prompts.ANALYST_SYSTEM + prompts.language_note(study.language, "the analysis"),
        user,
        Analysis,
        temperature=0.2,
        max_tokens=20000,
        meta={"topics": len(study.guide), "names": names, "lines": [[t.speaker, t.text] for t in lines if t.kind == "participant"]},
    )


def guide_text(study: Study) -> str:
    return "\n".join(f"{i}. {t.title}: {t.question}" for i, t in enumerate(study.guide, 1))


def analyze(
    study: Study, llm: LLM, turns: list[Turn], names: list[str], ratings_text: str, progress=None
) -> Analysis:
    """Write the findings, then check that every quote is real and supports the theme it's listed under."""
    analysis = _write_findings(study, llm, turns, names, ratings_text, progress)
    if progress:
        progress("Checking the evidence behind each theme")
    return check_evidence(study, llm, analysis)


def _write_findings(
    study: Study, llm: LLM, turns: list[Turn], names: list[str], ratings_text: str, progress=None
) -> Analysis:
    """Write the findings. Small studies get one pass over the full transcript. Large ones are
    analyzed group by group (in parallel), then combined, so no single call has to hold every
    transcript. Either way, every quote in the result is checked against the transcript."""
    groups = sorted({t.group for t in turns})
    by_group = {g: [t for t in turns if t.group == g] for g in groups}
    blocks = {g: f"[Group {g}]\n" + format_turns(by_group[g]) for g in groups}
    full = "\n\n".join(blocks.values())

    def user_for(transcript: str) -> str:
        return prompts.ANALYST_USER.format(
            objective=study.objective, about=study.about, ratings=ratings_text or "(this study had no private ratings)",
            guide=guide_text(study), transcript=transcript
        )

    if len(groups) == 1 or (len(full) <= ANALYST_SINGLE_PASS_CHARS and len(names) <= ANALYST_SINGLE_PASS_PEOPLE):
        return validate_quotes(_analyst_call(study, llm, user_for(full), turns, names), turns, names)

    def one_group(g: int) -> Analysis:
        if progress:
            progress(f"Analyst is reading group {g} of {len(groups)}")
        return validate_quotes(_analyst_call(study, llm, user_for(blocks[g]), by_group[g], names), by_group[g], names)

    per_group = parallel_map(one_group, groups, study.models.max_parallel_groups)
    if progress:
        progress("Analyst is combining the groups")
    findings = json.dumps(
        [
            {
                "group": g,
                **a.model_dump(exclude={"quotes_removed", "themes_removed", "themes"}),
                "themes": [
                    {
                        "id": f"{g}.{i}", "title": t.title, "description": t.description, "tone": t.tone,
                        "raised_by": len(t.people), "example": t.quotes[0].quote,
                    }
                    for i, t in enumerate(a.themes, 1)
                ],
            }
            for g, a in zip(groups, per_group)
        ],
        indent=1,
    )
    final = _analyst_call(
        study,
        llm,
        prompts.ANALYST_SYNTH_USER.format(
            objective=study.objective,
            about=study.about,
            n=len(groups),
            ratings=ratings_text or "(this study had no private ratings)",
            guide=guide_text(study),
            group_findings=findings,
        ),
        turns,
        names,
    )
    combined = validate_quotes(combine_quotes(final, dict(zip(groups, per_group))), turns, names)
    if not combined.themes:  # the ids came back wrong, so show each group's own strongest theme instead
        combined = combined.model_copy(update={"themes": [a.themes[0] for a in per_group if a.themes][:6]})
    final = combined
    return final.model_copy(update={"quotes_removed": final.quotes_removed + sum(a.quotes_removed for a in per_group)})
