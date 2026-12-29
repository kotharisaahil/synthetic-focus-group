"""Personas: sampled attributes plus a model-written backstory."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from . import prompts
from .config import AnyScale, Study
from .llm import LLM, parallel_map
from .panel import Panel
from .sampling import Draw, assign_names, describe, draw_people, format_attr


@dataclass
class Persona:
    id: str
    name: str
    group: int
    attributes: dict[str, Any]
    temperature: float
    backstory: str = ""
    panel_id: Optional[str] = None  # which panel member this is, when recruited from a panel
    panel_profile: str = ""  # that person's own survey record, as text

    def system_prompt(self, study: Study) -> str:
        """Who this participant is. The group session and follow-up interviews share it."""
        return prompts.PARTICIPANT_SYSTEM.format(
            name=self.name,
            profile=self.profile(study),
            panel_profile=prompts.PANEL_PROFILE.format(text=self.panel_profile) if self.panel_profile else "",
            backstory=self.backstory,
            anchors=self.anchors(study),
            discussing=study.discussing,
        )

    def profile(self, study: Study) -> str:
        lines = [describe(d, self.attributes[d.name]) for d in study.population if not d.anchor]
        return "\n".join(f"- {line}" for line in lines) or "- (no descriptive attributes)"

    def anchors(self, study: Study) -> str:
        lines = [describe(d, self.attributes[d.name]) for d in study.population if d.anchor]
        return "\n".join(f"- {line}" for line in lines) or "- (none specified)"

    def summary(self, study: Study, limit: int = 3) -> str:
        """Short line for rosters and report cards, e.g. '41 · $58,200 · flexitarian'."""
        parts = [format_attr(d, self.attributes[d.name]) for d in study.population[:limit]]
        return " · ".join(parts)

    def meta(self, study: Study) -> dict[str, Any]:
        """Compact, JSON-safe description passed along with each call (used by logs and the mock)."""
        anchors = {}
        for d in study.population:
            if isinstance(d, AnyScale):
                anchors[d.name] = {"value": self.attributes[d.name], "low": d.low, "high": d.high}
            elif d.type in ("uniform", "normal", "lognormal", "panel_number"):
                anchors[d.name] = {"value": self.attributes[d.name]}
        return {
            "id": self.id,
            "name": self.name,
            "group": self.group,
            "numeric": anchors,
            "described": [describe(d, self.attributes[d.name]) for d in study.population],
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recruit(study: Study, rng: random.Random, panel: Optional[Panel] = None) -> tuple[list[Draw], list[str]]:
    """Who will be in the room, in seating order. Free: no model is called."""
    draws = draw_people(study, study.groups * study.group_size, rng, panel)
    return draws, assign_names(study.groups, study.group_size, rng, study.names, [d.sex for d in draws])


def build_personas(
    study: Study,
    llm: LLM,
    rng: random.Random,
    progress: Optional[Callable[[str], None]] = None,
    panel: Optional[Panel] = None,
) -> list[Persona]:
    draws, names = recruit(study, rng, panel)
    base_t = study.models.participant_temperature
    personas: list[Persona] = []
    for i, draw in enumerate(draws):
        group = i // study.group_size + 1
        # a small seeded temperature offset per person adds stylistic variety without chaos
        temp = round(min(1.0, max(0.0, base_t + rng.uniform(-0.1, 0.1))), 2)
        personas.append(
            Persona(
                id=f"G{group}-P{i % study.group_size + 1}",
                name=names[i],
                group=group,
                attributes=draw.attributes,
                temperature=temp,
                panel_id=draw.panel_id,
                panel_profile=draw.panel_profile,
            )
        )

    # Its own random stream, so adding this didn't change who gets recruited for a given seed.
    angle_rng = random.Random(f"{study.seed}-angles")
    angles: dict[str, str] = {}
    for g in range(study.groups):
        seats = personas[g * study.group_size : (g + 1) * study.group_size]
        angles.update(zip((p.id for p in seats), angle_rng.sample(prompts.BACKSTORY_ANGLES, len(seats))))

    def write_backstory(p: Persona) -> str:
        if progress:
            progress(f"Writing backstory for {p.name} ({p.id})")
        return llm.text(
            "backstory",
            prompts.BACKSTORY_SYSTEM + prompts.language_note(study.language, "the background"),
            prompts.BACKSTORY_USER.format(
                name=p.name,
                profile=p.profile(study),
                anchors=p.anchors(study),
                topic=study.topic,
                angle=angles[p.id],
                panel_profile=prompts.BACKSTORY_PANEL.format(text=p.panel_profile) if p.panel_profile else "",
            ),
            temperature=0.9,
            max_tokens=800,
            meta={"persona": p.meta(study)},
        )

    for p, story in zip(personas, parallel_map(write_backstory, personas, study.models.max_parallel_calls)):
        p.backstory = story
    return personas
