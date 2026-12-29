"""Study configuration: what is being tested, who is in the room, and what gets asked.

A study is a YAML file validated into the models below. Validation is strict on purpose:
a malformed population spec silently produces a meaningless sample, so it is better to
fail loudly before any model is called.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Population dimensions
# ---------------------------------------------------------------------------


class _DimBase(_Base):
    name: str = Field(description="Identifier, e.g. price_sensitivity")
    label: Optional[str] = Field(None, description="Human-readable label used in prompts")
    anchor: bool = Field(
        False,
        description="Anchored attributes are restated to the participant every turn as a fixed attitude.",
    )

    @property
    def display(self) -> str:
        return self.label or self.name.replace("_", " ")


class UniformDim(_DimBase):
    type: Literal["uniform"]
    min: float
    max: float
    integer: bool = True
    unit: Optional[str] = None

    @model_validator(mode="after")
    def _check(self):
        if self.min >= self.max:
            raise ValueError(f"{self.name}: min must be below max")
        return self


class NormalDim(_DimBase):
    type: Literal["normal"]
    mean: float
    sd: float = Field(gt=0)
    min: Optional[float] = None
    max: Optional[float] = None
    integer: bool = False
    unit: Optional[str] = None


class LognormalDim(_DimBase):
    """Right-skewed quantities such as income, specified in plain terms.

    Instead of log-space mu/sigma, give the typical (median) value and the value at which
    the top 10% begins. The sampler converts these to mu/sigma.
    """

    type: Literal["lognormal"]
    median: float = Field(gt=0)
    p90: float = Field(gt=0)
    integer: bool = True
    unit: Optional[str] = None

    @model_validator(mode="after")
    def _check(self):
        if self.p90 <= self.median:
            raise ValueError(f"{self.name}: p90 must be greater than median")
        return self


class CategoricalDim(_DimBase):
    type: Literal["categorical"]
    options: dict[str, float] = Field(description="Option label -> percent of population")

    @model_validator(mode="after")
    def _check(self):
        if len(self.options) < 2:
            raise ValueError(f"{self.name}: needs at least two options")
        if any(v < 0 for v in self.options.values()):
            raise ValueError(f"{self.name}: percentages cannot be negative")
        total = sum(self.options.values())
        if abs(total - 100) > 0.5:
            raise ValueError(f"{self.name}: option percentages sum to {total:g}, expected 100")
        return self


class AnyScale(_DimBase):
    """What every bounded attitude scale shares, whether it is sampled or read from a panel.

    The endpoint labels matter: they are how the language model learns what a 6 means.
    """

    low: int = 1
    high: int = 7
    low_label: str
    high_label: str
    anchor: bool = True

    @model_validator(mode="after")
    def _check_bounds(self):
        if self.low >= self.high:
            raise ValueError(f"{self.name}: low must be below high")
        return self


class ScaleDim(AnyScale):
    """An attitude on a bounded integer scale, e.g. price sensitivity from 1 to 7."""

    type: Literal["scale"]
    mean: float
    sd: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self):
        if not (self.low <= self.mean <= self.high):
            raise ValueError(f"{self.name}: mean must lie within the scale")
        return self


class PanelCategoryDim(_DimBase):
    """A category read from a panel column, e.g. region or employment."""

    type: Literal["panel_category"]
    column: str


class PanelNumberDim(_DimBase):
    """A number read from a panel column, e.g. years of experience."""

    type: Literal["panel_number"]
    column: str
    unit: Optional[str] = None


class PanelScaleDim(AnyScale):
    """An attitude score read from a panel column. Set low and high to match how it was asked."""

    type: Literal["panel_scale"]
    column: str


Dimension = Annotated[
    Union[
        UniformDim, NormalDim, LognormalDim, CategoricalDim, ScaleDim,
        PanelCategoryDim, PanelNumberDim, PanelScaleDim,
    ],
    Field(discriminator="type"),
]

PANEL_TYPES = ("panel_category", "panel_number", "panel_scale")
NUMERIC_TYPES = ("uniform", "normal", "lognormal", "scale", "panel_number", "panel_scale")


# ---------------------------------------------------------------------------
# Panel: a file of people to recruit from
# ---------------------------------------------------------------------------


class Range(_Base):
    min: Optional[float] = None
    max: Optional[float] = None


# Panels that come with the tool, by the name a study file uses for them.
BUILTIN_PANELS = {"us-adults": Path(__file__).parent / "data" / "us-adults.csv"}


class PanelSource(_Base):
    """A CSV with one row per person. Participants are drawn from it whole, so the traits that
    come from the panel keep the combinations found in the people who answered."""

    file: str = Field(description="Path to a CSV, or 'us-adults' for the people that come with the tool")
    id_column: str = "id"
    profile_column: str = Field("profile", description="Optional column of free text about the person")
    use_profile: bool = Field(True, description="Show participants their full profile text (more input tokens)")
    where: dict[str, Union[Range, list[Union[str, int, float]]]] = Field(
        default_factory=dict, description="Who qualifies: column -> allowed values, or {min, max}"
    )


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------


class Expectation(_Base):
    """A hypothesis the reliability check tests: this attribute should move this rating."""

    attribute: str
    direction: Literal["positive", "negative"]


class RatingItem(_Base):
    """A private rating collected from every participant before and after the discussion."""

    id: str
    label: Optional[str] = Field(None, description="Short name used in the report, e.g. 'Purchase intent'")
    question: str
    low: int = 1
    high: int = 7
    low_label: str
    high_label: str
    expect: list[Expectation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.low >= self.high:
            raise ValueError(f"rating {self.id}: low must be below high")
        return self

    @property
    def display(self) -> str:
        return self.label or self.id.replace("_", " ").capitalize()


class Topic(_Base):
    title: str
    question: str
    probes: list[str] = Field(default_factory=list)
    max_turns: int = Field(8, ge=2, le=30, description="Moderator action budget for this topic")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "anthropic": {
        "moderator": "claude-sonnet-5",
        "participant": "claude-haiku-4-5-20251001",
        "analyst": "claude-sonnet-5",
    },
    "openai": {
        "moderator": "gpt-6.2-sol",
        "participant": "gpt-6.1-terra",
        "analyst": "gpt-6.2-sol",
    },
    "mock": {"moderator": "mock", "participant": "mock", "analyst": "mock"},
}


class ModelConfig(_Base):
    provider: Literal["anthropic", "openai", "mock"] = "anthropic"
    moderator: Optional[str] = None
    participant: Optional[str] = None
    analyst: Optional[str] = None
    participant_temperature: float = Field(
        0.9, ge=0, le=1, description="Base temperature; each persona gets a small seeded offset"
    )
    max_parallel_calls: int = Field(
        4, ge=1, le=16, description="Independent calls (backstories, private ratings) run concurrently"
    )
    max_parallel_groups: int = Field(
        3, ge=1, le=16, description="Groups run as separate sessions at the same time"
    )

    def resolved(self, provider: Optional[str] = None) -> dict[str, str]:
        prov = provider or self.provider
        defaults = DEFAULT_MODELS[prov]
        # explicit model names only apply to the provider they were written for
        use_explicit = prov == self.provider
        return {
            role: (getattr(self, role) if use_explicit and getattr(self, role) else defaults[role])
            for role in ("moderator", "participant", "analyst")
        }


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------


class Study(_Base):
    title: str
    objective: str = Field(description="What the research needs to learn")
    topic: str = Field(
        description="What the group is about in plain words, e.g. 'getting to work' or 'milk for coffee at home'. "
        "Backstories use this instead of the stimulus, so personas aren't primed before the session.",
    )
    stimulus: Optional[str] = Field(
        None,
        description="Something to react to: an idea, a draft policy, a message, a product. "
        "Leave it out when the group is only talking about their experience.",
    )
    language: str = Field("English", description="Language the whole session is conducted in")
    names: Optional[list[str]] = Field(
        None,
        description="Optional pool of first names that fit the population (e.g. for a study in Japan). "
        "Defaults to a broad international list.",
    )
    panel: Optional[PanelSource] = Field(None, description="Recruit from a file of people instead of inventing them")
    population: list[Dimension]
    ratings: list[RatingItem] = Field(
        default_factory=list, description="Private questions asked before and after. Without any, the report has no before-and-after"
    )
    guide: list[Topic]
    groups: int = Field(1, ge=1, le=50)
    group_size: int = Field(6, ge=3, le=12)
    seed: int = 7
    models: ModelConfig = Field(default_factory=ModelConfig)
    benchmark: Optional[str] = Field(
        None, description="Optional CSV of human response distributions (item_id,value,share)"
    )

    @property
    def discussing(self) -> str:
        """What participants are told the session is about."""
        return self.stimulus or f"{self.topic}. There is nothing to evaluate: speak from your own experience."

    @property
    def about(self) -> str:
        """The same, as the moderator and the analyst need it."""
        if self.stimulus:
            return f"What participants are reacting to: {self.stimulus}"
        return f"Topic: {self.topic}. Participants are not reacting to anything; they are speaking from experience."

    @field_validator("guide")
    @classmethod
    def _guide_nonempty(cls, v):
        if not v:
            raise ValueError("discussion guide needs at least one topic")
        return v

    @model_validator(mode="after")
    def _cross_checks(self):
        names = [d.name for d in self.population]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate population dimension names: {sorted(dupes)}")
        if self.names is not None and len(set(self.names)) < self.group_size:
            raise ValueError(
                f"names: {len(set(self.names))} distinct names given, but each group needs {self.group_size}"
            )
        ids = [r.id for r in self.ratings]
        if len(ids) != len(set(ids)):
            raise ValueError("rating ids must be unique")
        from_panel = [d.name for d in self.population if d.type in PANEL_TYPES]
        if from_panel and self.panel is None:
            raise ValueError(f"{', '.join(from_panel)}: read from a panel, but the study has no panel section")
        if self.panel is not None and not from_panel:
            raise ValueError("the study has a panel, but no population attribute reads from it (use type: panel_category, panel_number or panel_scale)")
        by_name = {d.name: d for d in self.population}
        for item in self.ratings:
            for exp in item.expect:
                dim = by_name.get(exp.attribute)
                if dim is None:
                    raise ValueError(
                        f"rating {item.id}: expectation refers to unknown attribute '{exp.attribute}'"
                    )
                if dim.type not in NUMERIC_TYPES:
                    raise ValueError(
                        f"rating {item.id}: expectation attribute '{exp.attribute}' must be numeric"
                    )
        return self

    def dim(self, name: str):
        return next(d for d in self.population if d.name == name)


def load_study(path: str | Path) -> Study:
    """Load and validate a study YAML. Relative benchmark and panel paths resolve against the YAML file."""
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    study = Study.model_validate(data)
    if study.benchmark and not Path(study.benchmark).is_absolute():
        study.benchmark = str((path.parent / study.benchmark).resolve())
    if study.panel and study.panel.file not in BUILTIN_PANELS and not Path(study.panel.file).is_absolute():
        study.panel.file = str((path.parent / study.panel.file).resolve())
    return study
