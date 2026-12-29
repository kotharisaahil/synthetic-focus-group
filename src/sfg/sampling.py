"""Draw participants from the study's population spec.

Every attribute is drawn locally with a seeded RNG. The language model is never asked to
"pick a diverse person": models asked to do that tend to produce the same few archetypes,
so the composition of the sample would stop matching the spec. Here the spec is the law
and the model only fills in texture (the backstory).

Two sources can be mixed in one study:
- Attributes with a distribution are filled by quota, so even a panel of 12 matches the shares
  and spread in the study file.
- Attributes read from a panel come from whole people, so they keep the combinations found there.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Optional

from .config import (
    PANEL_TYPES,
    AnyScale,
    CategoricalDim,
    LognormalDim,
    NormalDim,
    ScaleDim,
    Study,
    UniformDim,
)
from .panel import Panel, load_panel

Z90 = 1.2815515655446004  # standard normal quantile at the 90th percentile

FIRST_NAMES = [
    "Maya", "Jonah", "Priya", "Marcus", "Elena", "Daniel", "Aisha", "Tom", "Sofia", "Kenji",
    "Grace", "Omar", "Lucia", "Ben", "Nadia", "Carlos", "Hannah", "Devon", "Mei", "Samuel",
    "Rosa", "Arjun", "Claire", "Tariq", "Ingrid", "Luis", "Keisha", "Pavel", "Amara", "Owen",
    "Yuki", "Rachel", "Mateo", "Leah", "Andre", "Fatima", "Colin", "Ana", "Dmitri", "Joy",
    "Aaron", "Bianca", "Chidi", "Dana", "Emeka", "Farah", "Gabriel", "Hiro", "Isabel", "Jamal",
    "Kavya", "Liam", "Marta", "Nikhil", "Olivia", "Paolo", "Quinn", "Rahul", "Sana", "Theo",
    "Uma", "Victor", "Wen", "Ximena", "Yusuf", "Zara", "Adele", "Bruno", "Camila", "Diego",
    "Esther", "Felix", "Gemma", "Hector", "Imani", "Jasper", "Kofi", "Lena", "Malik", "Noor",
    "Oscar", "Pia", "Rafael", "Selin", "Tobias", "Valentina", "Wesley", "Yara", "Zoe", "Ahmed",
    "Beatriz", "Connor", "Deepa", "Eli", "Freya", "Gustavo", "Hana", "Ivan", "Jin", "Kira",
]


def lognormal_params(median: float, p90: float) -> tuple[float, float]:
    """Convert (median, 90th percentile) to log-space (mu, sigma)."""
    mu = math.log(median)
    sigma = math.log(p90 / median) / Z90
    return mu, sigma


def value_at(dim, u: float) -> Any:
    """The value found a fraction `u` of the way through the dimension's distribution."""
    u = min(max(u, 1e-9), 1 - 1e-9)
    if isinstance(dim, CategoricalDim):
        target, running = u * sum(dim.options.values()), 0.0
        for label, share in dim.options.items():
            running += share
            if target < running:
                return label
        return next(k for k in reversed(dim.options) if dim.options[k] > 0)
    if isinstance(dim, ScaleDim):
        v = int(round(NormalDist(dim.mean, dim.sd).inv_cdf(u)))
        return max(dim.low, min(dim.high, v))
    if isinstance(dim, UniformDim):
        v = dim.min + u * (dim.max - dim.min)
    elif isinstance(dim, NormalDim):
        v = NormalDist(dim.mean, dim.sd).inv_cdf(u)
        if dim.min is not None:
            v = max(dim.min, v)
        if dim.max is not None:
            v = min(dim.max, v)
    elif isinstance(dim, LognormalDim):
        mu, sigma = lognormal_params(dim.median, dim.p90)
        v = math.exp(NormalDist(mu, sigma).inv_cdf(u))
    else:
        raise TypeError(f"unsupported dimension type: {type(dim).__name__}")
    return int(round(v)) if dim.integer else round(v, 2)


def draw_value(dim, rng: random.Random) -> Any:
    """One independent draw."""
    return value_at(dim, rng.random())


def quota_draws(dim, n: int, rng: random.Random) -> list[Any]:
    """n draws that match the distribution as closely as n people can.

    People are spaced evenly through the distribution from a random starting point, then
    shuffled. A category meant to be 55% of the population gets 6 or 7 of 12 seats, never 3,
    and gets exactly 55% on average. Each dimension is shuffled separately, so no two
    attributes are tied together.
    """
    start = rng.random()
    values = [value_at(dim, (i + start) / n) for i in range(n)]
    rng.shuffle(values)
    return values


@dataclass
class Draw:
    """One recruited participant, before they get a name and a backstory."""

    attributes: dict[str, Any]
    panel_id: Optional[str] = None
    panel_profile: str = ""
    sex: Optional[str] = None  # "f" or "m" when the panel records it; used only to pick a name


def draw_people(study: Study, n: int, rng: random.Random, panel: Optional[Panel] = None) -> list[Draw]:
    """Recruit n participants. Pass a loaded panel to avoid reading its file again."""
    if study.panel and panel is None:
        panel = load_panel(study)
    recruits = panel.recruit(n, rng) if panel else [None] * n
    quotas = {d.name: quota_draws(d, n, rng) for d in study.population if d.type not in PANEL_TYPES}
    people = []
    for i, person in enumerate(recruits):
        attrs = {d.name: quotas[d.name][i] if d.name in quotas else person.values[d.column] for d in study.population}
        if person is None:
            people.append(Draw(attrs))
        else:
            people.append(Draw(attrs, person.id, person.profile if study.panel.use_profile else "", person.sex))
    return people


def sample_population(study: Study, n: int, rng: random.Random) -> list[dict]:
    """The attributes of n recruited participants."""
    return [p.attributes for p in draw_people(study, n, rng)]


# Used only when a panel records sex, so a real 65-year-old man isn't introduced as "Rosa".
MALE_NAMES = set(
    "Jonah Marcus Daniel Tom Kenji Omar Ben Carlos Samuel Arjun Tariq Luis Pavel Owen Mateo Andre Colin "
    "Dmitri Aaron Chidi Emeka Gabriel Hiro Jamal Liam Nikhil Paolo Rahul Theo Victor Yusuf Bruno Diego "
    "Felix Hector Jasper Kofi Malik Oscar Rafael Tobias Wesley Ahmed Connor Eli Gustavo Ivan".split()
)
NEUTRAL_NAMES = {"Devon", "Yuki", "Quinn", "Noor", "Jin", "Wen"}


def _name_fits(name: str, sex: str | None) -> bool:
    return sex is None or name in NEUTRAL_NAMES or (name in MALE_NAMES) == (sex == "m")


def assign_names(
    groups: int,
    group_size: int,
    rng: random.Random,
    pool: list[str] | None = None,
    sexes: list[str | None] | None = None,
) -> list[str]:
    """Names for every participant, in group order.

    First names never repeat within a group, so "Maya" is always unambiguous in the room.
    Across groups a first name is reused only once the pool runs out, and then a last initial
    keeps the full name unique for the whole study.

    `sexes` (one entry per participant) applies only to the built-in names, not to your own pool.
    """
    if pool or not sexes:
        sexes = [None] * (groups * group_size)
    base = list(dict.fromkeys(pool or FIRST_NAMES))  # de-duplicate, keep order
    if len(base) < group_size:
        raise ValueError(f"name pool has {len(base)} names but groups have {group_size} people")
    shuffled = base[:]
    rng.shuffle(shuffled)
    used_full: set[str] = set()
    uses: dict[str, int] = {}
    out: list[str] = []
    cursor = 0
    for _ in range(groups):
        in_group: set[str] = set()
        for _ in range(group_size):
            # least-used first name not already in this group
            candidates = sorted(
                (n for n in shuffled if n not in in_group and _name_fits(n, sexes[len(out)])),
                key=lambda n: (uses.get(n, 0), (shuffled.index(n) - cursor) % len(shuffled)),
            )
            first = candidates[0]
            cursor = (shuffled.index(first) + 1) % len(shuffled)
            name = first
            if name in used_full:
                for letter in "ABCDEFGHJKLMNPRSTVWY":
                    name = f"{first} {letter}."
                    if name not in used_full:
                        break
            uses[first] = uses.get(first, 0) + 1
            used_full.add(name)
            in_group.add(first)
            out.append(name)
    return out


def format_value(dim, value: Any) -> str:
    unit = getattr(dim, "unit", None)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if unit and unit.upper() in ("USD", "$"):
        return f"${value:,.0f}"
    if isinstance(value, (int, float)) and abs(value) >= 10_000:
        value = f"{value:,.0f}"  # 54,941 MXN rather than 54941 MXN
    return f"{value} {unit}" if unit else str(value)


def format_attr(dim, value: Any) -> str:
    """How one person's value is shown in tables and cards: scale values carry their range."""
    if isinstance(dim, AnyScale):
        return f"{value} of {dim.high}"
    return format_value(dim, value)


def format_range(dim, low: Any, high: Any) -> str:
    """'22 to 60 years old' or '$20,000 to $90,000' (currency repeats, other units don't)."""
    unit = getattr(dim, "unit", None)
    if unit and unit.upper() in ("USD", "$"):
        return f"{format_value(dim, low)} to {format_value(dim, high)}"
    lo = int(low) if isinstance(low, float) and low.is_integer() else low
    return f"{lo} to {format_value(dim, high)}"


def describe(dim, value: Any) -> str:
    """One line a language model can interpret without guessing what a number means."""
    if isinstance(dim, AnyScale):
        return (
            f"{dim.display}: {value} on a {dim.low} to {dim.high} scale "
            f"({dim.low} = {dim.low_label}, {dim.high} = {dim.high_label})"
        )
    return f"{dim.display}: {format_value(dim, value)}"
