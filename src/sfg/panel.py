"""Recruit participants from a file of people.

A panel is a CSV with one row per person: an id, any columns you like, and optionally a
`profile` column of free text about them. Participants are drawn as whole rows, so someone's
age, income, and attitudes stay together the way they were answered. Drawing each trait
separately from a distribution can't do that.

An optional YAML file with the same name (people.csv, people.yaml) says where the panel came from:

    name: Spring customer survey
    citation: Internal survey, March 2026, n = 412
    real_people: true
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from .config import BUILTIN_PANELS, PANEL_TYPES, PanelCategoryDim, PanelScaleDim, Range, Study

csv.field_size_limit(10_000_000)  # profile text can run to many thousands of characters

SEX_COLUMNS = ("sex", "gender")


class PanelError(ValueError):
    """The panel file can't supply what the study asks for."""


@dataclass
class PanelPerson:
    id: str
    values: dict[str, Any]  # panel column -> typed value, for the columns this study uses
    profile: str = ""
    sex: Optional[str] = None


@dataclass
class PanelFile:
    """A panel as stored on disk: every column, every value still text."""

    path: Path
    columns: list[str]
    rows: list[dict[str, str]]
    sha256: str
    name: str
    citation: str = ""
    real_people: Optional[bool] = None


@dataclass
class Panel:
    """The people in a panel who qualify for one study."""

    source: PanelFile
    people: list[PanelPerson]
    filters: str = ""
    incomplete: int = 0  # passed the filters but lack a value the study needs
    profile_chars: int = 0  # average profile length among those who qualify

    def recruit(self, n: int, rng: random.Random) -> list[PanelPerson]:
        """n different people, chosen at random."""
        if n > len(self.people):
            hint = f" with these filters: {self.filters}" if self.filters else ""
            raise PanelError(
                f"The study needs {n} participants, but only {len(self.people)} people in "
                f"{self.source.path.name} qualify{hint}. Loosen the filters or run fewer people."
            )
        return rng.sample(self.people, n)

    def info(self) -> dict[str, Any]:
        """What a report needs to say about the panel, so it can be redrawn without the file."""
        s = self.source
        return {
            "name": s.name,
            "citation": s.citation,
            "real_people": s.real_people,
            "file": s.path.name,
            "sha256": s.sha256,
            "size": len(s.rows),
            "eligible": len(self.people),
            "incomplete": self.incomplete,
            "filters": self.filters,
        }


def read_panel_file(path: str | Path) -> PanelFile:
    path = BUILTIN_PANELS.get(str(path), Path(path))
    if not path.is_file():
        raise PanelError(
            f"No panel file at {path}. Point panel.file at a CSV, or use us-adults for the people that come with the tool."
        )
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise PanelError(f"{path.name} isn't UTF-8 text. Save it again as 'CSV UTF-8'.") from None
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]
    if not rows:
        raise PanelError(f"{path.name} has no people in it.")
    about: dict[str, Any] = {}
    sidecar = path.with_suffix(".yaml")
    if sidecar.is_file():
        about = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
        if not isinstance(about, dict):
            raise PanelError(f"{sidecar.name} should hold name, citation and real_people.")
    return PanelFile(
        path=path,
        columns=list(reader.fieldnames or []),
        rows=rows,
        sha256=hashlib.sha256(raw).hexdigest(),
        name=str(about.get("name") or path.stem),
        citation=str(about.get("citation") or ""),
        real_people=about.get("real_people"),  # None when nobody has said
    )


def _number(text: str) -> Optional[float]:
    try:
        v = float(text.replace(",", "").replace("$", ""))
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return int(v) if v.is_integer() else v


def _matches(value: str, rule: Range | list) -> bool:
    if isinstance(rule, Range):
        v = _number(value)
        return v is not None and (rule.min is None or v >= rule.min) and (rule.max is None or v <= rule.max)
    return value.casefold() in {str(x).strip().casefold() for x in rule}


def _filter_text(where: dict[str, Range | list]) -> str:
    parts = []
    for column, rule in where.items():
        if isinstance(rule, Range):
            bounds = [f"at least {rule.min:g}"] if rule.min is not None else []
            bounds += [f"at most {rule.max:g}"] if rule.max is not None else []
            parts.append(f"{column} {' and '.join(bounds) or 'any number'}")
        else:
            parts.append(f"{column}: {' or '.join(str(x) for x in rule)}")
    return "; ".join(parts)


def _sex(row: dict[str, str]) -> Optional[str]:
    value = next((row[c] for c in row if c.casefold() in SEX_COLUMNS), "").casefold()
    if value in ("f", "female", "woman"):
        return "f"
    return "m" if value in ("m", "male", "man") else None


def load_panel(study: Study) -> Panel:
    """Read the study's panel and work out who qualifies. Fails before any model is called."""
    assert study.panel is not None
    spec = study.panel
    source = read_panel_file(spec.file)
    dims = [d for d in study.population if d.type in PANEL_TYPES]
    needed = [spec.id_column, *spec.where, *(d.column for d in dims)]
    missing = sorted({c for c in needed if c not in source.columns})
    if missing:
        raise PanelError(
            f"{source.path.name} has no column named {', '.join(missing)}. It has: {', '.join(source.columns)}"
        )
    ids = [r[spec.id_column] for r in source.rows]
    if "" in ids or len(set(ids)) != len(ids):
        raise PanelError(f"Every person in {source.path.name} needs their own value in the {spec.id_column} column.")
    for column, rule in spec.where.items():
        if isinstance(rule, list):
            known = {r[column].casefold() for r in source.rows}
            unknown = [str(x) for x in rule if str(x).strip().casefold() not in known]
            if unknown:
                seen = category_order({r[column] for r in source.rows if r[column]})
                raise PanelError(
                    f"Nobody in {source.path.name} has {column} = {', '.join(unknown)}. "
                    f"Values found: {', '.join(seen[:20])}"
                )

    people, incomplete = [], 0
    for row in source.rows:
        if not all(_matches(row[c], rule) for c, rule in spec.where.items()):
            continue
        values: dict[str, Any] = {}
        for d in dims:
            text = row[d.column]
            value = text if isinstance(d, PanelCategoryDim) else _number(text) if text else None
            if text and value is None:
                raise PanelError(f"{d.name}: expected a number in the {d.column} column, found '{text}'.")
            if isinstance(d, PanelScaleDim) and value is not None and not d.low <= value <= d.high:
                raise PanelError(
                    f"{d.name}: the {d.column} column holds {value}, outside the {d.low} to {d.high} scale in the study file."
                )
            values[d.column] = value
        if any(v in (None, "") for v in values.values()):
            incomplete += 1
            continue
        people.append(PanelPerson(row[spec.id_column], values, row.get(spec.profile_column, ""), _sex(row)))
    chars = round(sum(len(p.profile) for p in people) / len(people)) if people and spec.use_profile else 0
    return Panel(source, people, _filter_text(spec.where), incomplete, chars)


def category_order(values: Iterable[str]) -> list[str]:
    """Sort labels the way a person would: bands by size ('Less than $30,000' first), the rest A to Z."""

    def key(v: str):
        number = re.search(r"\d[\d,]*", v)
        if not number:
            return (1, 0, 0, v.casefold())
        below = re.match(r"\s*(less than|under|below|up to|<)", v, re.I)
        above = re.match(r"\s*(more than|over|above|>)", v, re.I)
        return (0, int(number.group().replace(",", "")), -1 if below else 1 if above else 0, v.casefold())

    return sorted(values, key=key)
