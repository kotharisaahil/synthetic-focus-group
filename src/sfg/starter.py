"""Write a new study file from a few plain answers, so nobody has to start from a blank page."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .panel import read_panel_file

MAX_GROUPS_IN_COLUMN = 8  # a column with more values than this is not a useful way to compare people
MAX_COLUMNS = 5


@dataclass
class Answers:
    objective: str
    topic: str
    stimulus: Optional[str] = None
    people: dict[str, float] = field(default_factory=dict)  # kinds of people -> share; empty when using a panel
    panel_file: Optional[str] = None  # "us-adults" or a path
    questions: list[str] = field(default_factory=list)


def parse_people(text: str) -> dict[str, float]:
    """Read 'nurses 60, doctors 40' (or just 'nurses, doctors') into shares that total 100."""
    found: dict[str, Optional[float]] = {}
    for part in (p.strip() for p in re.split(r"[,;\n]", text)):
        if not part:
            continue
        m = re.match(r"^(.*?)[\s:]+(\d+(?:\.\d+)?)\s*%?$", part)
        name, share = (m.group(1).strip(), float(m.group(2))) if m else (part, None)
        if name:
            found[name] = share
    if not found:
        raise ValueError("Name at least one kind of person, for example: nurses 60, doctors 40")
    given = [s for s in found.values() if s is not None]
    if given and len(given) != len(found):
        raise ValueError("Give a share for every kind of person, or for none of them.")
    if not given:
        given = [1.0] * len(found)
    total = sum(given)
    if total <= 0:
        raise ValueError("The shares need to add up to more than zero.")
    shares = [round(100 * s / total, 1) for s in given]
    shares[0] = round(shares[0] + 100 - sum(shares), 1)  # rounding goes to the first
    return dict(zip(found, shares))


def _q(text: str) -> str:
    """Any text as a safe one-line YAML string."""
    return json.dumps(" ".join(str(text).split()), ensure_ascii=False)


def _panel_columns(file: str) -> list[str]:
    """Columns worth comparing people by: filled in for everyone, with a handful of values."""
    if file == "us-adults":
        return ["age", "income", "employment", "household_size"]
    p = read_panel_file(file)
    picked = []
    for c in p.columns:
        values = {r[c] for r in p.rows}
        if c.casefold() not in ("id", "profile") and "" not in values and 2 <= len(values) <= MAX_GROUPS_IN_COLUMN:
            picked.append(c)
    return picked[:MAX_COLUMNS]


def _name(column: str) -> str:
    return re.sub(r"\W+", "_", column.strip().lower()).strip("_") or "column"


def _guide(a: Answers) -> list[tuple[str, str, list[str]]]:
    if a.questions:
        return [(f"Question {i}", q, []) for i, q in enumerate(a.questions, 1)]
    guide = [
        ("Where people are today", f"When it comes to {a.topic}, what does a normal week look like for you?",
         ["What takes the most effort?", "What do you do when it goes wrong?"]),
    ]
    if a.stimulus:
        guide += [
            ("First reaction", "You have read the description. What is your honest first reaction?",
             ["Which part stood out, good or bad?", "Who do you think this is for?"]),
            ("Concerns", "What would worry you about this in practice?",
             ["What have you seen before that makes you think so?"]),
            ("What would change your mind", "What would need to be different for you to feel better about it?",
             ["Which one change matters most?"]),
        ]
    else:
        guide += [
            ("What works and what doesn't", "What works for you today, and what gets in the way?",
             ["Can you give a recent example?"]),
            ("What should change", "If you could change one thing, what would it be?",
             ["Why that before anything else?", "What have you already tried?"]),
        ]
    return guide


def study_yaml(a: Answers) -> str:
    title = a.topic.strip().rstrip(".")
    title = title[:1].upper() + title[1:]
    out = [
        "# What you want to learn, and what the group is about",
        f"title: {_q(title)}",
        f"objective: {_q(a.objective)}",
        f"topic: {_q(a.topic)}",
    ]
    if a.stimulus:
        out.append(f"stimulus: {_q(a.stimulus)}      # what people react to")
    else:
        out.append("# stimulus: A draft policy, an idea, a message, a product...   (add this if there is something to react to)")
    out += ["# language: Spanish   (runs the whole session in another language)", "", "groups: 2", "group_size: 6", "seed: 1", ""]

    if a.panel_file:
        where = "real US adults that come with the tool" if a.panel_file == "us-adults" else "your own list"
        out += [f"# Who is in the room: {where}. See the columns with: sfg panel show {a.panel_file}",
                "panel:", f"  file: {_q(a.panel_file)}"]
        if a.panel_file == "us-adults":
            out += ["  # where:                    # only recruit people who match", "  #   age: [18-29, 30-49]"]
        out += ["", "population:"]
        for c in _panel_columns(a.panel_file):
            out += [f"  - name: {_name(c)}", f"    label: {_q(c.replace('_', ' '))}", "    type: panel_category", f"    column: {_q(c)}"]
        note = "Not in the list, so spread evenly around the middle. The report says it's an assumption."
    else:
        out += ["# Who is in the room. Shares must total 100. Add more traits the same way: age, experience, location...",
                "population:", "  - name: kind_of_person", "    label: who they are", "    type: categorical", "    options:"]
        out += [f"      {_q(k)}: {v:g}" for k, v in a.people.items()]
        note = "Gives people different starting points. Without a trait like this, AI participants tend to agree."
    out += [
        f"  # {note}",
        "  - name: openness_to_change",
        "    label: openness to change",
        "    type: scale",
        "    mean: 4",
        "    sd: 1.7",
        "    low_label: prefers things to stay the way they are",
        "    high_label: first to try a new way of doing things",
        "",
        "# Asked privately before and after the discussion, to show how opinions moved",
        "ratings:",
    ]
    if a.stimulus:
        out += ["  - id: support", "    label: Support", "    question: How do you feel about this overall?",
                "    low_label: strongly against it", "    high_label: strongly in favor of it"]
    else:
        out += ["  - id: how_it_is_going", "    label: How it is going",
                f"    question: {_q(f'How well are things working for you today when it comes to {a.topic}?')}",
                "    low_label: very badly", "    high_label: very well"]
    out += ["", "# What the moderator asks, in order. Probes are optional follow-ups.", "guide:"]
    for heading, question, probes in _guide(a):
        out += [f"  - title: {_q(heading)}", f"    question: {_q(question)}"]
        if probes:
            out += ["    probes:"] + [f"      - {_q(p)}" for p in probes]
        out.append("    max_turns: 8")
    out += ["", "models:", "  provider: anthropic      # or openai", ""]
    return "\n".join(out)


def write_study(a: Answers, path: Path) -> None:
    from .config import load_study

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(study_yaml(a), encoding="utf-8")
    load_study(path)  # a starter that doesn't load would be worse than none
