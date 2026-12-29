"""Turn the public Twin-2K-500 dataset into a panel file.

Twin-2K-500 holds the answers of 2,058 US adults to about 500 questions. This reads the authors'
cleaned answer table, their question catalog, and their trait scores (about 6.5 MB in all) and
keeps, for each person, their demographics, five traits that matter for product research, and a
short profile written from their own answers.

Left out on purpose:
- The 40 purchase decisions. A participant who has seen their own answers can't be used to test
  whether the tool predicts them.
- Depression scores and cognitive test results, which have no place in a product discussion.

Questions are matched by ID and checked against their wording. If the dataset's format ever
changes, the import stops instead of writing a panel full of blanks.
"""

from __future__ import annotations

import csv
import json
import math
import re
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional

import yaml

from .panel import PanelError

DATASET = "LLM-Digital-Twin/Twin-2K-500"
FILES = {
    "answers": "question_catalog_and_human_response_csv/wave1_3_response.csv",
    "catalog": "question_catalog_and_human_response_csv/question_catalog.json",
    "scores_1": "raw_data/wave 1 scores.csv",
    "scores_3": "raw_data/wave 3 scores.csv",
}
CITATION = (
    "Toubia, Gui, Peng, Merlau, Li and Chen (2025), Twin-2K-500, Marketing Science 44(6). "
    "doi.org/10.1287/mksc.2025.0262. Data licensed CC BY 4.0; adapted into a panel file."
)

# panel column -> (question id, words its text must contain)
CHOICES = {
    "region": ("QID11", "part of the united states"),
    "sex": ("QID12", "assigned at birth"),
    "age": ("QID13", "how old are you"),
    "education": ("QID14", "highest level of schooling"),
    "race": ("QID15", "race or origin"),
    "citizen": ("QID16", "citizen of the united states"),
    "marital_status": ("QID17", "best describes you"),
    "religion": ("QID18", "present religion"),
    "religious_attendance": ("QID19", "attend religious services"),
    "political_party": ("QID20", "in politics today"),
    "income": ("QID21", "total family income"),
    "political_views": ("QID22", "political views"),
    "household_size": ("QID23", "live in your household"),
    "employment": ("QID24", "employment status"),
}
SPENDING = ("QID31", "spending habits")  # 1 = tightwad, 11 = spendthrift
OVERSPENDS = ("QID32", "trouble limiting their spending")
UNDERSPENDS = ("QID33", "trouble spending money")

# panel column -> the authors' score for it. Each is an average on a 1 to 5 scale.
TRAITS = {
    "green_values": "score_GREEN",
    "minimalism": "score_minimalism",
    "uniqueness": "score_CNFU-S",
    "maximizing": "score_maximization",
}
# Question sets whose strongest answers are quoted in the profile, found by their first statement.
STATEMENTS = ("products i use do not harm the environment", "i avoid accumulating lots of stuff")
PERSONALITY = {
    "score_extraversion": ("outgoing", "reserved"),
    "score_agreeableness": ("warm and trusting", "blunt and skeptical of people"),
    "score_conscientiousness": ("organized and careful", "spontaneous and loosely organized"),
    "score_openness": ("curious about new things", "attached to what they know"),
    "score_neuroticism": ("prone to worry", "calm under pressure"),
}

COLUMNS = ["id", *CHOICES, "spending_style", *TRAITS, "profile"]


def _clean(text: Any) -> str:
    text = re.sub(r"<[^>]*>", " ", str(text or "")).replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", text).strip()


class Catalog:
    """Looks up what each answer code means."""

    def __init__(self, entries: list[dict]):
        self.entries = entries
        self.by_id: dict[str, dict] = {}
        for e in entries:  # a few IDs are reused later for unrelated questions; the first is the survey item
            self.by_id.setdefault(e["QuestionID"], e)

    def question(self, qid: str, words: str) -> dict:
        q = self.by_id.get(qid)
        if not q or words not in _clean(q.get("QuestionText")).casefold():
            raise PanelError(f"Question {qid} is no longer about '{words}', so the dataset's format has changed. Nothing was written.")
        return q

    def matrix(self, first_statement: str) -> dict:
        for e in self.entries:
            if e.get("Rows") and first_statement in _clean(e["Rows"][0]).casefold():
                return e
        raise PanelError(f"Couldn't find the statements starting '{first_statement}', so the dataset's format has changed. Nothing was written.")


def _position(row: dict[str, str], column: str) -> Optional[int]:
    """Answers are stored as a position in the list of options, counting from 1. Some read '3.0'."""
    try:
        v = float(row.get(column) or "")
    except ValueError:
        return None
    return int(v) if math.isfinite(v) and v >= 1 else None


def _answer(row: dict[str, str], question: dict) -> str:
    i, options = _position(row, question["QuestionID"]), question["Options"]
    return _clean(options[i - 1]) if i and i <= len(options) else ""


def _score(row: Optional[dict[str, str]], column: str) -> Optional[float]:
    try:
        v = float((row or {}).get(column) or "")
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _percentile(value: float, everyone: list[float]) -> float:
    """Share of people below this value, counting ties as half."""
    return (bisect_left(everyone, value) + bisect_right(everyone, value)) / 2 / len(everyone)


def _profile(row: dict, said: dict[str, str], strong: list[str], personality: list[str]) -> str:
    out = []
    who = [row["race"] and f"race or origin: {row['race']}", row["marital_status"] and row["marital_status"].lower()]
    who += [row["education"] and f"education: {row['education']}", row["employment"] and row["employment"].lower()]
    out.append(f"Lives in the {row['region']}, age {row['age']}; " + "; ".join(w for w in who if w) + ".")
    if row["religion"]:
        out.append(f"Religion: {row['religion']}; attends services: {row['religious_attendance'].lower()}.")
    if row["political_party"]:
        out.append(f"Politics: {row['political_party']}, {row['political_views'].lower()}.")
    if row["spending_style"] != "":
        out.append(
            f"Rates their spending habits {row['spending_style']} on a scale from 1 (tightwad, finds it hard to spend) "
            "to 11 (spendthrift, finds it hard to hold back)."
        )
    if said["over"] and said["under"]:
        out.append(f"Has trouble limiting spending: {said['over'].lower()}. Has trouble making themselves spend: {said['under'].lower()}.")
    if personality:
        out.append("Compared with the other people surveyed: " + "; ".join(personality) + ".")
    if strong:
        out.append("Statements they felt strongly about:\n" + "\n".join(f"- {s}" for s in strong))
    return "\n".join(out)


def build_rows(answers: Iterable[dict], catalog: Catalog, scores_1: dict[str, dict], scores_3: dict[str, dict]) -> list[dict]:
    choices = {c: catalog.question(*spec) for c, spec in CHOICES.items()}
    spending, over, under = (catalog.question(*q) for q in (SPENDING, OVERSPENDS, UNDERSPENDS))
    matrices = [catalog.matrix(s) for s in STATEMENTS]
    everyone = {
        c: sorted(v for r in scores_1.values() if (v := _score(r, c)) is not None) for c in PERSONALITY
    }
    rows = []
    for a in answers:
        pid = a["pid"]
        one, three = scores_1.get(pid), scores_3.get(pid)
        row: dict[str, Any] = {"id": pid}
        for column, q in choices.items():
            answer = _answer(a, q)
            # region reads "South (TX, OK, ...)": the list of states only adds noise
            row[column] = answer.split(" (")[0] if column == "region" else answer
        row["spending_style"] = _position(a, spending["QuestionID"]) or ""
        for column, name in TRAITS.items():
            v = _score(one, name)
            v = _score(three, name) if v is None else v
            row[column] = "" if v is None else round(v, 1)

        personality = []
        for name, (high, low) in PERSONALITY.items():
            v = _score(one, name)
            if v is not None:
                p = _percentile(v, everyone[name])
                if p >= 0.7 or p <= 0.3:
                    personality.append(f"{'much ' if p >= 0.9 or p <= 0.1 else ''}more {high if p >= 0.7 else low} than most")
        strong = []
        for m in matrices:
            top = len(m["Columns"])
            for statement, column in zip(m["Rows"], m["csv_columns"]):
                v = _position(a, column)
                if v in (1, top):
                    strong.append(f"{'Strongly agrees' if v == top else 'Strongly disagrees'}: \"{_clean(statement)}\"")
        row["profile"] = _profile(row, {"over": _answer(a, over), "under": _answer(a, under)}, strong, personality)
        rows.append(row)
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_files(paths: dict[str, Path]) -> list[dict]:
    """Build panel rows from the four dataset files."""
    return build_rows(
        _read_csv(paths["answers"]),
        Catalog(json.loads(paths["catalog"].read_text(encoding="utf-8"))),
        {r["TWIN_ID"]: r for r in _read_csv(paths["scores_1"])},
        {r["TWIN_ID"]: r for r in _read_csv(paths["scores_3"])},
    )


def write_panel(rows: list[dict], out: Path, name: str = "Twin-2K-500") -> dict[str, float]:
    """Write the panel and its description. Returns the share of people with each column filled."""
    if not rows:
        raise PanelError("The dataset has no people in it.")
    filled = {c: mean(r[c] != "" for r in rows) for c in COLUMNS}
    broken = [c for c, share in filled.items() if share < 0.5]
    if broken:
        raise PanelError(
            f"Most people have no value for {', '.join(broken)}, so the dataset's format has probably changed. "
            "Nothing was written."
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    about = {"name": name, "citation": CITATION, "real_people": True}
    out.with_suffix(".yaml").write_text(yaml.safe_dump(about, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return filled


def download() -> dict[str, Path]:
    """Fetch the four files from Hugging Face. They are cached, so a second import is instant."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise PanelError('Downloading needs one more package: pip install -e ".[twins]"') from None
    return {key: Path(hf_hub_download(DATASET, name, repo_type="dataset")) for key, name in FILES.items()}
