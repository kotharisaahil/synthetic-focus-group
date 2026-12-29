"""Estimate what a run will cost before it starts, and work out what it did cost after.

The estimate rehearses one group offline, with replies padded to the length real models write,
and measures every prompt that would have been sent. Checked against two recorded live runs, one
per provider (see tests/test_cost.py), so treat it as a range, not a quote.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Optional

from .config import Study
from .llm import LLM, REASONING_PREFIXES, ROLE_MODEL
from .mock import MockProvider

PRICES_CHECKED = "December 27, 2026"

# US dollars per million tokens (input, output), at list price. The longest matching prefix wins.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5": (2.00, 10.00),  # also 5.5 and 5.6
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5-6": (4.00, 20.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
}

CHARS_PER_TOKEN = 3.4  # measured on recorded runs; newer Claude tokenizers run a little under 4
REPLY_CHARS = 300  # a typical spoken turn in live runs
# Tokens each kind of reply uses, including JSON wrapping and short hidden reasoning.
OUTPUT_TOKENS = {"backstory": 130, "rating": 55, "participant": 85, "moderator": 150, "check": 150}
ANALYST_OUTPUT = (1300, 0.15, 5000)  # tokens: at least this, plus this share of what it reads, up to this
LOW_OUTPUT = {"moderator": 40}  # models that answer the moderator's short questions without thinking first


def price_of(model: str) -> Optional[tuple[float, float]]:
    match = max((p for p in PRICES if model.startswith(p)), key=len, default=None)
    return PRICES[match] if match else None


def actual_cost(usage: dict[str, dict[str, int]]) -> Optional[float]:
    """Dollars for recorded token usage, or None if any model's price isn't known."""
    total = 0.0
    for model, u in usage.items():
        price = price_of(model)
        if price is None:
            return None
        total += (u["input"] * price[0] + u["output"] * price[1]) / 1e6
    return total


class _Rehearsal(MockProvider):
    """The offline provider, with replies as long as a real model's."""

    def _padded(self, text: str, meta: dict) -> str:
        # Vary the length per call so the total is realistic without being uniform.
        want = random.Random(f"{meta.get('turn_index')}-{len(text)}").randint(REPLY_CHARS - 80, REPLY_CHARS + 80)
        return text + " " + "x" * max(0, want - len(text))

    def _participant(self, meta: dict) -> str:
        return self._padded(super()._participant(meta), meta)

    def _moderator(self, meta: dict) -> str:
        action = json.loads(super()._moderator(meta))
        action["text"] += " " + "x" * max(0, 220 - len(action["text"]))
        return json.dumps(action)

    def _backstory(self, meta: dict) -> str:
        return super()._backstory(meta) + "x" * 250


@dataclass
class Estimate:
    calls: int
    tokens: dict[str, dict[str, int]]  # model -> {"input", "output"}
    dollars: Optional[float]

    def text(self) -> str:
        size = f"about {self.calls:,} model calls and {sum(t['input'] for t in self.tokens.values()):,} input tokens"
        if self.dollars is None:
            unknown = ", ".join(m for m in self.tokens if price_of(m) is None)
            return f"{size}. No price on file for {unknown}, so check your provider's price list."
        low, high = self.dollars * 0.7, self.dollars * 1.5
        return f"roughly ${max(low, 0.01):.2f} to ${max(high, 0.02):.2f} ({size})"


def estimate(study: Study, provider: str) -> Estimate:
    from .session import estimate_calls, run_study

    # One group is enough: groups are alike, and only the analyst sees them all.
    one = study.model_copy(update={"groups": 1, "benchmark": None})
    llm = LLM(_Rehearsal(), {"moderator": "m", "participant": "p", "analyst": "a"})
    run_study(one, llm)
    models = study.models.resolved(provider)
    tokens: dict[str, dict[str, int]] = {}
    for c in llm.calls:
        model = models[ROLE_MODEL[c.role]]
        t = tokens.setdefault(model, {"input": 0, "output": 0})
        chars = len(c.system) + sum(len(m["content"]) for m in c.messages)
        t["input"] += round(chars / CHARS_PER_TOKEN) * study.groups
        read = chars / CHARS_PER_TOKEN
        if c.role == "analyst":
            base, share, cap = ANALYST_OUTPUT
            wrote = min(base + share * read, cap)
        elif model.startswith(REASONING_PREFIXES):
            wrote = LOW_OUTPUT.get(c.role, OUTPUT_TOKENS[c.role])
        else:
            wrote = OUTPUT_TOKENS[c.role]
        # Up to 3 groups share one analysis; beyond that each group gets its own, plus a summary.
        repeats = 1 if c.role == "analyst" and study.groups <= 3 else study.groups
        t["output"] += round(wrote * repeats)
    return Estimate(estimate_calls(study)["total"], tokens, actual_cost(tokens))
