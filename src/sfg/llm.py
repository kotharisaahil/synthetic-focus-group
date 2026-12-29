"""Provider adapters and a thin wrapper that logs every call and enforces JSON contracts."""

from __future__ import annotations

import inspect
import json
import os
import random
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# Which configured model each agent role uses.
ROLE_MODEL = {
    "backstory": "participant",
    "rating": "participant",
    "participant": "participant",
    "moderator": "moderator",
    "analyst": "analyst",
    "interview": "participant",
    "review": "analyst",
    "check": "analyst",
}

# OpenAI reasoning families: hidden reasoning consumes completion tokens and custom
# temperature is rejected.
REASONING_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")

# When a reply is cut off at its token limit, the next attempt doubles the limit, up to this.
MAX_TOKEN_CEILING = 32000

# Errors that retrying will not fix.
_FATAL_ERROR_HINTS = ("Authentication", "PermissionDenied", "NotFound", "BadRequest", "Invalid")


# New accounts are often held to a few calls a minute. Waiting is slow but works; failing loses the run.
RATE_LIMIT_WAIT = 20.0  # seconds, when the provider doesn't say how long
RATE_LIMIT_PATIENCE = 30 * 60.0  # give up on one call after this much waiting

# A laptop waking up, or wifi dropping, looks like a run of failed connections. Give it time to come back.
OFFLINE_WAIT = 15.0
OFFLINE_PATIENCE = 15 * 60.0


class LLMError(RuntimeError):
    pass


def rate_limit_wait(err: Exception) -> Optional[float]:
    """Seconds to wait if this error means "slow down", or None if it's some other problem."""
    if getattr(err, "status_code", None) != 429 and "RateLimit" not in type(err).__name__:
        return None
    headers = getattr(getattr(err, "response", None), "headers", None) or {}
    try:
        return min(max(float(headers.get("retry-after")), 1.0), 120.0)
    except (TypeError, ValueError):
        return RATE_LIMIT_WAIT


def rate_limit_text(err: Exception) -> str:
    """The limit in the provider's own terms, e.g. 'requests per min (RPM): 3', when it says."""
    m = re.search(r"on ([a-z ]+\([A-Z]+\)): Limit (\d+(?:,\d+)*)", str(err))
    return f"{m.group(1)}: {m.group(2)}" if m else ""


def daily_limit(err: Exception) -> bool:
    """A per-day cap won't clear in minutes, so there's no point waiting for it."""
    return rate_limit_wait(err) is not None and bool(re.search(r"per day|\b[RT]PD\b", str(err)))


def connection_lost(err: Exception) -> bool:
    return isinstance(err, (ConnectionError, TimeoutError)) or type(err).__name__ in ("APIConnectionError", "APITimeoutError")


def out_of_credit(err: Exception) -> bool:
    """OpenAI reports an empty account with the same status as a rate limit. Waiting won't help."""
    return getattr(err, "code", None) == "insufficient_quota" or "insufficient_quota" in str(err)


class Provider(Protocol):
    name: str

    def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, str]],
        temperature: Optional[float],
        max_tokens: int,
        meta: dict[str, Any],
    ) -> "str | tuple[str, dict[str, int]]": ...
    # Return the reply text, or (text, {"input": n, "output": n}) when token usage is known.


class AnthropicProvider:
    name = "anthropic"

    def __init__(self) -> None:
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - depends on environment
            raise LLMError("Install the Anthropic SDK: pip install 'synthetic-focus-group[anthropic]'") from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set (see .env.example)")
        self._client = anthropic.Anthropic(max_retries=0)  # LLM retries, so it can see and report rate limits
        # Recent SDK versions (1.x) removed the temperature parameter from messages.create.
        # Check once instead of failing on every call.
        self.supports_temperature = "temperature" in inspect.signature(self._client.messages.create).parameters

    def complete(self, *, model, system, messages, temperature, max_tokens, meta):  # pragma: no cover
        kwargs: dict[str, Any] = dict(model=model, system=system, messages=messages, max_tokens=max_tokens)
        if temperature is not None and self.supports_temperature:
            kwargs["temperature"] = temperature
        resp = self._client.messages.create(**kwargs)
        # Only text blocks are the answer; models may also return reasoning ("thinking") blocks,
        # which count toward max_tokens but are not part of the reply.
        text = "".join(
            getattr(block, "text", "") for block in resp.content if getattr(block, "type", None) == "text"
        ).strip()
        u = getattr(resp, "usage", None)
        usage = {
            "input": getattr(u, "input_tokens", 0) or 0,
            "output": getattr(u, "output_tokens", 0) or 0,
            "truncated": getattr(resp, "stop_reason", None) == "max_tokens",
        }
        return text, usage


class OpenAIProvider:
    name = "openai"

    def __init__(self) -> None:
        try:
            import openai
        except ImportError as e:  # pragma: no cover
            raise LLMError("Install the OpenAI SDK: pip install 'synthetic-focus-group[openai]'") from e
        if not os.environ.get("OPENAI_API_KEY"):
            raise LLMError("OPENAI_API_KEY is not set (see .env.example)")
        self._client = openai.OpenAI(max_retries=0)  # LLM retries, so it can see and report rate limits

    def complete(self, *, model, system, messages, temperature, max_tokens, meta):  # pragma: no cover
        reasoning = model.startswith(REASONING_PREFIXES)
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=[{"role": "system", "content": system}, *messages],
            max_completion_tokens=max_tokens * (6 if reasoning else 1),
        )
        if temperature is not None and not reasoning:
            kwargs["temperature"] = temperature
        resp = self._client.chat.completions.create(**kwargs)
        u = getattr(resp, "usage", None)
        usage = {
            "input": getattr(u, "prompt_tokens", 0) or 0,
            "output": getattr(u, "completion_tokens", 0) or 0,
            "truncated": resp.choices[0].finish_reason == "length",
        }
        return (resp.choices[0].message.content or "").strip(), usage


def parallel_map(fn: Callable[[Any], Any], items: list[Any], workers: int) -> list[Any]:
    """Map in a thread pool, preserving input order. Used for calls that don't depend on each other."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        out = list(pool.map(fn, items))
    except KeyboardInterrupt:  # leave now; calls may be waiting minutes for a rate limit
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    except BaseException:  # let calls already under way finish and be logged, but start no more
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown()
    return out


def make_provider(name: str) -> Provider:
    if name == "anthropic":
        return AnthropicProvider()
    if name == "openai":
        return OpenAIProvider()
    if name == "mock":
        from .mock import MockProvider

        return MockProvider()
    raise LLMError(f"unknown provider '{name}'")


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------


def extract_json(text: str) -> Any:
    """Pull the first complete JSON object out of a model reply.

    Handles code fences and prose before or after the object, and braces inside strings.
    """
    if not text or "{" not in text:
        raise ValueError("no JSON object found in reply")
    cleaned = re.sub(r"```(?:json)?", "", text)
    start = cleaned.index("{")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start : i + 1])
    raise ValueError("unterminated JSON object in reply")


def _short(err: Exception, limit: int = 300) -> str:
    msg = str(err).replace("\n", " ")
    return msg if len(msg) <= limit else msg[:limit] + "..."


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------


@dataclass
class CallRecord:
    role: str
    model: str
    system: str
    messages: list[dict[str, str]]
    response: str
    latency_ms: int
    meta: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_calls(path: "os.PathLike[str] | str") -> list[dict[str, Any]]:
    """The calls logged by a run. A line cut short when the run was killed is skipped."""
    calls = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                calls.append(json.loads(line))
            except ValueError:
                continue
    return calls


def _request_key(role: str, model: str, system: str, messages: list[dict[str, str]], max_tokens: Any) -> str:
    return json.dumps([role, model, system, messages, max_tokens])


class LLM:
    """Routes each agent role to its model, retries transient failures, and logs every call."""

    def __init__(
        self,
        provider: Provider,
        models: dict[str, str],
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 4,
        log_path: "Optional[os.PathLike[str] | str]" = None,
        earlier_calls: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self.provider = provider
        self.models = models
        self.calls: list[CallRecord] = []
        self._lock = threading.Lock()
        self._log_path = log_path  # when set, every call is appended here as it happens
        self._sleep = sleep
        self._max_attempts = max_attempts
        self.slowed = 0  # how many times the provider asked us to slow down
        self.on_slowed: Optional[Callable[[str], None]] = None  # called the first time, with the limit if known
        self.on_offline: Optional[Callable[[], None]] = None  # called the first time the connection drops
        self._offline = False
        # Resuming: the same request gets the reply it got before, so a run picks up where it stopped.
        self.reused = 0
        self._earlier: dict[str, deque[dict[str, Any]]] = {}
        for c in earlier_calls or []:
            key = _request_key(c["role"], c["model"], c["system"], c["messages"], c["meta"].get("max_tokens"))
            self._earlier.setdefault(key, deque()).append(c)

    def usage(self) -> dict[str, dict[str, int]]:
        """Token totals per model, e.g. {"claude-haiku-...": {"calls": 180, "input": ..., "output": ...}}."""
        totals: dict[str, dict[str, int]] = {}
        with self._lock:
            for c in self.calls:
                t = totals.setdefault(c.model, {"calls": 0, "input": 0, "output": 0})
                t["calls"] += 1
                t["input"] += c.usage.get("input", 0)
                t["output"] += c.usage.get("output", 0)
        return totals

    def asked_again(self) -> int:
        """How many calls were repeats, because the first reply was empty, cut off, or not in the right format."""
        with self._lock:
            return sum(1 for c in self.calls if c.meta.get("attempt", 0) > 0)

    def model_for(self, role: str) -> str:
        return self.models[ROLE_MODEL[role]]

    def _call(self, role, system, messages, temperature, max_tokens, meta) -> tuple[str, bool]:
        """One provider call with retries for transient errors. Returns (text, truncated)."""
        model = self.model_for(role)
        with self._lock:
            again = self._earlier.get(_request_key(role, model, system, list(messages), max_tokens))
            if again:
                self.reused += 1
                old = CallRecord(**again.popleft())
                self.calls.append(old)
                return old.response, bool(old.usage.get("truncated"))
        last: Optional[Exception] = None
        attempt, waited, offline = 0, 0.0, 0.0
        while attempt < self._max_attempts:
            t0 = time.perf_counter()
            try:
                reply = self.provider.complete(
                    model=model,
                    system=system,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    meta={**(meta or {}), "role": role},
                )
            except LLMError:
                raise
            except Exception as e:  # provider SDK errors
                last = e
                if out_of_credit(e):
                    raise LLMError(f"Your {self.provider.name} account has no API credit left. Add some, then run this again.") from e
                if daily_limit(e):
                    raise LLMError(
                        f"Your {self.provider.name} account has used up its limit for the day ({rate_limit_text(e) or _short(e)})."
                    ) from e
                wait = rate_limit_wait(e)
                if wait is not None and waited < RATE_LIMIT_PATIENCE:
                    with self._lock:
                        self.slowed += 1
                        first = self.slowed == 1
                    if first and self.on_slowed:
                        self.on_slowed(rate_limit_text(e))
                    # spread out calls that were turned away together, so they don't all return at once
                    wait += random.uniform(0, wait / 4)
                    self._sleep(wait)
                    waited += wait
                    continue  # being asked to wait doesn't use up an attempt
                if connection_lost(e) and offline < OFFLINE_PATIENCE:
                    with self._lock:
                        first, self._offline = not self._offline, True
                    if first and self.on_offline:
                        self.on_offline()
                    self._sleep(OFFLINE_WAIT)
                    offline += OFFLINE_WAIT
                    continue
                attempt += 1
                if any(h in type(e).__name__ for h in _FATAL_ERROR_HINTS):
                    raise LLMError(f"{role} call failed: {_short(e)}") from e
                if attempt < self._max_attempts:
                    self._sleep(min(30, 3 * 2 ** (attempt - 1)))  # 3s, 6s, 12s: enough to ride out a rate limit
                continue
            out, usage = reply if isinstance(reply, tuple) else (reply, {})
            record = CallRecord(
                    role=role,
                    model=model,
                    system=system,
                    messages=list(messages),
                    response=out,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    meta={**(meta or {}), "max_tokens": max_tokens},
                    usage=dict(usage),
                )
            with self._lock:
                self.calls.append(record)
                if self._log_path:
                    with open(self._log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record.to_dict(), default=str) + "\n")
            return out, bool(usage.get("truncated"))
        raise LLMError(f"{role} call failed after {self._max_attempts} attempts: {_short(last)}")

    def text(self, role, system, user, *, temperature=None, max_tokens=500, meta=None, retries: int = 2) -> str:
        """Single-turn plain-text reply. See `chat`."""
        return self.chat(
            role, system, [{"role": "user", "content": user}],
            temperature=temperature, max_tokens=max_tokens, meta=meta, retries=retries,
        )

    def chat(self, role, system, messages, *, temperature=None, max_tokens=500, meta=None, retries: int = 2) -> str:
        """Plain-text reply to a conversation. Empty replies are retried; replies cut off at the
        token limit are retried with double the limit (models can spend their budget on hidden
        reasoning)."""
        budget, out = max_tokens, ""
        for attempt in range(retries + 1):
            out, truncated = self._call(role, system, list(messages), temperature, budget, {**(meta or {}), "attempt": attempt})
            out = (out or "").strip()
            if out and not truncated:
                return out
            if truncated:
                budget = min(budget * 2, MAX_TOKEN_CEILING)
        if out:  # a reply cut short is better than stopping the whole session
            return out
        raise LLMError(f"{role}: empty reply after {retries + 1} attempts")

    def json(
        self,
        role: str,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: Optional[float] = None,
        max_tokens: int = 800,
        meta: Optional[dict] = None,
        retries: int = 2,
    ) -> T:
        """Ask for JSON matching `schema`.

        A reply cut off at the token limit (or empty) is retried with double the limit. A complete
        reply that fails validation is shown back to the model with the error, and it tries again.
        """
        messages = [{"role": "user", "content": user}]
        budget = max_tokens
        last: Optional[Exception] = None
        for attempt in range(retries + 1):
            raw, truncated = self._call(role, system, messages, temperature, budget, {**(meta or {}), "attempt": attempt})
            if truncated or not raw.strip():
                last = ValueError("reply was cut off at the token limit" if truncated else "empty reply")
                if truncated:
                    budget = min(budget * 2, MAX_TOKEN_CEILING)
                continue
            try:
                return schema.model_validate(extract_json(raw))
            except (ValueError, ValidationError) as e:
                last = e
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"That reply could not be used ({_short(e)}). "
                        "Reply again with valid JSON only, in exactly the requested format.",
                    },
                ]
        raise LLMError(f"{role}: no valid JSON after {retries + 1} attempts: {_short(last)}")
