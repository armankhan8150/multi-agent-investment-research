"""
Retry wrapper for transient LLM provider errors
================================================
Gemini returns 503 UNAVAILABLE ("This model is currently experiencing high
demand") under load. Unwrapped, a single 503 anywhere in the run aborts the
whole crew -- several minutes of completed research thrown away because one
call landed during a spike.

This module retries the failing *call* with exponential backoff and jitter,
rather than restarting the crew.

Why patch the instance instead of subclassing:
    crewai.LLM.__new__ is a factory -- LLM("gemini/...") returns a
    provider-specific class, not an LLM. A subclass's methods would never be
    reached. LLM is also a pydantic model, so plain `llm.call = ...` raises
    ValueError('object has no field "call"'); object.__setattr__ bypasses
    pydantic's __setattr__ and the instance attribute then shadows the class
    method on normal lookup.

Usage:
    from resilient_llm import with_retry
    llm = with_retry(LLM(model=..., api_key=...))
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Substrings that mark an error as worth retrying. Matched against both the
# exception type name and its message, lowercased.
TRANSIENT_MARKERS: tuple[str, ...] = (
    "503", "500", "502", "504",
    "unavailable", "overloaded", "high demand", "capacity",
    "429", "rate limit", "ratelimit", "quota exceeded",
    "resource_exhausted", "resource exhausted",
    "timeout", "timed out", "deadline exceeded",
    "temporarily", "try again later", "please retry",
    "connection reset", "connection aborted", "remote end closed",
    "serviceunavailable", "internalservererror",
)

_PATCH_FLAG = "_crewai_retry_installed"


def is_transient(exc: BaseException) -> bool:
    """True if `exc` looks like a temporary provider-side failure.

    Deliberately matched on text: CrewAI routes through several provider SDKs
    and each raises its own exception types, so there is no common base class
    to catch. An auth error or a bad request contains none of these markers
    and so is re-raised immediately rather than retried four times.
    """
    haystack = f"{type(exc).__name__} {exc}".lower()
    return any(marker in haystack for marker in TRANSIENT_MARKERS)


def with_retry(
    llm: T,
    max_attempts: int = 5,
    base_delay: float = 3.0,
    max_delay: float = 60.0,
    announce: bool = True,
) -> T:
    """Install exponential-backoff retry on `llm.call`, returning `llm`.

    Args:
        llm:          a CrewAI LLM instance (any provider class).
        max_attempts: total attempts, including the first.
        base_delay:   seconds before the first retry; doubles each time.
        max_delay:    ceiling for a single wait.
        announce:     print a line per retry, so a console run shows progress
                      instead of appearing to hang.

    Non-transient errors propagate on the first failure. If the instance
    cannot be patched the original object is returned unchanged -- degraded,
    never broken.
    """
    if getattr(llm, _PATCH_FLAG, False):
        return llm

    original_call = llm.call  # bound method; survives the patch below

    def call_with_retry(*args: Any, **kwargs: Any) -> Any:
        for attempt in range(1, max_attempts + 1):
            try:
                return original_call(*args, **kwargs)
            except Exception as exc:
                if attempt >= max_attempts or not is_transient(exc):
                    raise

                delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                delay += random.uniform(0, delay * 0.25)  # jitter

                logger.warning(
                    "Transient LLM error (attempt %d/%d): %s - retrying in %.1fs",
                    attempt, max_attempts, exc, delay,
                )
                if announce:
                    print(
                        f"LLM temporarily unavailable "
                        f"(attempt {attempt}/{max_attempts}) - "
                        f"retrying in {delay:.0f}s..."
                    )
                time.sleep(delay)

        raise RuntimeError("retry loop exited without a result")  # unreachable

    try:
        object.__setattr__(llm, "call", call_with_retry)
        object.__setattr__(llm, _PATCH_FLAG, True)
    except Exception as exc:  # pragma: no cover - provider-specific
        logger.warning("Could not install LLM retry wrapper: %s", exc)

    return llm
