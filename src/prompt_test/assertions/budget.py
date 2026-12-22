"""Budget and performance assertions: ``max_tokens``, ``max_latency_ms``, ``max_cost``,
``word_count``, and ``char_count``."""

from __future__ import annotations

from typing import Literal

from prompt_test.assertions.base import Assertion
from prompt_test.types import AssertionResult, PromptResponse

TokenKind = Literal["total", "prompt", "completion"]


def max_tokens(limit: int, *, kind: TokenKind = "total") -> Assertion:
    """Assert that token usage of *kind* does not exceed *limit*."""
    if limit < 0:
        msg = f"Token limit must be >= 0, got {limit}."
        raise ValueError(msg)
    kind_str: str = kind
    if kind_str not in ("total", "prompt", "completion"):
        msg = f"Invalid token kind {kind!r}; expected 'total', 'prompt', or 'completion'."
        raise ValueError(msg)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        if kind == "prompt":
            actual = response.usage.prompt_tokens
        elif kind == "completion":
            actual = response.usage.completion_tokens
        else:
            actual = response.usage.total_tokens

        passed = actual <= limit
        return AssertionResult(
            name="max_tokens",
            passed=passed,
            score=float(actual),
            threshold=float(limit),
            message=(
                f"{kind.capitalize()} tokens ({actual}) within limit ({limit})."
                if passed
                else f"{kind.capitalize()} tokens ({actual}) exceeded limit ({limit})."
            ),
            details={"kind": kind, "actual": actual, "limit": limit},
        )

    return Assertion(name="max_tokens", evaluator=_evaluate)


def max_latency_ms(limit_ms: float) -> Assertion:
    """Assert that response latency in milliseconds does not exceed *limit_ms*."""
    if limit_ms < 0.0:
        msg = f"Latency limit must be >= 0.0, got {limit_ms}."
        raise ValueError(msg)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        actual = response.latency_ms
        passed = actual <= limit_ms
        return AssertionResult(
            name="max_latency_ms",
            passed=passed,
            score=actual,
            threshold=limit_ms,
            message=(
                f"Latency ({actual:.2f}ms) within limit ({limit_ms:.2f}ms)."
                if passed
                else f"Latency ({actual:.2f}ms) exceeded limit ({limit_ms:.2f}ms)."
            ),
            details={"actual_ms": actual, "limit_ms": limit_ms},
        )

    return Assertion(name="max_latency_ms", evaluator=_evaluate)


def max_cost(limit_usd: float) -> Assertion:
    """Assert that response USD cost does not exceed *limit_usd*."""
    if limit_usd < 0.0:
        msg = f"Cost limit must be >= 0.0, got {limit_usd}."
        raise ValueError(msg)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        actual = response.cost_usd
        passed = actual <= limit_usd
        return AssertionResult(
            name="max_cost",
            passed=passed,
            score=actual,
            threshold=limit_usd,
            message=(
                f"Cost (${actual:.6f}) within limit (${limit_usd:.6f})."
                if passed
                else f"Cost (${actual:.6f}) exceeded limit (${limit_usd:.6f})."
            ),
            details={"actual_usd": actual, "limit_usd": limit_usd},
        )

    return Assertion(name="max_cost", evaluator=_evaluate)


def _validate_length_bounds(
    *,
    min_value: int | None,
    max_value: int | None,
    min_name: str,
    max_name: str,
) -> None:
    if min_value is None and max_value is None:
        msg = f"At least one of {min_name} or {max_name} must be provided."
        raise ValueError(msg)
    if min_value is not None and min_value < 0:
        msg = f"{min_name} must be >= 0, got {min_value}."
        raise ValueError(msg)
    if max_value is not None and max_value < 0:
        msg = f"{max_name} must be >= 0, got {max_value}."
        raise ValueError(msg)
    if min_value is not None and max_value is not None and min_value > max_value:
        msg = f"{min_name} ({min_value}) must be <= {max_name} ({max_value})."
        raise ValueError(msg)


def word_count(
    min_words: int | None = None,
    max_words: int | None = None,
) -> Assertion:
    """Assert that response content has between *min_words* and *max_words* words.

    Words are whitespace-separated tokens (``str.split()`` semantics).
    At least one bound must be provided.
    """
    _validate_length_bounds(
        min_value=min_words,
        max_value=max_words,
        min_name="min_words",
        max_name="max_words",
    )

    def _evaluate(response: PromptResponse) -> AssertionResult:
        actual = len(response.content.split())
        passed = (min_words is None or actual >= min_words) and (
            max_words is None or actual <= max_words
        )
        if passed:
            if min_words is not None and max_words is not None:
                message = f"Word count ({actual}) within range [{min_words}, {max_words}]."
            elif min_words is not None:
                message = f"Word count ({actual}) at or above minimum ({min_words})."
            else:
                message = f"Word count ({actual}) within maximum ({max_words})."
        else:
            message = f"Word count ({actual})"
            if min_words is not None and actual < min_words:
                message += f" below minimum ({min_words})"
            if max_words is not None and actual > max_words:
                message += f" exceeded maximum ({max_words})"
            message += "."
        threshold = max_words if max_words is not None else min_words
        return AssertionResult(
            name="word_count",
            passed=passed,
            score=float(actual),
            threshold=float(threshold) if threshold is not None else None,
            message=message,
            details={
                "actual": actual,
                "min_words": min_words,
                "max_words": max_words,
            },
        )

    return Assertion(name="word_count", evaluator=_evaluate)


def char_count(
    min_chars: int | None = None,
    max_chars: int | None = None,
) -> Assertion:
    """Assert that response content has between *min_chars* and *max_chars* characters.

    Characters are Unicode code points (``len(content)`` semantics).
    At least one bound must be provided.
    """
    _validate_length_bounds(
        min_value=min_chars,
        max_value=max_chars,
        min_name="min_chars",
        max_name="max_chars",
    )

    def _evaluate(response: PromptResponse) -> AssertionResult:
        actual = len(response.content)
        passed = (min_chars is None or actual >= min_chars) and (
            max_chars is None or actual <= max_chars
        )
        if passed:
            if min_chars is not None and max_chars is not None:
                message = f"Character count ({actual}) within range [{min_chars}, {max_chars}]."
            elif min_chars is not None:
                message = f"Character count ({actual}) at or above minimum ({min_chars})."
            else:
                message = f"Character count ({actual}) within maximum ({max_chars})."
        else:
            message = f"Character count ({actual})"
            if min_chars is not None and actual < min_chars:
                message += f" below minimum ({min_chars})"
            if max_chars is not None and actual > max_chars:
                message += f" exceeded maximum ({max_chars})"
            message += "."
        threshold = max_chars if max_chars is not None else min_chars
        return AssertionResult(
            name="char_count",
            passed=passed,
            score=float(actual),
            threshold=float(threshold) if threshold is not None else None,
            message=message,
            details={
                "actual": actual,
                "min_chars": min_chars,
                "max_chars": max_chars,
            },
        )

    return Assertion(name="char_count", evaluator=_evaluate)


def assert_max_tokens(
    response: PromptResponse | str,
    limit: int,
    *,
    kind: TokenKind = "total",
) -> AssertionResult:
    """Evaluate :func:`max_tokens` and raise ``PromptAssertionError`` on failure."""
    return max_tokens(limit, kind=kind).assert_pass(response)


def assert_max_latency_ms(
    response: PromptResponse | str,
    limit_ms: float,
) -> AssertionResult:
    """Evaluate :func:`max_latency_ms` and raise ``PromptAssertionError`` on failure."""
    return max_latency_ms(limit_ms).assert_pass(response)


def assert_max_cost(
    response: PromptResponse | str,
    limit_usd: float,
) -> AssertionResult:
    """Evaluate :func:`max_cost` and raise ``PromptAssertionError`` on failure."""
    return max_cost(limit_usd).assert_pass(response)


def assert_word_count(
    response: PromptResponse | str,
    min_words: int | None = None,
    max_words: int | None = None,
) -> AssertionResult:
    """Evaluate :func:`word_count` and raise ``PromptAssertionError`` on failure."""
    return word_count(min_words=min_words, max_words=max_words).assert_pass(response)


def assert_char_count(
    response: PromptResponse | str,
    min_chars: int | None = None,
    max_chars: int | None = None,
) -> AssertionResult:
    """Evaluate :func:`char_count` and raise ``PromptAssertionError`` on failure."""
    return char_count(min_chars=min_chars, max_chars=max_chars).assert_pass(response)
