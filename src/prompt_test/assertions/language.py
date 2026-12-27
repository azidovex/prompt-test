"""Offline language checks for short natural-language responses."""

from __future__ import annotations

import re
import unicodedata

from prompt_test.assertions.base import Assertion
from prompt_test.security import redact_text
from prompt_test.types import AssertionResult, PromptResponse

# Shared words vote for more than one language, so e.g. "de" alone cannot decide.
_WORDS = {
    "en": (
        "hello world thanks thank this that the is are was for with and of to in "
        "you your how can please it a an not on we i my answer english good morning"
    ),
    "es": (
        "hola mundo gracias por para que con como cómo estás el los las la es una "
        "un y en de del se esta esto son respuesta español buenos días qué tal"
    ),
    "fr": (
        "bonjour monde merci pour que avec comment vous le les la des une un du de "
        "et est en dans je il ce ceci sont réponse français salut beaucoup"
    ),
    "de": (
        "hallo welt danke für mit wie geht es der die das ein eine und ist sind von "
        "in zu sie ich nicht auf wir antwort deutsch guten morgen tag"
    ),
    "pt": (
        "olá mundo obrigado obrigada por para que com como você o os as a é um uma "
        "e em de do da se esta isso são resposta português bom dia tudo bem"
    ),
}
_MARKERS = {lang: set(words.split()) for lang, words in _WORDS.items()}


def _scores(text: str) -> dict[str, float]:
    text = unicodedata.normalize("NFC", text.casefold())
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return {}
    kana = sum("\u3040" <= c <= "\u30ff" for c in letters)
    han = sum("\u3400" <= c <= "\u9fff" for c in letters)
    arabic = sum("\u0600" <= c <= "\u06ff" for c in letters)
    # Japanese commonly mixes kana and kanji. Han alone is ambiguous.
    scores = {"ja" if kana else "zh": (kana + han) / len(letters), "ar": arabic / len(letters)}
    words = set(re.findall(r"[a-zà-öø-ÿ]+", text))
    hits = {lang: 0.0 for lang in _WORDS}
    for word in words:
        matches = [lang for lang, markers in _MARKERS.items() if word in markers]
        for lang in matches:
            hits[lang] += 1 / len(matches)
    total = sum(hits.values())
    if total:
        latin = sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters)
        scores.update({lang: latin * count / total for lang, count in hits.items()})
    return scores


def language_is(expected_lang: str, min_confidence: float = 0.6) -> Assertion:
    """Check the dominant language using script shares and common words."""
    expected = expected_lang.strip().lower()
    if expected not in _WORDS and expected not in {"ar", "ja", "zh"}:
        raise ValueError("Expected one of en, es, fr, de, pt, ar, ja, zh.")
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1].")

    def _evaluate(response: PromptResponse) -> AssertionResult:
        scores = _scores(response.content)
        best = max(scores.values(), default=0.0)
        winners = [lang for lang, value in scores.items() if value == best and value > 0]
        detected = winners[0] if len(winners) == 1 else "unknown"
        score = scores.get(expected, 0.0)
        return AssertionResult(
            name="language_is",
            passed=detected == expected and score >= min_confidence,
            score=score,
            threshold=min_confidence,
            message=redact_text(
                f"Expected {expected}, detected {detected}. "
                f"Confidence for {expected}: {score:.2f} (minimum {min_confidence:.2f})."
            ),
            details={"expected": expected, "detected": detected},
        )

    return Assertion(name="language_is", evaluator=_evaluate)
