"""Agreement between two raters, for example an LLM judge and a person."""
from __future__ import annotations

from collections import Counter
from typing import Hashable, Sequence


def _check(a: Sequence[Hashable], b: Sequence[Hashable]) -> None:
    if len(a) != len(b):
        raise ValueError("both raters must label the same items")
    if not a:
        raise ValueError("no labels")


def agreement_rate(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Share of items given the same label by both raters."""
    _check(a, b)
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement corrected for chance. 1 is perfect, 0 is what two raters
    guessing with the same label frequencies would get, below 0 is worse.

    Raw agreement flatters a judge when one label dominates: if 90% of
    answers are correct, a judge that always says "correct" agrees 90% of the
    time and has a kappa of 0.

    Returns nan when both raters used one and the same label for every item:
    chance agreement is then already 100% and kappa is undefined.
    """
    _check(a, b)
    n = len(a)
    observed = agreement_rate(a, b)
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if expected == 1.0:
        return float("nan")
    return (observed - expected) / (1.0 - expected)
