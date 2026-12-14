"""Tests for a difference between two systems scored on the same items."""
from __future__ import annotations

import itertools
import math
import random
from typing import Sequence


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact McNemar test for paired pass/fail results. Returns the two-sided p-value.

    only_a is the number of items system A passed and B failed; only_b the
    reverse. Items both passed or both failed carry no information about
    which system is better, so they do not enter. If the systems were equally
    good, each disagreement would be a fair coin flip; the p-value is the
    chance of a split at least this lopsided.
    """
    for value in (only_a, only_b):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("counts must be non-negative whole numbers")
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1))      # exact integers
    return min(1.0, (2 * tail) / (2 ** n))                 # integer division: no overflow for large counts


def sign_flip_test(a: Sequence[float], b: Sequence[float], resamples: int = 10000, seed: int = 0,
                   exact_limit: int = 16) -> float:
    """Paired permutation test for mean(a) != mean(b). Returns the two-sided p-value.

    If the two systems were interchangeable, each item's difference would be
    as likely to have either sign. The p-value is the share of sign
    assignments whose total is at least as far from zero as the observed one.
    With exact_limit or fewer non-zero differences every assignment is
    enumerated; above that, `resamples` random ones are drawn.

    Works for any numeric score. For pass/fail scores it gives the same
    answer as mcnemar_exact.
    """
    if len(a) != len(b):
        raise ValueError("a and b must have the same length")
    if not a:
        raise ValueError("no values")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    differences = [x - y for x, y in zip(a, b) if x != y]
    if not differences:
        return 1.0
    observed = abs(sum(differences))
    threshold = observed - 1e-12 * max(1.0, observed)
    if len(differences) <= exact_limit:
        hits = sum(1 for signs in itertools.product((1.0, -1.0), repeat=len(differences))
                   if abs(sum(s * d for s, d in zip(signs, differences))) >= threshold)
        return hits / 2 ** len(differences)
    rng = random.Random(seed)
    hits = 0
    for _ in range(resamples):
        total = sum(d if rng.random() < 0.5 else -d for d in differences)
        hits += abs(total) >= threshold
    return (hits + 1) / (resamples + 1)        # never reports exactly zero
