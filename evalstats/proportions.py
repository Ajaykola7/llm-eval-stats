"""Confidence intervals for a pass rate measured on n independent items."""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Tuple

Interval = Tuple[float, float]


def z_value(confidence: float) -> float:
    """Two-sided normal quantile: 1.96 for 95% confidence."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def _check_counts(successes: int, n: int) -> None:
    for value in (successes, n):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("successes and n must be whole numbers")
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Interval:
    """Wilson score interval. The sensible default.

    Unlike the textbook formula it stays inside [0, 1], never has zero width,
    and keeps close to its stated coverage for small n and for rates near 0 or 1.
    """
    _check_counts(successes, n)
    z = z_value(confidence)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def wald_interval(successes: int, n: int, confidence: float = 0.95) -> Interval:
    """The textbook interval, p +/- z * sqrt(p(1-p)/n).

    Included for comparison only. At 0 or n successes its width is zero, and
    for small n it covers the true rate much less often than it claims.
    """
    _check_counts(successes, n)
    z = z_value(confidence)
    p = successes / n
    half = z * math.sqrt(p * (1.0 - p) / n)
    return max(0.0, p - half), min(1.0, p + half)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_n_factorial = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        total += math.exp(log_n_factorial - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
    return min(1.0, total)


def _solve(function, target: float) -> float:
    """Root of an increasing function on [0, 1] by bisection."""
    low, high = 0.0, 1.0
    while high - low > 1e-13:
        middle = 0.5 * (low + high)
        if function(middle) < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def clopper_pearson_interval(successes: int, n: int, confidence: float = 0.95) -> Interval:
    """The "exact" interval: it never covers less often than stated, at the
    price of being wider than Wilson. Useful when a guarantee matters, for
    example a bound on a failure rate after zero observed failures."""
    _check_counts(successes, n)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    tail = (1.0 - confidence) / 2.0
    low = 0.0 if successes == 0 else _solve(lambda p: 1.0 - binomial_cdf(successes - 1, n, p), tail)
    high = 1.0 if successes == n else _solve(lambda p: 1.0 - binomial_cdf(successes, n, p), 1.0 - tail)
    return low, high
