"""Bootstrap confidence intervals."""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

Estimate = Tuple[float, float, float]          # value, low, high


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _check(resamples: int, confidence: float) -> None:
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")


def _percentile_interval(sorted_values: List[float], confidence: float) -> Tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    last = len(sorted_values) - 1
    return sorted_values[int(math.floor(tail * last))], sorted_values[int(math.ceil((1.0 - tail) * last))]


def bootstrap_ci(values: Sequence[float], statistic: Optional[Callable[[Sequence[float]], float]] = None,
                 resamples: int = 10000, confidence: float = 0.95, seed: int = 0) -> Estimate:
    """Percentile bootstrap interval for a statistic of independent values
    (the mean by default). Returns (estimate, low, high).

    With fewer than about 20 values the interval tends to be too narrow.
    """
    values = list(values)
    if not values:
        raise ValueError("no values")
    _check(resamples, confidence)
    statistic = statistic or _mean
    rng = random.Random(seed)
    n = len(values)
    replicates = sorted(statistic(rng.choices(values, k=n)) for _ in range(resamples))
    low, high = _percentile_interval(replicates, confidence)
    return statistic(values), low, high


def paired_bootstrap(a: Sequence[float], b: Sequence[float], resamples: int = 10000,
                     confidence: float = 0.95, seed: int = 0) -> Estimate:
    """Interval for mean(a) - mean(b) when a and b are scores of two systems
    on the same items, in the same order.

    Items are resampled as pairs. Both systems find the same items easy or
    hard, and pairing cancels that shared variation, so the interval is much
    tighter than one that treats the two score lists as unrelated.
    """
    if len(a) != len(b):
        raise ValueError("a and b must have the same length")
    return bootstrap_ci([x - y for x, y in zip(a, b)], None, resamples, confidence, seed)


def cluster_bootstrap_ci(values: Sequence[float], clusters: Sequence[Hashable], resamples: int = 10000,
                         confidence: float = 0.95, seed: int = 0) -> Estimate:
    """Interval for the mean of values that come in related groups, such as
    several trials of the same task. Whole groups are resampled, so trials of
    one task always stay together."""
    if len(values) != len(clusters):
        raise ValueError("values and clusters must have the same length")
    if not values:
        raise ValueError("no values")
    _check(resamples, confidence)
    groups: Dict[Hashable, List[float]] = {}
    for value, cluster in zip(values, clusters):
        groups.setdefault(cluster, []).append(value)
    totals = [(sum(group), len(group)) for group in groups.values()]
    rng = random.Random(seed)
    replicates = []
    for _ in range(resamples):
        sample = rng.choices(totals, k=len(totals))
        replicates.append(sum(total for total, _ in sample) / sum(count for _, count in sample))
    replicates.sort()
    low, high = _percentile_interval(replicates, confidence)
    return sum(values) / len(values), low, high
