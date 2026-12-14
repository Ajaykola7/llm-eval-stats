"""Standard errors for scores that come in related groups."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Hashable, List, Sequence

from .proportions import z_value


@dataclass(frozen=True)
class ClusteredMean:
    mean: float
    standard_error: float        # allows for scores in a cluster moving together
    naive_standard_error: float  # what you get by pretending every score is independent
    low: float
    high: float
    n: int
    clusters: int

    @property
    def design_effect(self) -> float:
        """How many times larger the variance is than the naive one. 1.0 means
        the grouping did not matter; 4.0 means the data are worth a quarter as
        many independent scores as their count suggests."""
        if self.naive_standard_error == 0.0:
            return 1.0
        return (self.standard_error / self.naive_standard_error) ** 2

    @property
    def effective_n(self) -> float:
        return self.n / self.design_effect


def clustered_mean(values: Sequence[float], clusters: Sequence[Hashable], confidence: float = 0.95) -> ClusteredMean:
    """Mean of all scores with a cluster-robust standard error.

    Use it when scores are not independent: five trials of each task, or
    several questions about one document. Scores within a cluster tend to
    move together, so 500 scores from 100 tasks carry less information than
    500 independent ones, and the usual standard error is too small.

    The interval uses a normal approximation, which is too narrow with fewer
    than about 30 clusters; cluster_bootstrap_ci is the alternative.
    """
    if len(values) != len(clusters):
        raise ValueError("values and clusters must have the same length")
    n = len(values)
    if n < 2:
        raise ValueError("need at least two values")
    mean = sum(values) / n
    residual_sums: Dict[Hashable, float] = {}
    for value, cluster in zip(values, clusters):
        residual_sums[cluster] = residual_sums.get(cluster, 0.0) + (value - mean)
    g = len(residual_sums)
    if g < 2:
        raise ValueError("need at least two clusters")
    variance = g / (g - 1.0) * sum(total * total for total in residual_sums.values()) / (n * n)
    standard_error = math.sqrt(variance)
    naive = math.sqrt(sum((value - mean) ** 2 for value in values) / (n - 1.0) / n)
    half = z_value(confidence) * standard_error
    return ClusteredMean(mean, standard_error, naive, mean - half, mean + half, n, g)


def per_cluster_means(values: Sequence[float], clusters: Sequence[Hashable]) -> List[float]:
    """One mean per cluster, in order of first appearance."""
    if len(values) != len(clusters):
        raise ValueError("values and clusters must have the same length")
    groups: Dict[Hashable, List[float]] = {}
    for value, cluster in zip(values, clusters):
        groups.setdefault(cluster, []).append(value)
    return [sum(group) / len(group) for group in groups.values()]
