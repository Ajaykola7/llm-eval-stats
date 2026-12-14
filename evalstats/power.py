"""How many items an eval needs before it can show a difference."""
from __future__ import annotations

import math
from statistics import NormalDist

from .proportions import z_value


def _check_rate(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError("%s must be between 0 and 1" % name)


def _z_pair(alpha: float, power: float):
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not 0.0 < power < 1.0:
        raise ValueError("power must be between 0 and 1")
    return NormalDist().inv_cdf(1.0 - alpha / 2.0), NormalDist().inv_cdf(power)


def sample_size_two_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items needed PER SYSTEM to tell pass rates p1 and p2 apart when each
    system is run on its own, different set of items (two-sided test)."""
    _check_rate(p1, "p1")
    _check_rate(p2, "p2")
    if p1 == p2:
        raise ValueError("p1 and p2 are equal: no sample is large enough")
    z_alpha, z_power = _z_pair(alpha, power)
    pooled = 0.5 * (p1 + p2)
    numerator = z_alpha * math.sqrt(2.0 * pooled * (1.0 - pooled)) + z_power * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    return math.ceil(numerator ** 2 / (p1 - p2) ** 2)


def sample_size_paired(discordant: float, difference: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items needed when both systems are run on the SAME items (McNemar test).

    discordant: share of items on which the two systems disagree.
    difference: the gap in pass rate to detect.

    The fewer items the systems disagree on, the fewer items are needed,
    which is why running both systems on the same items pays off.
    """
    _check_rate(discordant, "discordant")
    if difference == 0.0:
        raise ValueError("difference is zero: no sample is large enough")
    if abs(difference) > discordant:
        raise ValueError("the difference cannot be larger than the share of items the systems disagree on")
    z_alpha, z_power = _z_pair(alpha, power)
    numerator = z_alpha * math.sqrt(discordant) + z_power * math.sqrt(discordant - difference ** 2)
    return math.ceil(numerator ** 2 / difference ** 2)


def minimum_detectable_difference(n: int, p: float = 0.5, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest gap in pass rate that n items per system can detect, for two
    systems run on different items with pass rates near p. An approximation;
    p = 0.5 is the worst case."""
    if n < 1:
        raise ValueError("n must be at least 1")
    _check_rate(p, "p")
    z_alpha, z_power = _z_pair(alpha, power)
    return (z_alpha + z_power) * math.sqrt(2.0 * p * (1.0 - p) / n)


def sample_size_for_margin(margin: float, p: float = 0.5, confidence: float = 0.95) -> int:
    """Items needed for a pass rate near p to be known to within +/- margin."""
    if not 0.0 < margin < 1.0:
        raise ValueError("margin must be between 0 and 1")
    _check_rate(p, "p")
    z = z_value(confidence)
    return max(1, math.ceil(z * z * p * (1.0 - p) / margin ** 2))
