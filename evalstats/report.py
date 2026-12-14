"""Compare two systems that were scored on the same items."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .power import sample_size_paired
from .proportions import wilson_interval
from .resampling import bootstrap_ci, paired_bootstrap
from .significance import mcnemar_exact, sign_flip_test


@dataclass(frozen=True)
class Comparison:
    items: int                       # items both systems were scored on
    dropped_a: int                   # items only A has (not used)
    dropped_b: int
    pass_fail: bool                  # one pass/fail result per item for both systems
    mean_a: float
    low_a: float
    high_a: float
    mean_b: float
    low_b: float
    high_b: float
    difference: float                # mean_a - mean_b
    difference_low: float
    difference_high: float
    p_value: float
    test: str
    confidence: float
    both: Optional[int] = None       # pass/fail only: passed by both systems
    only_a: Optional[int] = None
    only_b: Optional[int] = None
    neither: Optional[int] = None

    @property
    def significant(self) -> bool:
        return self.p_value < 1.0 - self.confidence

    @property
    def items_needed(self) -> Optional[int]:
        """Pass/fail only: about how many items a gap of this size would
        need for an 80% chance of detection, given how often the two systems
        disagree. None when there is no gap to detect."""
        if not self.pass_fail or self.difference == 0.0:
            return None
        return sample_size_paired((self.only_a + self.only_b) / self.items, abs(self.difference),
                                  alpha=1.0 - self.confidence)


def compare(a: Dict[str, List[float]], b: Dict[str, List[float]], confidence: float = 0.95,
            resamples: int = 10000, seed: int = 0) -> Comparison:
    """a and b map item id -> list of scores (one per trial), as returned by
    records.outcomes. Only items present in both are compared.

    Repeated trials of an item are averaged first, so each item counts once
    and the item, not the trial, is the unit that gets resampled.
    """
    keys = [key for key in a if key in b]
    if not keys:
        raise ValueError("the two result sets have no items in common")
    for scores in (a, b):
        if any(len(scores[key]) == 0 for key in keys):
            raise ValueError("an item has no scores")
    item_a = [sum(a[key]) / len(a[key]) for key in keys]
    item_b = [sum(b[key]) / len(b[key]) for key in keys]
    n = len(keys)
    pass_fail = all(len(a[key]) == 1 and len(b[key]) == 1 and a[key][0] in (0.0, 1.0) and b[key][0] in (0.0, 1.0)
                    for key in keys)

    difference, difference_low, difference_high = paired_bootstrap(item_a, item_b, resamples, confidence, seed)
    counts = {}
    if pass_fail:
        low_a, high_a = wilson_interval(int(sum(item_a)), n, confidence)
        low_b, high_b = wilson_interval(int(sum(item_b)), n, confidence)
        counts = {
            "both": sum(1 for x, y in zip(item_a, item_b) if x == 1.0 and y == 1.0),
            "only_a": sum(1 for x, y in zip(item_a, item_b) if x == 1.0 and y == 0.0),
            "only_b": sum(1 for x, y in zip(item_a, item_b) if x == 0.0 and y == 1.0),
            "neither": sum(1 for x, y in zip(item_a, item_b) if x == 0.0 and y == 0.0),
        }
        p_value = mcnemar_exact(counts["only_a"], counts["only_b"])
        test = "McNemar exact test"
    else:
        _, low_a, high_a = bootstrap_ci(item_a, None, resamples, confidence, seed)
        _, low_b, high_b = bootstrap_ci(item_b, None, resamples, confidence, seed)
        p_value = sign_flip_test(item_a, item_b, resamples, seed)
        test = "paired sign-flip permutation test"

    return Comparison(
        items=n, dropped_a=len(a) - n, dropped_b=len(b) - n, pass_fail=pass_fail,
        mean_a=sum(item_a) / n, low_a=low_a, high_a=high_a,
        mean_b=sum(item_b) / n, low_b=low_b, high_b=high_b,
        difference=difference, difference_low=difference_low, difference_high=difference_high,
        p_value=p_value, test=test, confidence=confidence, **counts)


def format_report(result: Comparison, name_a: str = "A", name_b: str = "B", metric: str = "score") -> str:
    """Plain-text report of a comparison."""
    level = "%g%%" % (100.0 * result.confidence)
    width = max(len(name_a), len(name_b), len("difference"))
    lines = ["%s vs %s on %d items (metric: %s)" % (name_a, name_b, result.items, metric), ""]
    if result.pass_fail:
        def row(name, mean, low, high):
            return "  %-*s  %5.1f%%   %s interval %5.1f%% to %5.1f%%" % (width, name, 100 * mean, level, 100 * low, 100 * high)
        lines += [row(name_a, result.mean_a, result.low_a, result.high_a),
                  row(name_b, result.mean_b, result.low_b, result.high_b),
                  "  %-*s  %+5.1f points   %s interval %+.1f to %+.1f (paired bootstrap)" % (
                      width, "difference", 100 * result.difference, level,
                      100 * result.difference_low, 100 * result.difference_high),
                  "",
                  "  passed by both: %d   only %s: %d   only %s: %d   neither: %d" % (
                      result.both, name_a, result.only_a, name_b, result.only_b, result.neither)]
    else:
        def row(name, mean, low, high):
            return "  %-*s  %8.4f   %s interval %.4f to %.4f" % (width, name, mean, level, low, high)
        lines += [row(name_a, result.mean_a, result.low_a, result.high_a),
                  row(name_b, result.mean_b, result.low_b, result.high_b),
                  "  %-*s  %+8.4f   %s interval %+.4f to %+.4f (paired bootstrap)" % (
                      width, "difference", result.difference, level, result.difference_low, result.difference_high),
                  ""]
    lines.append("  %s: p = %s" % (result.test, _format_p(result.p_value)))
    if result.dropped_a or result.dropped_b:
        lines.append("  ignored %d items only in %s and %d only in %s" % (result.dropped_a, name_a, result.dropped_b, name_b))
    lines.append("")
    if result.significant and result.difference != 0.0:
        lines.append("Verdict: %s scores higher, and the gap is unlikely to be chance."
                     % (name_a if result.difference > 0 else name_b))
    else:
        lines.append("Verdict: no clear difference. These results cannot tell the two apart.")
        needed = result.items_needed
        if needed is not None and needed > result.items:
            lines.append("A gap of %.1f points with this much disagreement needs about %d items to detect reliably."
                         % (100 * abs(result.difference), needed))
    return "\n".join(lines)


def _format_p(p: float) -> str:
    if p < 0.0001:
        return "%.1e" % p
    return "%.4f" % p
