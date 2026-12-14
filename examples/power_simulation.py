"""How often does a 200-task eval notice that model B is really 5 points better?

    python3 examples/power_simulation.py

Repeats the simulation in make_synthetic.py 1,000 times with fresh random
tasks and counts how often the McNemar test finds model B ahead.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from evalstats import mcnemar_exact  # noqa: E402
from make_synthetic import single_trial  # noqa: E402


def simulate(runs: int = 1000, tasks: int = 200, first_seed: int = 1000):
    """Returns (runs where B is found better, runs where B scores level with or below A)."""
    detected = not_ahead = 0
    for seed in range(first_seed, first_seed + runs):
        a, b = single_trial(tasks, seed)
        only_a = sum(1 for x, y in zip(a, b) if x["correct"] and not y["correct"])
        only_b = sum(1 for x, y in zip(a, b) if y["correct"] and not x["correct"])
        detected += only_b > only_a and mcnemar_exact(only_a, only_b) < 0.05
        not_ahead += only_b <= only_a
    return detected, not_ahead


if __name__ == "__main__":
    runs = 1000
    detected, not_ahead = simulate(runs)
    print("Model B is truly 5 points better. Over %d simulated evals of 200 tasks:" % runs)
    print("  the test found B better in %d (%.0f%%)" % (detected, 100.0 * detected / runs))
    print("  B scored level with or below A in %d (%.0f%%)" % (not_ahead, 100.0 * not_ahead / runs))
