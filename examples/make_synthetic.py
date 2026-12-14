"""Write the synthetic result files used in the README.

    python3 examples/make_synthetic.py

These are simulated, not results of real models. Each task has a hidden
difficulty. Model B is truly better: on every task its chance of passing is
5 points higher than model A's. Because both models find the same tasks
hard, their results are correlated, as they are in real evals.

    model_a.jsonl, model_b.jsonl      200 tasks, one trial each
    repeated_trials.jsonl             50 tasks, 4 trials each, one model
"""
from __future__ import annotations

import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
TRUE_GAP = 0.05


def pass_chance(rng: random.Random) -> float:
    """Chance that model A passes a task. Many tasks are easy and a few are
    very hard; the average is 63.3%, so model B's is 68.3%.

    Only rng.random() is used, so the files come out the same on every
    Python version.
    """
    return 0.95 * (1.0 - rng.random() ** 2)


def single_trial(tasks: int = 200, seed: int = 0):
    rng = random.Random(seed)
    rows_a, rows_b = [], []
    for index in range(tasks):
        chance = pass_chance(rng)
        rows_a.append({"id": "task-%03d" % index, "correct": rng.random() < chance})
        rows_b.append({"id": "task-%03d" % index, "correct": rng.random() < chance + TRUE_GAP})
    return rows_a, rows_b


def repeated_trials(tasks: int = 50, trials: int = 4, seed: int = 1):
    rng = random.Random(seed)
    rows = []
    for index in range(tasks):
        chance = pass_chance(rng)
        for trial in range(trials):
            rows.append({"id": "task-%03d" % index, "trial": trial, "correct": rng.random() < chance})
    return rows


def write(name: str, rows) -> None:
    with open(os.path.join(HERE, name), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    a, b = single_trial()
    write("model_a.jsonl", a)
    write("model_b.jsonl", b)
    write("repeated_trials.jsonl", repeated_trials())
    print("model A: %d of %d    model B: %d of %d" % (sum(r["correct"] for r in a), len(a), sum(r["correct"] for r in b), len(b)))
