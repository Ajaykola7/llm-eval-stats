"""Command line.

    python3 -m evalstats compare a.json b.json --key scenario --metric solved
    python3 -m evalstats interval 47 50
    python3 -m evalstats sample-size 0.70 0.75
    python3 -m evalstats sample-size 0.70 0.75 --paired --discordant 0.15
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from .power import sample_size_paired, sample_size_two_proportions
from .proportions import clopper_pearson_interval, wald_interval, wilson_interval
from .records import load_records, outcomes
from .report import compare, format_report


def _name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _compare(args) -> str:
    a = outcomes(load_records(args.a), args.key, args.metric)
    b = outcomes(load_records(args.b), args.key, args.metric)
    result = compare(a, b, confidence=args.confidence, resamples=args.resamples, seed=args.seed)
    name_a, name_b = _name(args.a), _name(args.b)
    if name_a == name_b:
        name_a, name_b = "A", "B"
    return format_report(result, name_a, name_b, args.metric)


def _interval(args) -> str:
    lines = ["%d of %d passed: %.1f%%" % (args.successes, args.n, 100.0 * args.successes / args.n), ""]
    for label, function in (("Wilson (use this)", wilson_interval), ("Clopper-Pearson (exact)", clopper_pearson_interval),
                            ("Wald (textbook)", wald_interval)):
        low, high = function(args.successes, args.n, args.confidence)
        lines.append("  %-24s %5.1f%% to %5.1f%%" % (label, 100 * low, 100 * high))
    return "\n".join(lines)


def _sample_size(args) -> str:
    if args.paired:
        if args.discordant is None:
            raise ValueError("--paired needs --discordant, the share of items the two systems disagree on")
        n = sample_size_paired(args.discordant, args.p2 - args.p1, args.alpha, args.power)
        return ("Same items for both systems, disagreeing on %g%% of them: %d items\n"
                "to detect %g%% vs %g%% with %g%% power." % (100 * args.discordant, n, 100 * args.p1, 100 * args.p2, 100 * args.power))
    n = sample_size_two_proportions(args.p1, args.p2, args.alpha, args.power)
    return ("Different items for each system: %d items per system\n"
            "to detect %g%% vs %g%% with %g%% power." % (n, 100 * args.p1, 100 * args.p2, 100 * args.power))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m evalstats", description="Statistics for model evals.")
    commands = parser.add_subparsers(dest="command", required=True)

    c = commands.add_parser("compare", help="compare two result files scored on the same items")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--key", default="id", help="field that identifies the item (default: id)")
    c.add_argument("--metric", default="correct", help="field holding true/false or a number (default: correct)")
    c.add_argument("--confidence", type=float, default=0.95)
    c.add_argument("--resamples", type=int, default=10000)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(run=_compare)

    i = commands.add_parser("interval", help="confidence interval for a pass rate")
    i.add_argument("successes", type=int)
    i.add_argument("n", type=int)
    i.add_argument("--confidence", type=float, default=0.95)
    i.set_defaults(run=_interval)

    s = commands.add_parser("sample-size", help="items needed to tell two pass rates apart")
    s.add_argument("p1", type=float)
    s.add_argument("p2", type=float)
    s.add_argument("--paired", action="store_true", help="both systems run on the same items")
    s.add_argument("--discordant", type=float, help="with --paired: share of items the systems disagree on")
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--power", type=float, default=0.8)
    s.set_defaults(run=_sample_size)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print(args.run(args))
    except (ValueError, TypeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
