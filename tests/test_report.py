import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

from evalstats import compare, format_report, load_records, mcnemar_exact, outcomes, sample_size_paired, wilson_interval
from evalstats.__main__ import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
BFS = os.path.join(EXAMPLES, "robot-agent-evals", "bfs-planner.json")
NAIVE = os.path.join(EXAMPLES, "robot-agent-evals", "naive-straight-line.json")


def run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(args))
    return code, out.getvalue(), err.getvalue()


class Loading(unittest.TestCase):
    def write(self, folder, name, text):
        path = os.path.join(folder, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_json_array_and_json_lines(self):
        rows = [{"id": "q1", "correct": True}, {"id": "q2", "correct": False}]
        with tempfile.TemporaryDirectory() as folder:
            array = self.write(folder, "a.json", json.dumps(rows))
            lines = self.write(folder, "a.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n\n")
            self.assertEqual(load_records(array), rows)
            self.assertEqual(load_records(lines), rows)

    def test_bad_files(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (("empty.json", "  \n"), ("broken.json", "[{"), ("numbers.json", "[1, 2]"),
                               ("list.json", "[]"), ("text.jsonl", "not json")):
                with self.assertRaises(ValueError, msg=name):
                    load_records(self.write(folder, name, text))

    def test_outcomes(self):
        records = [{"id": "q1", "ok": True}, {"id": "q2", "ok": False}, {"id": "q1", "ok": False}, {"id": 3, "ok": 0.25}]
        self.assertEqual(outcomes(records, "id", "ok"), {"q1": [1.0, 0.0], "q2": [0.0], "3": [0.25]})

    def test_outcomes_rejects_bad_records(self):
        for records in ([{"id": "q1"}], [{"ok": True}], [{"id": "q1", "ok": "yes"}], [{"id": "q1", "ok": None}],
                        [{"id": "q1", "ok": float("nan")}]):
            with self.assertRaises(ValueError):
                outcomes(records, "id", "ok")


class Compare(unittest.TestCase):
    def test_real_results_from_robot_agent_evals(self):
        a = outcomes(load_records(BFS), "scenario", "solved")
        b = outcomes(load_records(NAIVE), "scenario", "solved")
        result = compare(a, b)
        self.assertTrue(result.pass_fail)
        self.assertEqual((result.items, result.dropped_a, result.dropped_b), (12, 0, 0))
        self.assertEqual((result.mean_a, result.mean_b, result.difference), (1.0, 0.25, 0.75))
        self.assertEqual((result.both, result.only_a, result.only_b, result.neither), (3, 9, 0, 0))
        self.assertEqual(result.p_value, 2 / 512)
        self.assertEqual((result.low_a, result.high_a), wilson_interval(12, 12))
        self.assertEqual((result.low_b, result.high_b), wilson_interval(3, 12))
        self.assertTrue(result.significant)
        self.assertGreater(result.difference_low, 0.0)
        report = format_report(result, "bfs-planner", "naive-straight-line", "solved")
        self.assertIn("Verdict: bfs-planner scores higher", report)
        self.assertIn("McNemar exact test: p = 0.0039", report)
        self.assertIn("only bfs-planner: 9", report)

    def test_swapping_the_systems(self):
        a = outcomes(load_records(BFS), "scenario", "solved")
        b = outcomes(load_records(NAIVE), "scenario", "solved")
        forward, backward = compare(a, b), compare(b, a)
        self.assertEqual(forward.p_value, backward.p_value)
        self.assertEqual(forward.difference, -backward.difference)
        self.assertEqual((forward.only_a, forward.only_b), (backward.only_b, backward.only_a))
        self.assertIn("Verdict: naive-straight-line scores higher", format_report(compare(b, a), "x", "naive-straight-line"))

    def test_only_shared_items_are_compared(self):
        a = {"q1": [1.0], "q2": [0.0], "q3": [1.0], "extra": [1.0]}
        b = {"q3": [0.0], "q2": [0.0], "q1": [1.0], "other": [0.0], "another": [0.0]}
        result = compare(a, b, resamples=200)
        self.assertEqual((result.items, result.dropped_a, result.dropped_b), (3, 1, 2))
        self.assertEqual((result.both, result.only_a, result.only_b, result.neither), (1, 1, 0, 1))
        self.assertIn("ignored 1 items only in A and 2 only in B", format_report(result))

    def test_no_shared_items(self):
        with self.assertRaises(ValueError):
            compare({"q1": [1.0]}, {"q2": [1.0]})

    def test_no_clear_difference_and_items_needed(self):
        # 100 items: both pass 55, only A 12, only B 15, neither 18. A 67%, B 70%.
        pairs = [(1.0, 1.0)] * 55 + [(1.0, 0.0)] * 12 + [(0.0, 1.0)] * 15 + [(0.0, 0.0)] * 18
        random.Random(0).shuffle(pairs)
        a = {"q%d" % i: [x] for i, (x, _) in enumerate(pairs)}
        b = {"q%d" % i: [y] for i, (_, y) in enumerate(pairs)}
        result = compare(a, b, resamples=500)
        self.assertEqual((result.both, result.only_a, result.only_b, result.neither), (55, 12, 15, 18))
        self.assertAlmostEqual(result.difference, -0.03, places=12)
        self.assertEqual(result.p_value, mcnemar_exact(12, 15))
        self.assertGreater(result.p_value, 0.5)
        self.assertFalse(result.significant)
        self.assertLess(result.difference_low, 0.0)
        self.assertGreater(result.difference_high, 0.0)
        self.assertEqual(result.items_needed, sample_size_paired(0.27, 0.03))
        self.assertGreater(result.items_needed, 2000)
        report = format_report(result)
        self.assertIn("Verdict: no clear difference", report)
        self.assertIn("items to detect reliably", report)

    def test_identical_results(self):
        a = {"q%d" % i: [float(i % 3 == 0)] for i in range(30)}
        result = compare(a, dict(a), resamples=200)
        self.assertEqual((result.difference, result.difference_low, result.difference_high), (0.0, 0.0, 0.0))
        self.assertEqual(result.p_value, 1.0)
        self.assertIsNone(result.items_needed)
        self.assertIn("no clear difference", format_report(result))

    def test_repeated_trials_are_averaged_per_item(self):
        a = {"q1": [1.0, 1.0, 0.0, 1.0], "q2": [1.0, 1.0, 1.0, 1.0], "q3": [0.0, 1.0, 0.0, 0.0]}
        b = {"q1": [0.0, 1.0, 0.0, 0.0], "q2": [1.0, 0.0, 1.0, 1.0], "q3": [0.0, 0.0, 0.0, 0.0]}
        result = compare(a, b, resamples=300)
        self.assertFalse(result.pass_fail)
        self.assertIsNone(result.only_a)
        self.assertAlmostEqual(result.mean_a, (0.75 + 1.0 + 0.25) / 3, places=12)
        self.assertAlmostEqual(result.mean_b, (0.25 + 0.75 + 0.0) / 3, places=12)
        self.assertEqual(result.test, "paired sign-flip permutation test")
        self.assertEqual(result.p_value, 0.25)           # three differences, all one way: 2 of 8 sign patterns
        self.assertIsNone(result.items_needed)

    def test_numeric_metric(self):
        a = outcomes(load_records(BFS), "scenario", "tool_calls")
        b = outcomes(load_records(NAIVE), "scenario", "tool_calls")
        result = compare(a, b, resamples=500)
        self.assertFalse(result.pass_fail)
        self.assertGreater(result.mean_a, result.mean_b)
        report = format_report(result, "bfs", "naive", "tool_calls")
        self.assertIn("paired sign-flip permutation test", report)
        self.assertIn("bfs          18.1667 ", report)   # plain numbers, not percentages
        self.assertIn("Verdict: bfs scores higher", report)

    def test_confidence_level_changes_the_threshold(self):
        a = {"q%d" % i: [1.0] for i in range(7)}
        b = {"q%d" % i: [0.0] for i in range(7)}
        self.assertEqual(compare(a, b, resamples=100).p_value, 2 / 128)       # 0.0156
        self.assertTrue(compare(a, b, resamples=100, confidence=0.95).significant)
        self.assertFalse(compare(a, b, resamples=100, confidence=0.99).significant)


class CommandLine(unittest.TestCase):
    def test_compare(self):
        code, out, err = run_cli("compare", BFS, NAIVE, "--key", "scenario", "--metric", "solved")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("bfs-planner vs naive-straight-line on 12 items (metric: solved)", out)
        self.assertIn("Verdict: bfs-planner scores higher", out)

    def test_compare_synthetic_models(self):
        code, out, _ = run_cli("compare", os.path.join(EXAMPLES, "model_b.jsonl"), os.path.join(EXAMPLES, "model_a.jsonl"))
        self.assertEqual(code, 0)
        self.assertIn("model_b      66.0%", out)
        self.assertIn("model_a      59.5%", out)
        self.assertIn("McNemar exact test: p = 0.1048", out)
        self.assertIn("Verdict: no clear difference", out)

    def test_interval(self):
        code, out, _ = run_cli("interval", "47", "50")
        self.assertEqual(code, 0)
        self.assertIn("47 of 50 passed: 94.0%", out)
        self.assertIn("83.8% to  97.9%", out)

    def test_sample_size(self):
        code, out, _ = run_cli("sample-size", "0.70", "0.75")
        self.assertEqual(code, 0)
        self.assertIn("1251 items per system", out)
        code, out, _ = run_cli("sample-size", "0.70", "0.75", "--paired", "--discordant", "0.15")
        self.assertEqual(code, 0)
        self.assertIn("469 items", out)

    def test_errors_are_reported_without_a_traceback(self):
        for args in (("compare", "missing-a.json", "missing-b.json"), ("compare", BFS, NAIVE),      # default field names absent
                     ("interval", "60", "50"), ("sample-size", "0.7", "0.7"),
                     ("sample-size", "0.7", "0.75", "--paired")):
            code, out, err = run_cli(*args)
            self.assertEqual(code, 2, args)
            self.assertEqual(out, "")
            self.assertTrue(err.startswith("error: "), err)

    def test_runs_as_a_module(self):
        done = subprocess.run([sys.executable, "-m", "evalstats", "interval", "0", "30"], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("0.0% to  11.4%", done.stdout)


class ExampleFiles(unittest.TestCase):
    def test_synthetic_files_match_their_generator(self):
        sys.path.insert(0, EXAMPLES)
        try:
            import make_synthetic
        finally:
            sys.path.remove(EXAMPLES)
        a, b = make_synthetic.single_trial()
        self.assertEqual(load_records(os.path.join(EXAMPLES, "model_a.jsonl")), a)
        self.assertEqual(load_records(os.path.join(EXAMPLES, "model_b.jsonl")), b)
        self.assertEqual(load_records(os.path.join(EXAMPLES, "repeated_trials.jsonl")), make_synthetic.repeated_trials())
        self.assertEqual((sum(r["correct"] for r in a), sum(r["correct"] for r in b)), (119, 132))


    def test_power_simulation_matches_the_readme(self):
        sys.path.insert(0, EXAMPLES)
        try:
            import power_simulation
        finally:
            sys.path.remove(EXAMPLES)
        self.assertEqual(power_simulation.simulate(), (193, 102))


if __name__ == "__main__":
    unittest.main()
