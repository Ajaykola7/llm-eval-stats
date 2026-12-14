import math
import random
import statistics
import unittest

from evalstats import (
    agreement_rate,
    clustered_mean,
    cohens_kappa,
    mcnemar_exact,
    minimum_detectable_difference,
    per_cluster_means,
    sample_size_for_margin,
    sample_size_paired,
    sample_size_two_proportions,
)

try:
    from sklearn.metrics import cohen_kappa_score
except ImportError:                       # scikit-learn is optional
    cohen_kappa_score = None


class ClusteredMean(unittest.TestCase):
    def test_hand_calculation(self):
        result = clustered_mean([1.0, 1.0, 0.0, 0.0], ["a", "a", "b", "b"])
        self.assertEqual(result.mean, 0.5)
        self.assertAlmostEqual(result.standard_error, 0.5, places=12)                    # sqrt(2/1 * (1 + 1) / 16)
        self.assertAlmostEqual(result.naive_standard_error, math.sqrt(1 / 12), places=12)
        self.assertAlmostEqual(result.design_effect, 3.0, places=12)
        self.assertEqual((result.n, result.clusters), (4, 2))

    def test_one_value_per_cluster_is_the_ordinary_standard_error(self):
        rng = random.Random(0)
        values = [rng.random() for _ in range(40)]
        result = clustered_mean(values, list(range(40)))
        self.assertAlmostEqual(result.standard_error, statistics.stdev(values) / math.sqrt(40), places=12)
        self.assertAlmostEqual(result.design_effect, 1.0, places=10)
        self.assertAlmostEqual(result.low, result.mean - 1.959964 * result.standard_error, places=6)

    def test_copies_count_once(self):
        # Five identical trials of each of 30 tasks are worth 30 scores, not 150.
        rng = random.Random(1)
        per_task = [rng.random() for _ in range(30)]
        values = [v for v in per_task for _ in range(5)]
        clusters = [task for task in range(30) for _ in range(5)]
        result = clustered_mean(values, clusters)
        self.assertAlmostEqual(result.standard_error, statistics.stdev(per_task) / math.sqrt(30), places=12)
        self.assertLess(result.naive_standard_error, 0.5 * result.standard_error)
        self.assertGreater(result.effective_n, 29.0)
        self.assertLess(result.effective_n, 30.0)

    def test_order_of_the_rows_does_not_matter(self):
        rng = random.Random(2)
        rows = [(rng.random(), rng.randint(0, 5)) for _ in range(40)]
        shuffled = rows[:]
        rng.shuffle(shuffled)
        first = clustered_mean(*zip(*rows))
        second = clustered_mean(*zip(*shuffled))
        self.assertAlmostEqual(first.standard_error, second.standard_error, places=12)

    def test_coverage_with_and_without_clustering(self):
        # 40 tasks with 5 trials each; trials of a task share the task's difficulty.
        rng = random.Random(3)
        trials, covered, naive_covered = 400, 0, 0
        for _ in range(trials):
            values, clusters = [], []
            for task in range(40):
                difficulty = rng.gauss(0.0, 1.0)
                for _ in range(5):
                    values.append(difficulty + rng.gauss(0.0, 0.5))
                    clusters.append(task)
            result = clustered_mean(values, clusters)
            covered += result.low <= 0.0 <= result.high
            naive_covered += abs(result.mean) <= 1.96 * result.naive_standard_error
        self.assertGreater(covered / trials, 0.90)
        self.assertLess(covered / trials, 0.99)
        self.assertLess(naive_covered / trials, 0.75)       # claims 95%, delivers far less

    def test_no_variation(self):
        result = clustered_mean([1.0, 1.0, 1.0, 1.0], ["a", "a", "b", "b"])
        self.assertEqual((result.standard_error, result.design_effect, result.effective_n), (0.0, 1.0, 4.0))

    def test_per_cluster_means(self):
        self.assertEqual(per_cluster_means([1.0, 0.0, 1.0, 1.0, 0.0], ["x", "x", "y", "y", "z"]), [0.5, 1.0, 0.0])

    def test_bad_arguments(self):
        for values, clusters in (([1.0, 2.0], ["a"]), ([1.0], ["a"]), ([1.0, 2.0], ["a", "a"])):
            with self.assertRaises(ValueError):
                clustered_mean(values, clusters)
        with self.assertRaises(ValueError):
            per_cluster_means([1.0], [])


class Agreement(unittest.TestCase):
    def test_hand_calculation(self):
        # 50 items: both yes 20, judge yes / person no 5, judge no / person yes 10, both no 15.
        judge = ["yes"] * 25 + ["no"] * 25
        person = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
        self.assertAlmostEqual(agreement_rate(judge, person), 0.7, places=12)
        self.assertAlmostEqual(cohens_kappa(judge, person), 0.4, places=12)      # (0.7 - 0.5) / (1 - 0.5)

    def test_a_judge_that_always_says_yes(self):
        person = [True] * 90 + [False] * 10
        judge = [True] * 100
        self.assertEqual(agreement_rate(judge, person), 0.9)       # looks good
        self.assertAlmostEqual(cohens_kappa(judge, person), 0.0, places=12)      # is worthless

    def test_perfect_and_opposite(self):
        labels = ["a", "b", "c", "a", "b"]
        self.assertEqual(cohens_kappa(labels, labels), 1.0)
        self.assertAlmostEqual(cohens_kappa([0, 1, 0, 1], [1, 0, 1, 0]), -1.0, places=12)

    def test_symmetric(self):
        rng = random.Random(4)
        a = [rng.choice("abc") for _ in range(60)]
        b = [rng.choice("abc") for _ in range(60)]
        self.assertAlmostEqual(cohens_kappa(a, b), cohens_kappa(b, a), places=12)

    def test_undefined_when_only_one_label_is_ever_used(self):
        self.assertTrue(math.isnan(cohens_kappa(["yes"] * 5, ["yes"] * 5)))

    @unittest.skipIf(cohen_kappa_score is None, "scikit-learn is not installed")
    def test_against_scikit_learn(self):
        rng = random.Random(5)
        for _ in range(100):
            n = rng.randint(5, 80)
            labels = "abcd"[:rng.randint(2, 4)]
            a = [rng.choice(labels) for _ in range(n)]
            b = [x if rng.random() < 0.6 else rng.choice(labels) for x in a]
            if len(set(a)) == 1 and set(a) == set(b):
                continue
            self.assertAlmostEqual(cohens_kappa(a, b), cohen_kappa_score(a, b), places=10)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            cohens_kappa([1, 2], [1])
        with self.assertRaises(ValueError):
            agreement_rate([], [])


def two_proportion_z_test(k1, k2, n):
    pooled = (k1 + k2) / (2 * n)
    if pooled in (0.0, 1.0):
        return False
    z = (k1 - k2) / n / math.sqrt(2 * pooled * (1 - pooled) / n)
    return abs(z) > 1.959964


class Power(unittest.TestCase):
    def test_textbook_value(self):
        self.assertEqual(sample_size_two_proportions(0.5, 0.6), 388)

    def test_margin_of_error(self):
        self.assertEqual(sample_size_for_margin(0.05), 385)      # the familiar "about 400 for +/- 5 points"
        self.assertEqual(sample_size_for_margin(0.03), 1068)
        self.assertLess(sample_size_for_margin(0.05, p=0.9), 385)

    def test_direction_does_not_matter(self):
        self.assertEqual(sample_size_two_proportions(0.7, 0.75), sample_size_two_proportions(0.75, 0.7))
        self.assertEqual(sample_size_paired(0.2, 0.05), sample_size_paired(0.2, -0.05))

    def test_halving_the_gap_needs_about_four_times_the_items(self):
        ratio = sample_size_two_proportions(0.70, 0.725) / sample_size_two_proportions(0.70, 0.75)
        self.assertAlmostEqual(ratio, 4.0, delta=0.15)

    def test_more_power_or_less_alpha_needs_more_items(self):
        base = sample_size_two_proportions(0.6, 0.7)
        self.assertGreater(sample_size_two_proportions(0.6, 0.7, power=0.9), base)
        self.assertGreater(sample_size_two_proportions(0.6, 0.7, alpha=0.01), base)

    def test_unpaired_formula_delivers_its_power(self):
        n = sample_size_two_proportions(0.6, 0.75)
        rng = random.Random(6)
        trials, detected = 2000, 0
        for _ in range(trials):
            k1 = sum(rng.random() < 0.6 for _ in range(n))
            k2 = sum(rng.random() < 0.75 for _ in range(n))
            detected += two_proportion_z_test(k1, k2, n)
        self.assertAlmostEqual(detected / trials, 0.8, delta=0.04)

    def test_paired_formula_delivers_its_power(self):
        # A beats B alone on 15% of items, B beats A alone on 5%: a 10-point gap.
        n = sample_size_paired(0.2, 0.1)
        rng = random.Random(7)
        trials, detected = 1500, 0
        for _ in range(trials):
            only_a = only_b = 0
            for _ in range(n):
                draw = rng.random()
                only_a += draw < 0.15
                only_b += 0.15 <= draw < 0.20
            detected += mcnemar_exact(only_a, only_b) < 0.05
        # The exact test is slightly conservative, so a little under 80% is expected.
        self.assertGreater(detected / trials, 0.72)
        self.assertLess(detected / trials, 0.86)

    def test_pairing_helps_when_the_systems_mostly_agree(self):
        unpaired = sample_size_two_proportions(0.70, 0.75)
        self.assertEqual(unpaired, 1251)
        self.assertEqual(sample_size_paired(0.15, 0.05), 469)
        # Two unrelated systems disagree on p1(1-p2) + p2(1-p1) of items; then pairing gains nothing.
        independent = 0.70 * 0.25 + 0.75 * 0.30
        self.assertAlmostEqual(sample_size_paired(independent, 0.05) / unpaired, 1.0, delta=0.01)

    def test_minimum_detectable_difference_round_trip(self):
        for p, gap in ((0.5, 0.1), (0.7, 0.05), (0.85, 0.04)):
            n = sample_size_two_proportions(p - gap / 2, p + gap / 2)
            self.assertAlmostEqual(minimum_detectable_difference(n, p), gap, delta=0.03 * gap)

    def test_bad_arguments(self):
        for call in (lambda: sample_size_two_proportions(0.5, 0.5), lambda: sample_size_two_proportions(1.2, 0.5),
                     lambda: sample_size_two_proportions(0.5, 0.6, alpha=0.0), lambda: sample_size_two_proportions(0.5, 0.6, power=1.0),
                     lambda: sample_size_paired(0.1, 0.0), lambda: sample_size_paired(0.1, 0.2),
                     lambda: minimum_detectable_difference(0), lambda: sample_size_for_margin(0.0),
                     lambda: sample_size_for_margin(0.05, p=2.0)):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
