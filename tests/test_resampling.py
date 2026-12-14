import random
import statistics
import unittest

from evalstats import bootstrap_ci, cluster_bootstrap_ci, paired_bootstrap


class Bootstrap(unittest.TestCase):
    def test_constant_values_have_no_uncertainty(self):
        self.assertEqual(bootstrap_ci([0.5] * 20, resamples=200), (0.5, 0.5, 0.5))

    def test_estimate_is_the_statistic_and_lies_inside_the_interval(self):
        rng = random.Random(0)
        values = [rng.gauss(10.0, 2.0) for _ in range(60)]
        estimate, low, high = bootstrap_ci(values, resamples=2000)
        self.assertAlmostEqual(estimate, sum(values) / len(values), places=12)
        self.assertLess(low, estimate)
        self.assertLess(estimate, high)

    def test_interval_matches_the_normal_theory_one_for_a_mean(self):
        rng = random.Random(1)
        values = [rng.gauss(0.0, 1.0) for _ in range(200)]
        _, low, high = bootstrap_ci(values, resamples=4000)
        mean = sum(values) / len(values)
        standard_error = statistics.stdev(values) / len(values) ** 0.5
        self.assertAlmostEqual(low, mean - 1.96 * standard_error, delta=0.02)
        self.assertAlmostEqual(high, mean + 1.96 * standard_error, delta=0.02)

    def test_other_statistics(self):
        values = [1.0, 2.0, 3.0, 4.0, 100.0]
        estimate, low, high = bootstrap_ci(values, statistic=statistics.median, resamples=1000)
        self.assertEqual(estimate, 3.0)
        self.assertGreaterEqual(low, 1.0)
        self.assertLessEqual(high, 100.0)

    def test_same_seed_same_answer(self):
        rng = random.Random(2)
        values = [rng.random() for _ in range(30)]
        self.assertEqual(bootstrap_ci(values, resamples=500, seed=4), bootstrap_ci(values, resamples=500, seed=4))
        self.assertNotEqual(bootstrap_ci(values, resamples=500, seed=4)[1:], bootstrap_ci(values, resamples=500, seed=5)[1:])

    def test_more_confidence_is_wider(self):
        rng = random.Random(3)
        values = [rng.random() for _ in range(50)]
        _, low90, high90 = bootstrap_ci(values, resamples=3000, confidence=0.9)
        _, low99, high99 = bootstrap_ci(values, resamples=3000, confidence=0.99)
        self.assertLess(low99, low90)
        self.assertGreater(high99, high90)

    def test_coverage(self):
        # The interval for a mean should contain the true mean about 95% of the time.
        rng = random.Random(4)
        trials, covered = 300, 0
        for trial in range(trials):
            values = [rng.gauss(1.0, 1.0) for _ in range(40)]
            _, low, high = bootstrap_ci(values, resamples=300, seed=trial)
            covered += low <= 1.0 <= high
        self.assertGreater(covered / trials, 0.89)
        self.assertLess(covered / trials, 0.99)

    def test_bad_arguments(self):
        for call in (lambda: bootstrap_ci([]), lambda: bootstrap_ci([1.0], resamples=0),
                     lambda: bootstrap_ci([1.0], confidence=0.0)):
            with self.assertRaises(ValueError):
                call()


class Paired(unittest.TestCase):
    def test_is_the_bootstrap_of_the_differences(self):
        a, b = [1.0, 0.0, 1.0, 1.0, 0.5], [0.0, 0.0, 1.0, 0.5, 0.5]
        differences = [x - y for x, y in zip(a, b)]
        self.assertEqual(paired_bootstrap(a, b, resamples=400, seed=3), bootstrap_ci(differences, resamples=400, seed=3))

    def test_swapping_the_systems_flips_the_sign(self):
        rng = random.Random(5)
        a = [rng.random() for _ in range(30)]
        b = [rng.random() for _ in range(30)]
        forward = paired_bootstrap(a, b, resamples=500, seed=1)
        backward = paired_bootstrap(b, a, resamples=500, seed=1)
        self.assertAlmostEqual(forward[0], -backward[0], places=12)
        self.assertAlmostEqual(forward[1], -backward[2], places=12)
        self.assertAlmostEqual(forward[2], -backward[1], places=12)

    def test_pairing_is_tighter_than_treating_the_lists_as_unrelated(self):
        rng = random.Random(6)
        difficulty = [rng.random() for _ in range(80)]
        a = [d + 0.05 + rng.gauss(0.0, 0.02) for d in difficulty]
        b = difficulty
        _, low, high = paired_bootstrap(a, b, resamples=2000)
        shuffled = b[:]
        rng.shuffle(shuffled)
        _, low_unpaired, high_unpaired = paired_bootstrap(a, shuffled, resamples=2000)
        self.assertGreater(low, 0.0)
        self.assertLess(low_unpaired, 0.0)
        self.assertLess(high - low, 0.2 * (high_unpaired - low_unpaired))

    def test_lengths_must_match(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([1.0, 2.0], [1.0])


class ClusterBootstrap(unittest.TestCase):
    def test_one_value_per_cluster_is_the_plain_bootstrap(self):
        rng = random.Random(7)
        values = [rng.random() for _ in range(25)]
        self.assertEqual(cluster_bootstrap_ci(values, list(range(25)), resamples=400, seed=2),
                         bootstrap_ci(values, resamples=400, seed=2))

    def test_copies_of_a_value_add_no_information(self):
        # Four identical trials per task tell you no more than one trial.
        rng = random.Random(8)
        per_task = [rng.random() for _ in range(20)]
        values = [v for v in per_task for _ in range(4)]
        clusters = [task for task in range(20) for _ in range(4)]
        clustered = cluster_bootstrap_ci(values, clusters, resamples=500, seed=6)
        single = bootstrap_ci(per_task, resamples=500, seed=6)
        for got, expected in zip(clustered, single):
            self.assertAlmostEqual(got, expected, places=12)
        # Treating the 80 values as independent gives an interval that is far too narrow.
        _, low, high = bootstrap_ci(values, resamples=500, seed=6)
        self.assertLess(high - low, 0.6 * (clustered[2] - clustered[1]))

    def test_unequal_cluster_sizes_use_the_overall_mean(self):
        values, clusters = [1.0, 1.0, 1.0, 0.0], ["a", "a", "a", "b"]
        estimate, low, high = cluster_bootstrap_ci(values, clusters, resamples=300)
        self.assertEqual(estimate, 0.75)
        self.assertEqual((low, high), (0.0, 1.0))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            cluster_bootstrap_ci([1.0, 2.0], ["a"])
        with self.assertRaises(ValueError):
            cluster_bootstrap_ci([], [])


if __name__ == "__main__":
    unittest.main()
