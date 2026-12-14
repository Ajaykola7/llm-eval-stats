import random
import unittest

from evalstats import mcnemar_exact, sign_flip_test

try:
    from scipy.stats import binomtest
except ImportError:                       # SciPy is optional
    binomtest = None


class McNemar(unittest.TestCase):
    def test_hand_calculations(self):
        self.assertEqual(mcnemar_exact(9, 0), 2 / 512)                    # nine disagreements, all one way
        self.assertEqual(mcnemar_exact(10, 2), 2 * (1 + 12 + 66) / 4096)
        self.assertEqual(mcnemar_exact(1, 0), 1.0)                        # one disagreement proves nothing
        self.assertEqual(mcnemar_exact(5, 5), 1.0)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)

    def test_symmetric(self):
        for a, b in ((7, 2), (0, 6), (13, 30)):
            self.assertEqual(mcnemar_exact(a, b), mcnemar_exact(b, a))

    def test_more_lopsided_is_more_significant(self):
        values = [mcnemar_exact(k, 20 - k) for k in range(11)]
        self.assertEqual(values, sorted(values))

    @unittest.skipIf(binomtest is None, "SciPy is not installed")
    def test_against_scipy(self):
        rng = random.Random(0)
        for _ in range(300):
            a, b = rng.randint(0, 60), rng.randint(0, 60)
            if a + b == 0:
                continue
            self.assertAlmostEqual(mcnemar_exact(a, b), binomtest(a, a + b, 0.5).pvalue, places=12)

    @unittest.skipIf(binomtest is None, "SciPy is not installed")
    def test_large_counts(self):
        self.assertAlmostEqual(mcnemar_exact(1200, 1100) / binomtest(1200, 2300, 0.5).pvalue, 1.0, places=9)
        self.assertLess(mcnemar_exact(3000, 100), 1e-300)

    def test_bad_arguments(self):
        for a, b in ((-1, 3), (2.5, 3), (True, 3)):
            with self.assertRaises(ValueError):
                mcnemar_exact(a, b)


class SignFlip(unittest.TestCase):
    def test_hand_calculation(self):
        # Differences 1, 2, 3 sum to 6. Of the 8 sign patterns only +++ and --- reach 6.
        self.assertEqual(sign_flip_test([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]), 0.25)
        # Differences 3, -1, -1 sum to 1. Every pattern has a total of at least 1 in size.
        self.assertEqual(sign_flip_test([3.0, 0.0, 0.0], [0.0, 1.0, 1.0]), 1.0)

    def test_identical_results(self):
        self.assertEqual(sign_flip_test([1.0, 0.0, 0.5], [1.0, 0.0, 0.5]), 1.0)

    def test_items_with_no_difference_do_not_matter(self):
        a, b = [1.0, 1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]
        self.assertEqual(sign_flip_test(a, b), sign_flip_test(a + [1.0] * 50, b + [1.0] * 50))

    def test_pass_fail_scores_give_the_mcnemar_answer(self):
        rng = random.Random(1)
        for _ in range(60):
            n = rng.randint(1, 30)
            a = [float(rng.random() < 0.6) for _ in range(n)]
            b = [float(rng.random() < 0.4) for _ in range(n)]
            only_a = sum(1 for x, y in zip(a, b) if x > y)
            only_b = sum(1 for x, y in zip(a, b) if y > x)
            if only_a + only_b > 16:
                continue                                    # keep to the exact branch
            self.assertAlmostEqual(sign_flip_test(a, b), mcnemar_exact(only_a, only_b), places=12)

    def test_sampling_agrees_with_enumeration(self):
        rng = random.Random(2)
        a = [rng.gauss(0.3, 1.0) for _ in range(14)]
        b = [rng.gauss(0.0, 1.0) for _ in range(14)]
        exact = sign_flip_test(a, b)
        sampled = sign_flip_test(a, b, resamples=20000, exact_limit=0)
        self.assertAlmostEqual(sampled, exact, delta=0.015)

    def test_sampled_p_value_is_never_zero(self):
        a = [1.0] * 40
        b = [0.0] * 40
        p = sign_flip_test(a, b, resamples=500)
        self.assertEqual(p, 1 / 501)

    def test_swapping_the_systems_changes_nothing(self):
        rng = random.Random(3)
        a = [rng.random() for _ in range(12)]
        b = [rng.random() for _ in range(12)]
        self.assertEqual(sign_flip_test(a, b), sign_flip_test(b, a))

    def test_false_alarm_rate_when_there_is_no_difference(self):
        rng = random.Random(4)
        trials, alarms = 400, 0
        for _ in range(trials):
            a = [rng.gauss(0.0, 1.0) for _ in range(9)]
            b = [rng.gauss(0.0, 1.0) for _ in range(9)]
            alarms += sign_flip_test(a, b) < 0.05
        self.assertLess(alarms / trials, 0.09)
        self.assertGreater(alarms / trials, 0.01)

    def test_a_real_difference_is_found(self):
        rng = random.Random(5)
        b = [rng.random() for _ in range(40)]
        a = [x + 0.1 + rng.gauss(0.0, 0.05) for x in b]
        self.assertLess(sign_flip_test(a, b, resamples=2000), 0.01)

    def test_bad_arguments(self):
        for call in (lambda: sign_flip_test([1.0], [1.0, 2.0]), lambda: sign_flip_test([], []),
                     lambda: sign_flip_test([1.0], [0.0], resamples=0)):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
