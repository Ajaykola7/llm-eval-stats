import math
import random
import unittest

from evalstats import binomial_cdf, clopper_pearson_interval, wald_interval, wilson_interval, z_value

try:
    from scipy.stats import binomtest
except ImportError:                       # SciPy is optional
    binomtest = None

INTERVALS = (wilson_interval, clopper_pearson_interval, wald_interval)


_BOUNDS = {}


def exact_coverage(interval, n, p):
    """Chance that the interval contains the true rate p, summed over every possible outcome."""
    if (interval, n) not in _BOUNDS:
        _BOUNDS[interval, n] = [interval(k, n) for k in range(n + 1)]
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k)
               for k, (low, high) in enumerate(_BOUNDS[interval, n]) if low <= p <= high)


class NormalQuantile(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(z_value(0.95), 1.959964, places=6)
        self.assertAlmostEqual(z_value(0.99), 2.575829, places=6)
        self.assertAlmostEqual(z_value(0.6827), 1.0, places=3)

    def test_bad_confidence(self):
        for value in (0.0, 1.0, -0.1, 95):
            with self.assertRaises(ValueError):
                z_value(value)


class Wilson(unittest.TestCase):
    def test_published_values(self):
        for (k, n), (low, high) in {(8, 10): (0.4902, 0.9433), (0, 10): (0.0, 0.2775), (10, 10): (0.7225, 1.0),
                                    (47, 50): (0.8378, 0.9794)}.items():
            got = wilson_interval(k, n)
            self.assertAlmostEqual(got[0], low, places=4)
            self.assertAlmostEqual(got[1], high, places=4)

    def test_closed_form_at_zero_successes(self):
        z = z_value(0.95)
        for n in (1, 7, 30, 1000):
            self.assertEqual(wilson_interval(0, n)[0], 0.0)
            self.assertAlmostEqual(wilson_interval(0, n)[1], z * z / (n + z * z), places=12)
            self.assertEqual(wilson_interval(n, n)[1], 1.0)

    def test_never_zero_width_and_always_contains_the_estimate(self):
        for n in (1, 2, 5, 40):
            for k in range(n + 1):
                low, high = wilson_interval(k, n)
                self.assertLess(low, high)
                self.assertLessEqual(low, k / n)
                self.assertGreaterEqual(high, k / n)
                self.assertGreaterEqual(low, 0.0)
                self.assertLessEqual(high, 1.0)

    @unittest.skipIf(binomtest is None, "SciPy is not installed")
    def test_against_scipy(self):
        rng = random.Random(0)
        for _ in range(300):
            n = rng.randint(1, 400)
            k = rng.randint(0, n)
            confidence = rng.choice((0.8, 0.9, 0.95, 0.99))
            expected = binomtest(k, n).proportion_ci(confidence_level=confidence, method="wilson")
            got = wilson_interval(k, n, confidence)
            self.assertAlmostEqual(got[0], expected.low, places=10)
            self.assertAlmostEqual(got[1], expected.high, places=10)


class ClopperPearson(unittest.TestCase):
    def test_closed_forms_at_the_ends(self):
        for n in (1, 10, 30, 200):
            low, high = clopper_pearson_interval(0, n)
            self.assertEqual(low, 0.0)
            self.assertAlmostEqual(high, 1.0 - 0.025 ** (1.0 / n), places=10)
            low, high = clopper_pearson_interval(n, n)
            self.assertAlmostEqual(low, 0.025 ** (1.0 / n), places=10)
            self.assertEqual(high, 1.0)

    @unittest.skipIf(binomtest is None, "SciPy is not installed")
    def test_against_scipy(self):
        rng = random.Random(1)
        for _ in range(150):
            n = rng.randint(1, 300)
            k = rng.randint(0, n)
            confidence = rng.choice((0.9, 0.95, 0.99))
            expected = binomtest(k, n).proportion_ci(confidence_level=confidence, method="exact")
            got = clopper_pearson_interval(k, n, confidence)
            self.assertAlmostEqual(got[0], expected.low, places=9)
            self.assertAlmostEqual(got[1], expected.high, places=9)

    def test_large_n_does_not_overflow(self):
        low, high = clopper_pearson_interval(4000, 5000)
        self.assertLess(low, 0.8)
        self.assertGreater(high, 0.8)
        self.assertLess(high - low, 0.03)


class SharedProperties(unittest.TestCase):
    def test_mirror_symmetry(self):
        # k passes out of n is the same information as n - k failures.
        for interval in INTERVALS:
            for k, n in ((0, 9), (3, 9), (9, 9), (17, 40)):
                low, high = interval(k, n)
                mirror_low, mirror_high = interval(n - k, n)
                self.assertAlmostEqual(low, 1.0 - mirror_high, places=10, msg=interval.__name__)
                self.assertAlmostEqual(high, 1.0 - mirror_low, places=10, msg=interval.__name__)

    def test_more_confidence_is_wider_and_more_data_is_narrower(self):
        for interval in INTERVALS:
            narrow, wide = interval(30, 50, 0.9), interval(30, 50, 0.99)
            self.assertLess(wide[0], narrow[0])
            self.assertGreater(wide[1], narrow[1])
            small, large = interval(30, 50), interval(300, 500)
            self.assertLess(large[1] - large[0], small[1] - small[0])

    def test_bad_arguments(self):
        for interval in INTERVALS:
            for k, n in ((-1, 10), (11, 10), (0, 0)):
                with self.assertRaises(ValueError):
                    interval(k, n)
            for k, n in ((2.0, 10), (2, 10.0), (True, 10)):
                with self.assertRaises(TypeError):
                    interval(k, n)
            with self.assertRaises(ValueError):
                interval(5, 10, confidence=1.0)


class Coverage(unittest.TestCase):
    """A 95% interval should contain the true rate about 95% of the time.
    With a pass/fail outcome that can be worked out exactly, with no simulation."""

    GRID = [i / 100 for i in range(2, 99)]

    def test_exact_interval_keeps_its_guarantee(self):
        for n in (10, 20, 50):
            for p in self.GRID:
                self.assertGreaterEqual(exact_coverage(clopper_pearson_interval, n, p), 0.95 - 1e-9)

    def test_wilson_is_close_to_95_percent(self):
        for n in (20, 50):
            values = [exact_coverage(wilson_interval, n, p) for p in self.GRID]
            self.assertAlmostEqual(sum(values) / len(values), 0.95, delta=0.01)
            self.assertGreater(min(values), 0.90)

    def test_textbook_interval_fails_near_the_ends(self):
        # n = 20, true rate 5%: the textbook interval misses more than a third of the time.
        self.assertLess(exact_coverage(wald_interval, 20, 0.05), 0.65)
        self.assertGreater(exact_coverage(wilson_interval, 20, 0.05), 0.92)

    def test_textbook_interval_is_empty_at_a_perfect_score(self):
        self.assertEqual(wald_interval(10, 10), (1.0, 1.0))
        self.assertEqual(wald_interval(0, 10), (0.0, 0.0))


class BinomialCdf(unittest.TestCase):
    def test_against_direct_sum(self):
        for n, p in ((1, 0.3), (12, 0.5), (40, 0.07), (60, 0.93)):
            for k in range(n + 1):
                expected = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
                self.assertAlmostEqual(binomial_cdf(k, n, p), expected, places=11)

    def test_edges(self):
        self.assertEqual(binomial_cdf(-1, 10, 0.5), 0.0)
        self.assertEqual(binomial_cdf(10, 10, 0.5), 1.0)
        self.assertEqual(binomial_cdf(3, 10, 0.0), 1.0)
        self.assertEqual(binomial_cdf(3, 10, 1.0), 0.0)
        with self.assertRaises(ValueError):
            binomial_cdf(3, 10, 1.5)


if __name__ == "__main__":
    unittest.main()
