import unittest

import numpy as np
import pandas as pd

from src.statistical_analysis import wilson_interval, _bootstrap_difference


class StatisticalAnalysisTests(unittest.TestCase):
    def test_wilson_interval_is_bounded_and_contains_observed_rate(self):
        low, high = wilson_interval(90, 100)
        self.assertGreaterEqual(low, 0)
        self.assertLessEqual(high, 1)
        self.assertLess(low, 0.9)
        self.assertGreater(high, 0.9)

    def test_wilson_interval_handles_zero_observations(self):
        low, high = wilson_interval(0, 0)
        self.assertTrue(np.isnan(low))
        self.assertTrue(np.isnan(high))

    def test_bootstrap_difference_is_reproducible(self):
        reused = np.array([1, 1, 1, 0, 1, 1])
        first_use = np.array([1, 0, 1, 0, 1, 0])
        first = _bootstrap_difference(reused, first_use, repetitions=300, seed=7)
        second = _bootstrap_difference(reused, first_use, repetitions=300, seed=7)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])


if __name__ == "__main__":
    unittest.main()
