import unittest
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from study_time_statistics import describe, safe_correlation, gradient_descent

class StatisticsTests(unittest.TestCase):
    def test_mean_and_median(self):
        self.assertAlmostEqual(describe([1, 2, 3, 4])["mean"], 2.5)
        self.assertAlmostEqual(describe([1, 2, 3, 4])["median"], 2.5)

    def test_constant_vector_correlation_is_undefined(self):
        self.assertIsNone(safe_correlation([5, 5, 5], [1, 2, 3]))

    def test_gradient_descent_reduces_loss(self):
        x = np.array([1., 2., 3., 4.])
        y = np.array([2., 4., 6., 8.])
        _, _, losses, _, _ = gradient_descent(x, y, 0.1, 100)
        self.assertLess(losses[-1], losses[0])

if __name__ == "__main__":
    unittest.main()
