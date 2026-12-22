import math
import unittest

from examples.poisson_1d import error
from tests.poisson_cases import MODES


class PoissonConvergenceTests(unittest.TestCase):
    def test_second_order(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                e8, e16, e32 = [error(n, mode) for n in (8, 16, 32)]
                self.assertGreater(e8, e16)
                self.assertGreater(e16, e32)
                self.assertGreaterEqual(math.log2(e16 / e32), 1.8)

    def test_error_matches_discrete_sine_eigenvalue(self):
        for n in (8, 16, 32):
            eigenvalue = 4 * n**2 * math.sin(math.pi / (2 * n))**2
            expected = abs(math.pi**2 / eigenvalue - 1) / math.sqrt(2)
            for mode in MODES:
                with self.subTest(n=n, mode=mode):
                    self.assertAlmostEqual(error(n, mode), expected, delta=1e-12)
