"""Physical interval subdivision, independent of GUI units and materials."""
import unittest

import numpy as np

from device.meshing import allocate, graded, refine, smooth


class MeshingTests(unittest.TestCase):
    def test_ratio_conflict_reports_candidate_before_allocating(self):
        with self.assertRaisesRegex(ValueError, "51 段.*上限 10"):
            smooth([0, 1, 101], 2., 10)

    def test_mirrored_spacing_preserves_tiny_representable_steps(self):
        positive = graded(0, 1, count=64, ratio=2)
        negative = graded(-1, 0, count=64, ratio=.5)
        np.testing.assert_allclose(negative, -positive[::-1], rtol=1e-13, atol=0)

    def test_count_and_target_lengths(self):
        for args in (dict(count=3, ratio=2), dict(h1=1, h2=4)):
            np.testing.assert_allclose(graded(-1, 6, **args), [-1, 0, 2, 6])
        for args in (dict(count=3, ratio=.5), dict(h1=4, h2=1)):
            np.testing.assert_allclose(graded(0, 7, **args), [0, 4, 6, 7])
        np.testing.assert_allclose(graded(0, 1, h1=.3), np.linspace(0, 1, 4))
        self.assertEqual(graded(0, 1, count=1, ratio=2).tolist(), [0, 1])

    def test_close_to_uniform_and_rounding(self):
        x = graded(0, 1, count=1000, ratio=1+1e-13)
        np.testing.assert_allclose(np.diff(x), .001, rtol=1e-9)
        x = graded(0, .6, h1=.005, h2=.05)
        self.assertEqual(x[-1], .6)
        self.assertLess(abs(x[1]-.005), .0003)
        self.assertLess(abs(.6-x[-2]-.05), .001)

    def test_invalid_or_unrepresentable(self):
        for args in [dict(count=0), dict(count=2.1), dict(count=True), dict(count=4, ratio=0),
                     dict(count=2, h1=1), dict(h1=0), dict(h1=.1, h2=2),
                     dict(h1=1e-20), dict(count=3, limit=2), dict(count=4, ratio=1e-30),
                     dict(count=2, ratio=float("nan"))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                graded(0, 1, **args)

    def test_density_power_and_lower_bound(self):
        for total, minimum, n, expected in [
                (105, 5, .5, [50, 5, 50]), (75, 5, .5, [35, 5, 35]),
                (201, 1, 0, [100, 1, 100]), (15, 1, 1, [5, 5, 5])]:
            self.assertEqual(list(allocate([400, 4, 400], total, minimum, n)), expected)
        with self.assertRaises(ValueError):
            allocate([1, 2], 3, 2, .5)

    def test_nested_refinement_and_grading(self):
        x = refine([0, 2, 3], [2, 1], 3)
        np.testing.assert_array_equal(x, [0, 1, 2, 3])
        y = smooth([0, 1, 9], 1.5, 64)
        self.assertTrue({0, 1, 9}.issubset(y))
        h = np.diff(y)
        self.assertTrue(np.all(np.maximum(h[1:]/h[:-1], h[:-1]/h[1:]) <= 1.5+1e-12))
        with self.assertRaisesRegex(ValueError, "上限"):
            refine([0, 1, 2], [3, 4], 6)
        with self.assertRaisesRegex(ValueError, "精度"):
            refine([1., np.nextafter(1., 2.)], [2], 4)
