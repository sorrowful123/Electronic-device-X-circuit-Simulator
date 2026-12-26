"""M5 controls for evaluating the same stored tridiagonal operator."""

import json
from math import fsum
import unittest

import numpy as np

from device.poisson_krylov import BlockJacobi, product
from examples import poisson_scaling as lab
from examples.poisson_reuse import RTOL, line, reference


class ScalingTests(unittest.TestCase):
    def test_rewritten_rows_preserve_rounded_diagonal(self):
        # An interior constant field cancels exactly in the flux form.
        # The rounded diagonal of the stored matrix leaves a nonzero term.
        g = np.array([1., 2., 2.**-52, 2., 1.])
        a = lab.matrix(g)
        x = np.ones(g.size-1)
        expected = [fsum([diag, -left, -right]) for diag, left, right in
                    zip(a.diagonal(), g[:-1], g[1:], strict=True)]
        diff = lab.diagonal_error(g, a)
        np.testing.assert_array_equal(diff, expected)
        self.assertTrue(diff[1] and diff[2])
        out = product(g, x) + diff*x
        np.testing.assert_array_equal(out[1:-1], expected[1:-1])
        np.testing.assert_allclose(a @ np.arange(4.), product(g, np.arange(4.)), atol=1e-14)

    def test_scaling_recovers_volts_and_checks_physical_residual(self):
        rows = lab.experiment(256, .5, budget=256)
        json.dumps(rows, allow_nan=False)
        expected = {"csr", "scaled", "scaled_bound", "refined", "scaled_refined",
                    "flux", "rewritten", "fresh"}
        if np.finfo(np.longdouble).eps < np.finfo(float).eps:
            expected.update(("wide_sum", "wide_product"))
        self.assertEqual(set(rows), expected)
        for name in expected:
            with self.subTest(name=name):
                row = rows[name]
                self.assertTrue(row["accepted"])
                self.assertLessEqual(row["csr_relative"], RTOL)
                self.assertLessEqual(row["host_relative_residual"], RTOL)
                self.assertLess(row["error_V"], 2e-8)
                self.assertLess(abs(row["imbalance_C_m2"]), 1e-7)
                self.assertGreater(row["matvecs"], row["iterations"])

    def test_scaled_tolerance_protects_the_least_weighted_row(self):
        d = np.array([1., .01])
        b = np.array([3., 4.])
        # A residual in row 2 can be too large despite apparent convergence.
        r = np.array([0., 2*RTOL*np.linalg.norm(b)])
        scaled = np.linalg.norm(d*r) / np.linalg.norm(d*b)
        self.assertLess(scaled, RTOL)
        tol = lab.scaled_tolerance(d, b)
        self.assertGreater(scaled, tol)
        self.assertAlmostEqual(tol*np.linalg.norm(d*b) / (d.min()*np.linalg.norm(b)), RTOL,
                               delta=1e-20)

    def test_refinement_shares_one_budget_and_records_failed_work(self):
        rows = lab.experiment(256, .5, budget=128)
        for name in ("refined", "scaled_refined"):
            with self.subTest(name=name):
                row = rows[name]
                self.assertTrue(row["accepted"])
                first, second = row["stages"]
                self.assertEqual(row["iterations"], first + second)
                limited = lab.experiment(256, .5, budget=first+1)[name]
                self.assertEqual(limited["stages"], [first, 1])
                self.assertEqual(limited["iterations"], first+1)
                self.assertFalse(limited["accepted"])
                self.assertNotIn("error_V", limited)

    def test_loose_inner_solve_cannot_replace_final_check(self):
        batch = line(256, .5)
        a = lab.matrix(batch.g)
        pre = BlockJacobi(line(256, 0.).g, 16)
        result = lab.trial(batch, reference(batch), a, a.dot, pre,
                           budget=128, tolerances=(1e-2,))
        self.assertFalse(result["accepted"])
        self.assertGreater(result["csr_relative"], RTOL)
        self.assertIn("failure", result)
