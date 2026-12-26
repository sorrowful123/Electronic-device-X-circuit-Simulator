"""Independent checks of the local inverse and the global Krylov equation."""

import unittest

import numpy as np

from device import poisson_krylov as pk


class BlockTests(unittest.TestCase):
    def test_single_element_cannot_broadcast_across_the_whole_line(self):
        g = np.array([1., 2., 3., 4.])
        with self.assertRaises(ValueError):
            pk.product(g, np.ones(1))
        with self.assertRaises(ValueError):
            pk.load(g, np.ones(1), np.zeros(2))

    def test_crossing_link_remains_in_both_diagonals_and_in_global_product(self):
        # g = [1,2,4,8] yields diagonal [3,6,12]. The cut is between 2 and 3.
        g = np.array([1., 2., 4., 8.])
        rhs = np.array([1., 10., 36.])
        solve = pk.BlockJacobi(g, 2)
        np.testing.assert_allclose(solve(rhs), [13/7, 16/7, 3.])
        np.testing.assert_allclose(pk.product(g, np.array([1., 2., 3.])), [-1., -2., 28.])
        np.testing.assert_array_equal(rhs, [1., 10., 36.])

    def test_moving_cuts_nonuniform_coefficients_and_short_last_block(self):
        g = np.array([3., 1., 2., 5., 8., 1., 9., 7.])
        a = np.diag(g[:-1]+g[1:]) - np.diag(g[1:-1], 1) - np.diag(g[1:-1], -1)
        f = np.arange(7.)-1
        for width in (1, 2, 3, 4, 6, 7, 8):
            groups = np.arange(7)//width
            local = np.where(groups[:, None] == groups, a, 0.)
            with self.subTest(width=width):
                solve = pk.BlockJacobi(g, width)
                for b in (f, f[::-1], np.zeros(7)):
                    np.testing.assert_allclose(solve(b), np.linalg.solve(local, b), atol=1e-13)

    def test_invalid_blocks_are_not_silently_reinterpreted(self):
        for width in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                pk.BlockJacobi(np.ones(3), width)


class KrylovTests(unittest.TestCase):
    def test_flexible_right_preconditioning_and_restart(self):
        a = np.array([[3., -1., 0.], [0., 2., 1.], [1., 0., 1.]])
        b = np.array([1., 7., 4.])
        applied = []
        def variable(v):
            applied.append(True)
            return v / (np.diag(a) + len(applied) % 2)

        x, stats = pk.fgmres(lambda v: a @ v, b, variable,
                              restart=2, maxiter=100, rtol=1e-11)
        np.testing.assert_allclose(x, [1., 2., 3.], atol=1e-10, rtol=0)
        self.assertLessEqual(np.linalg.norm(b-a@x), 1e-11*np.linalg.norm(b))
        self.assertGreater(stats['iterations'], 2)
        self.assertEqual(stats['iterations'], len(applied))
        self.assertGreater(stats['matvecs'], len(applied))

    def test_exact_single_block_and_zero_source(self):
        g = np.array([2., 3., 4., 5.])
        for b, count in ((np.zeros(3), 0), (np.ones(3), 1)):
            x, stats = pk.fgmres(lambda u: pk.product(g, u), b, pk.BlockJacobi(g, 3))
            np.testing.assert_allclose(pk.product(g, x), b, atol=1e-12)
            self.assertEqual(stats['iterations'], count)

    def test_singular_breakdown_or_iteration_limit_never_returns_a_false_solution(self):
        b = np.array([1., 1.])
        for a in (np.zeros((2, 2)), np.diag([1., 3.])):
            with self.assertRaises(pk.ConvergenceError):
                pk.fgmres(lambda v: a @ v, b, lambda v: v, maxiter=1)

    def test_budget_exhaustion_keeps_work_even_when_rejected(self):
        with self.assertRaises(pk.ConvergenceError) as failed:
            pk.fgmres(lambda v: v*np.array([2., 5.]), np.ones(2), lambda v: v, maxiter=1)
        self.assertEqual(failed.exception.stats['iterations'], 1)
        self.assertEqual(failed.exception.stats['matvecs'], 2)
        self.assertEqual(failed.exception.stats['projection_pairs'], 2)

    def test_nonzero_contacts_are_eliminated_only_in_the_load(self):
        g = np.array([1., 2., 4., 8.])
        q = np.array([1., -2., 3.])
        rhs = pk.load(g, q, np.array([1., -2.]))
        np.testing.assert_array_equal(rhs, [2., -2., -13.])
        np.testing.assert_array_equal(q, [1., -2., 3.])
        one = pk.load(np.array([2., 3.]), np.array([4.]), np.array([5., -1.]))
        np.testing.assert_array_equal(one, [11.])
