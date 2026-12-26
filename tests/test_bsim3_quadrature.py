"""Numerical regressions for reduced quadrature in the local-slope study."""
import unittest

import numpy as np

from examples.bsim3_compare import local_slope as local
from tests.test_bsim3_separated import gradient, load_newton, variables


# These include extrema of the 48 vs 192 node comparison and a reversed device.
CASES = [(1., (3.3, 3.3, 0., 0.)), (.6, (3.3, 3.3, 0., 0.)),
         (1.5, (3.25, 3.3, 0., 0.)), (3., (3.25, 3.3, 0., 0.)),
         (4.7, (3.25, 1.81, 0., 0.)), (4.7, (3.25, 2.1, 0., 0.)),
         (.55, (3., 0., -2., 1.81)), (1., (.9, .1, 0., 0.))]


def values_and_slopes(current, charges):
    return np.array([[float(z), *gradient(z)] for z in (current, *charges)])


class ReducedTests(unittest.TestCase):
    def test_reduced_vs_192_nodes(self):
        for length, v in CASES:
            with self.subTest(length=length, v=v):
                z = variables(v)
                i, q, _ = local.evaluate(*z, length=length*1e-6, order=192)
                ir, qr, _ = local.reduced(*z, length=length*1e-6)
                e = abs(values_and_slopes(i, q) - values_and_slopes(ir, qr))
                self.assertLess(e[0, 0], 1e-14)   # A
                self.assertLess(max(e[0, 1:]), 2e-13)  # S
                self.assertLess(max(e[1:, 0]), 1e-24)  # C
                self.assertLess(e[1:, 1:].max(), 4e-24)  # F

    def test_dc_returns_current_and_all_terminal_slopes(self):
        for length, v in CASES:
            for mode in ("dense", "sparse"):
                z = variables(v, mode)
                current = local.dc(*z, length=length*1e-6)
                ref, _, _ = local.evaluate(*z, length=length*1e-6, order=192)
                self.assertAlmostEqual(float(current), float(ref), delta=1e-14)
                np.testing.assert_allclose(gradient(current), gradient(ref),
                                           atol=2e-13, rtol=0.)
                scalar = local.dc(*v, length=length*1e-6)
                self.assertAlmostEqual(float(current), scalar, delta=1e-16)

    def test_coupled_residual_and_guarded_restart(self):
        # Compare a near-root start and a nonpositive local slope to the
        # same monotone scalar problem. The invalid direction must be rejected.
        h = np.array([1., .25, 0.])
        n = np.array([1.3, 1.24, 1.2])
        a = np.array([.2, .5, .3])
        delta, uc = 1., 1.6
        root, _, _, weights, *_ = local._solve(h, n, delta, uc, a)
        for j0, p0 in [(root*.99, weights*n*1.01), (.2, np.full_like(h, .02))]:
            j, den, _, w, *_ = local._coupled(h, n, delta, uc, a, j0, p0)
            p = w*n
            self.assertGreater(den, 0.)
            self.assertAlmostEqual(j, root, delta=1e-14)
            self.assertAlmostEqual(uc*j, delta*(a @ w), delta=2e-14)
            np.testing.assert_allclose(p, n*local.sep.UT+h*p/np.hypot(p, j),
                                       rtol=2e-14, atol=0.)

    def test_zero_and_subthreshold(self):
        for mode in ("dense", "sparse"):
            for v in [(3.25, 0., 0., 0.), (3.25, 1e-14, 0., 0.),
                      (3.25, -1e-14, 0., 0.), (0., 3., -2., 0.)]:
                z = variables(v, mode)
                i, q, _ = local.reduced(*z)
                ref, qr, _ = local.evaluate(*z, order=192)
                np.testing.assert_allclose(float(i), float(ref), rtol=2e-12, atol=0.)
                np.testing.assert_allclose(gradient(i), gradient(ref), rtol=1e-9,
                                           atol=1e-13*max(abs(gradient(ref))))
                np.testing.assert_allclose(list(map(float, q)), list(map(float, qr)),
                                           rtol=1e-12, atol=0.)
                if v[1] == 0.:
                    for x, y in zip(q, qr):
                        np.testing.assert_allclose(gradient(x), gradient(y), atol=1e-26)
                if v[0] == 0.:
                    self.assertAlmostEqual(float(q[1]/(q[1]+q[3])), 1/3, places=12)
                    np.testing.assert_allclose(gradient(q[1]), gradient(qr[1]),
                                               rtol=1e-9, atol=0.)

    def test_moving_grid_against_voltage_differences(self):
        # A changed bias also changes the predictor. Recompute it at each step.
        # Millivolt-scale five-point stencils limit subtractive cancellation
        # of milliamp currents in the small-gds saturation cases.
        eps = 2.5e-4
        for length, bias in CASES + [(.6, (3.3, 1.9, 0., 0.))]:
            def values(v):
                i, q, _ = local.reduced(*v, length=length*1e-6)
                return np.array([i, *q])

            def derivative(dv):
                near = values(bias+dv) - values(bias-dv)
                far = values(bias+2*dv) - values(bias-2*dv)
                return (8*near - far)/(12*eps)

            fd = np.array([derivative(dv) for dv in eps*np.eye(4)]).T
            for mode in ("dense", "sparse"):
                i, q, _ = local.reduced(*variables(bias, mode), length=length*1e-6)
                a = values_and_slopes(i, q)
                np.testing.assert_allclose(a[0, 1:], fd[0], rtol=3e-6, atol=3e-12)
                np.testing.assert_allclose(a[1:, 1:], fd[1:], rtol=3e-6, atol=3e-21)
                np.testing.assert_allclose(a[1:].sum(0), 0., atol=1e-26)
                np.testing.assert_allclose(a[1:, 1:].sum(1), 0., atol=1e-26)

    def test_dc_load_line(self):
        for length, vg, vb, r in [(.5e-6, 2., 0., 1e3),
                                  (5e-6, 3.3, -3.3, 1e5),
                                  (1e-6, .3, -2., 1e4)]:
            def residual(vd):
                return vd - 3.3 + r*local.dc(vg, vd, vb, 0., length=length)

            def reference(vd):
                i, _, _ = local.evaluate(vg, vd, vb, 0., length=length, order=192)
                return vd - 3.3 + r*i

            for initial in (0., 3.3):
                actual, _ = load_newton(residual, initial)
                ref, _ = load_newton(reference, initial)
                self.assertLessEqual(abs(residual(actual)), 1e-9)
                self.assertAlmostEqual(actual, ref, delta=1e-9)
