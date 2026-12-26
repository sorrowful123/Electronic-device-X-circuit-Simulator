"""Field-dependent diffusion (359) with physical, unshifted terminal charges."""
import unittest

import numpy as np
from scipy.optimize import brentq

from examples.bsim3_compare import local_slope as local, separated as sep
from tests.test_bsim3_separated import direct_channel, gradient, variables


class DiffusionTests(unittest.TestCase):
    def test_secant_reproduces_previous_gds(self):
        # Independent secant integration, compact-saturation.md, F=1, in uS.
        v = variables([3.25, 1.81, 0., 0.])
        for rho, expected in [(1., 92.50), (.5, 84.10), (.25, 77.88)]:
            with self.subTest(rho=rho):
                i, _, _ = local.evaluate(*v, order=192, secant=True, rho_d=rho)
                self.assertAlmostEqual(i.getDeriv(1)*1e6, expected, delta=.005)

    def test_physical_diffusion_in_position_space(self):
        cases = [(4.7, 3.25, 1.81, 0.), (4.7, 3.25, 2.1, 0.),
                 (.55, 3., 1.81, -2.), (1., .9, .1, 0.)]
        for length, g, d, b in cases:
            state = sep.transport(g, d, b, 0., length=length*1e-6)
            for rho in (.5, .25):
                with self.subTest(length=length, d=d, rho=rho):
                    i, charges, _ = local.reduced(g, d, b, 0., length=state.length, rho_d=rho)
                    j = i/(sep.WIDTH*sep.COX*sep.VSAT)
                    hd, q = direct_channel(state, local_j=j, rho_d=rho)
                    self.assertAlmostEqual(hd, state.hd, delta=3e-9)
                    np.testing.assert_allclose(charges, q, rtol=2e-9, atol=1e-26)

    def test_low_field_and_vanishing_charge(self):
        for mode in ("dense", "sparse"):
            v = variables([3.25, 0., 0., 0.], mode)
            ref, q0, _ = local.reduced(*v)
            for rho in (.5, .25):
                i, q, _ = local.reduced(*v, rho_d=rho)
                self.assertEqual(float(i), 0.)
                np.testing.assert_allclose(gradient(i), gradient(ref), rtol=0, atol=1e-16)
                for a, b in zip(q, q0):
                    self.assertAlmostEqual(float(a), float(b), delta=1e-26)
                    np.testing.assert_allclose(gradient(a), gradient(b), rtol=0, atol=1e-26)
                for vd in (-1e-14, 1e-14):
                    i = local.dc(3.25, vd, 0., 0., rho_d=rho)
                    self.assertAlmostEqual(i/vd, ref.getDeriv(1), delta=1e-14)
                z = variables([0., 3., -2., 0.], mode)
                i, (_, qd, _, qs), _ = local.reduced(*z, length=.55e-6, rho_d=rho)
                self.assertLess(float(qd), 0.)
                self.assertAlmostEqual(float(qd/(qd+qs)), 1/3, places=12)
                np.testing.assert_allclose(gradient(qs), 2*gradient(qd), rtol=1e-10, atol=0.)

    def test_diffusion_floor_range(self):
        for run in (local.evaluate, local.reduced, local.dc):
            for rho in (0., -.1, 1.1, np.inf, np.nan):
                with self.assertRaises(ValueError):
                    run(3.25, 2.1, 0., 0., rho_d=rho)

    def test_quadrature_for_sharper_transition(self):
        # A sharper transition tests both the reference and the mapped rule.
        for length, d in [(.6e-6, 1.9), (1e-6, 2.), (.5e-6, 3.3)]:
            for rho in (.25, .5):
                with self.subTest(length=length, d=d, rho=rho):
                    z = variables([3.3, d, 0., 0.])
                    kwargs = dict(length=length, rho_d=rho)
                    i0, q0, _ = local.evaluate(*z, **kwargs, order=384)
                    for run in (local.evaluate, local.reduced):
                        i, q, _ = run(*z, **kwargs)
                        self.assertAlmostEqual(float(i), float(i0), delta=1e-14)
                        np.testing.assert_allclose(gradient(i), gradient(i0), rtol=0, atol=2e-13)
                        for a, b in zip(q, q0):
                            self.assertAlmostEqual(float(a), float(b), delta=1e-24)
                            np.testing.assert_allclose(gradient(a), gradient(b), rtol=0, atol=4e-24)
                    for mapped in (False, True):
                        i = local.dc(*z, **kwargs, mapped=mapped)
                        np.testing.assert_allclose(gradient(i), gradient(i0), rtol=0, atol=2e-13)

    def test_jacobian_by_voltage_differences_and_reversal(self):
        swap = [0, 3, 2, 1]
        for rho in (.5, .25):
            for length, v in [(4.7, [3.25, 1.81, 0., 0.]), (.6, [3.3, 1.9, 0., 0.]),
                              (.55, [3., 1.81, -2., 0.]), (1., [.9, .1, 0., 0.])]:
                def evaluate(volts):
                    i, q, _ = local.reduced(*volts, length=length*1e-6, rho_d=rho)
                    return np.array([i, *q])

                def stencil(dv):
                    return (8*(evaluate(v+dv) - evaluate(v-dv))
                            - (evaluate(v+2*dv) - evaluate(v-2*dv)))/(12*eps)

                eps = 2.5e-4
                fd = np.array([stencil(dv) for dv in eps*np.eye(4)]).T
                out = evaluate(variables(v))
                rev = evaluate(variables([v[i] for i in swap], "sparse"))
                a = np.array([gradient(x) for x in out])
                b = np.array([gradient(x) for x in rev])
                np.testing.assert_allclose(a[0], fd[0], rtol=3e-6, atol=3e-12)
                np.testing.assert_allclose(a[1:], fd[1:], rtol=3e-6, atol=3e-21)
                np.testing.assert_allclose(b[0], -a[0, swap], atol=1e-15, rtol=0.)
                np.testing.assert_allclose(b[1:], a[1:][swap][:, swap], atol=1e-25, rtol=0.)
                np.testing.assert_allclose(a[1:].sum(0), 0., atol=1e-26)
                np.testing.assert_allclose(a[1:].sum(1), 0., atol=1e-26)

    def test_current_order_and_guarded_fallback(self):
        # With fixed endpoints, lowering the high-field floor reduces |I|.
        for v in ([3.25, 1.81, 0., 0.], [3.25, 0., 0., 1.81]):
            currents = [abs(local.dc(*v, rho_d=rho)) for rho in (.25, .5, 1.)]
            self.assertTrue(currents[0] < currents[1] < currents[2])
        h = np.array([1., .25, 0.])
        n = np.array([1.3, 1.24, 1.2])
        a = np.array([.2, .5, .3])
        for rho in (.25, .5):
            # Force the guarded solve and verify the original law in e.
            j, _, _, w, *_ = local._coupled(h, n, 1., 1.6, a, .2,
                                            np.full_like(h, .02), rho_d=rho)
            e = j/(w*n)
            ratio = rho + (1-rho)/np.hypot(1., e)
            np.testing.assert_allclose(h*e/np.hypot(1., e) + n*sep.UT*ratio*e,
                                       j, rtol=2e-14, atol=0.)
            self.assertAlmostEqual(1.6*j, a @ w, delta=2e-14)

    def test_resistive_load_point(self):
        from tests.test_bsim3_separated import load_newton

        for rho in (1., .5, .25):
            def residual(vd):
                return vd - 3.3 + 1e3*local.dc(2., vd, 0., 0., length=.5e-6, rho_d=rho)

            def reference(vd):
                i, _, _ = local.evaluate(2., vd, 0., 0., length=.5e-6, order=384, rho_d=rho)
                return vd - 3.3 + 1e3*i

            expected = brentq(reference, 0., 3.3)
            for start in (0., 3.3):
                v, _ = load_newton(residual, start)
                self.assertAlmostEqual(v, expected, delta=1e-9)
                self.assertLessEqual(abs(residual(v)), 1e-9)
