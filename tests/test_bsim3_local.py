"""Local depletion slope vs the secant in the separated-transport study."""
import unittest

import numpy as np

from examples.bsim3_compare import local_slope as local, separated as sep
from tests.test_bsim3_separated import direct_channel, gradient, variables


class LocalSlopeTests(unittest.TestCase):
    def test_current_against_potential_integral(self):
        # Independent 144-node quadrature in sqrt(psi), equations (391–392).
        # Columns are I [A] and gm, gds, gmb, gs [S].
        cases = [
            (4.7, [3.25, 1.81, 0., 0.],
             [1.136060051319e-3, 7.330579677378e-4, 7.415652640382e-5,
              2.601538410537e-4, -1.067368335195e-3]),
            (4.7, [3.25, 2.1, 0., 0.],
             [1.143208816800e-3, 7.903744041158e-4, 1.058700817312e-6,
              2.709269338677e-4, -1.062360038801e-3]),
            (.55, [3., 1.81, -2., 0.],
             [3.271737933279e-3, 2.978435553054e-3, 9.370316262280e-6,
              6.149852792443e-4, -3.602791148561e-3]),
        ]
        for mode in ("dense", "sparse"):
            for length, v, ref in cases:
                with self.subTest(mode=mode, length=length, v=v):
                    current, _, _ = local.evaluate(*variables(v, mode), length=length*1e-6)
                    np.testing.assert_allclose([float(current), *gradient(current)], ref,
                                               rtol=3e-9, atol=2e-14)

    def test_local_channel_in_position_space(self):
        # Shoot from the common source charge. A wrong current misses the drain.
        for length, vg, vd, vb in [(4.7, 3.25, 1.81, 0.), (4.7, 3.25, 2.1, 0.),
                                   (.55, 3., 1.81, -2.), (.5, 3.3, 3.3, 0.),
                                   (1., .9, .1, 0.)]:
            with self.subTest(length=length, vg=vg, vd=vd, vb=vb):
                s = sep.transport(vg, vd, vb, 0., length=length*1e-6)
                current, charges, _ = local.evaluate(vg, vd, vb, 0., length=s.length)
                j = current/(sep.WIDTH*sep.COX*sep.VSAT)
                end, ref = direct_channel(s, local_j=j)
                self.assertAlmostEqual(end, s.hd, delta=3e-9)
                np.testing.assert_allclose(charges, ref, rtol=2e-9, atol=1e-26)

    def test_zero_bias_value_and_first_derivatives_coincide(self):
        for mode in ("dense", "sparse"):
            v = variables([3.25, 0., 0., 0.], mode)
            s = sep.transport(*v)
            current, charges, _ = local.evaluate(*v)
            self.assertEqual(float(current), 0.)
            np.testing.assert_allclose(gradient(current), gradient(s.id), atol=1e-16)
            for q, ref in zip(charges, sep.charges(s)):
                self.assertAlmostEqual(float(q), float(ref), delta=1e-26)
                np.testing.assert_allclose(gradient(q), gradient(ref), atol=1e-26)
        for vd in (1e-14, -1e-14):
            current, _, _ = local.evaluate(3.25, vd, 0., 0.)
            self.assertAlmostEqual(current/vd, 1.121048186467e-3, delta=1e-14)

    def test_same_nodes_recover_analytic_secant(self):
        # Hold the quadrature and differentiation algorithm fixed. Only change n.
        for length, v in [(4.7, [3.25, 2.1, 0., 0.]), (1., [3.3, 1.8, 0., 0.]),
                          (.55, [3., 0., -2., 1.81])]:
            z = variables(v)
            s = sep.transport(*z, length=length*1e-6)
            current, q, _ = local.evaluate(*z, length=s.length, secant=True)
            for a, b, scale in zip((current, *q), (s.id, *sep.charges(s)),
                                   (1e-3, 1e-13, 1e-13, 1e-13, 1e-13)):
                self.assertAlmostEqual(float(a), float(b), delta=1e-9*scale)
                np.testing.assert_allclose(gradient(a), gradient(b), rtol=0, atol=1e-9*scale)

    def test_jacobians_conservation_and_reversal(self):
        swap = [0, 3, 2, 1]
        for length, v in [(4.7, [3.25, 1.81, 0., 0.]), (4.7, [3.25, 2.1, 0., 0.]),
                          (1., [.9, .1, 0., 0.]), (.55, [3., 1.81, -2., 0.]),
                          (.5, [3.3, 3.3, 0., 0.]), (1.5, [3.25, 3.3, 0., 0.])]:
            def evaluate(volts, order=96):
                i, q, _ = local.evaluate(*volts, length=length*1e-6, order=order)
                return (i, *q)

            def jac(volts, order=96):
                return np.array([gradient(x) for x in evaluate(volts, order)])

            eps = 1e-5
            fd = np.array([(np.array(evaluate(v+dv))-evaluate(v-dv))/(2*eps)
                           for dv in eps*np.eye(4)]).T
            for mode in ("dense", "sparse"):
                z = variables(v, mode)
                a = jac(z)
                fine = jac(z, 192)
                rev = jac(variables([v[i]+.25 for i in swap], mode))
                np.testing.assert_allclose(a[0], fd[0], rtol=3e-6, atol=3e-12)
                np.testing.assert_allclose(a[1:], fd[1:], rtol=3e-6, atol=3e-21)
                np.testing.assert_allclose(a[0], fine[0], rtol=0, atol=2e-13)
                np.testing.assert_allclose(a[1:], fine[1:], rtol=0, atol=4e-24)
                np.testing.assert_allclose(a[1:].sum(0), 0., atol=1e-26)
                np.testing.assert_allclose(a[1:].sum(1), 0., atol=1e-26)
                np.testing.assert_allclose(rev[0], -a[0, swap], atol=1e-15, rtol=0)
                np.testing.assert_allclose(rev[1:], a[1:][swap][:, swap], atol=1e-25, rtol=0)

    def test_deep_saturation_drain_charge_sensitivity(self):
        # Vary the drain twice, first at fixed Vg, then with the gate adjusted
        # to cancel the change in the DIBL term in K.
        rho = np.exp(-.5*.5/.085292860567)
        coeff = (rho + 2*rho*rho)*.0732483490
        bias = 3.3
        length = .5e-6
        _, q, _ = local.evaluate(*variables([bias, bias, 0., 0.]), length=length)
        qdg, qdd = gradient(q[1])[:2]
        self.assertLess(qdd, 0.)

        def qd(d, cancel):
            gate = bias - cancel*coeff*(np.hypot(d, .025) - np.hypot(bias, .025))
            return local.evaluate(gate, d, 0., 0., length=length)[1][1]

        eps = 1e-4
        for cancel in (False, True):
            fd = (qd(bias+eps, cancel) - qd(bias-eps, cancel))/(2*eps)
            predicted = qdd - cancel*qdg*coeff*bias/np.hypot(bias, .025)
            self.assertAlmostEqual(fd, predicted, delta=2e-23)
            if cancel:
                self.assertLess(abs(fd), 2e-23)

    def test_weak_inversion_preserves_small_mobile_charge(self):
        for mode in ("dense", "sparse"):
            i, (_, qd, _, qs), _ = local.evaluate(
                *variables([0., 3., -2., 0.], mode), length=.55e-6)
            self.assertAlmostEqual(float(i)/2.0352126829204e-24, 1., delta=1e-10)
            self.assertLess(float(qd), 0.)
            self.assertAlmostEqual(float(qd/(qd+qs)), 1/3, places=12)
            np.testing.assert_allclose(gradient(qs), 2*gradient(qd), rtol=1e-11, atol=0.)

    def test_resistive_load(self):
        from itertools import product
        from examples.bsim3_compare import body_study as load
        from tests.test_bsim3_separated import load_newton

        cases = product(load.LENGTHS, load.BULKS, load.GATES, load.RESISTANCES)
        for length, vb, vg, r in cases:
            def residual(vd):
                current, _, _ = local.evaluate(vg, vd, vb, 0., length=length)
                return vd - load.VDD + r*current

            roots = []
            for initial in (0., load.VDD):
                vd, count = load_newton(residual, initial)
                self.assertLessEqual(count, 40)
                self.assertLessEqual(abs(residual(vd)), load.TOL)
                roots.append(vd)
            self.assertAlmostEqual(*roots, delta=1e-8)
