"""Differential CLM and barrier probes. No fitted CLM law is assumed."""
import unittest

import numpy as np
from scipy.integrate import quad

from ADEngine import ADContext
from examples.bsim3_compare import clm, local_slope as local, separated as sep

CASES = [(4.7e-6, (3.25, 1.81, 0., 0.)), (4.7e-6, (3.25, 2.1, 0., 0.)),
         (.55e-6, (3., 1.81, -2., 0.)), (1e-6, (.9, .1, 0., 0.))]


def result(length, v, **options):
    i, q, e = clm.probe(*v[:4], length=length, shortening=v[4], lowering=v[5], **options)
    return i, *q, e


def jac(length, v, mode="dense", **options):
    ctx = ADContext(mode, 6)
    z = [ctx.Var(x, i) for i, x in enumerate(v)]
    return np.array([[x.getDeriv(i) for i in range(6)]
                     for x in result(length, z, **options)])


class CLMTests(unittest.TestCase):
    def test_baseline_and_gate_equivalence(self):
        for length, v in CASES:
            for shift in (0., .02):
                i, q, _ = local.reduced(v[0]+shift, *v[1:], length=length)
                vals = result(length, (*v, 0., shift))
                np.testing.assert_allclose(vals[:5], (i, *q), rtol=1e-12, atol=0.)
                a = jac(length, (*v, 0., shift))
                np.testing.assert_allclose(a[:, 5], a[:, 0], rtol=1e-12, atol=0.)

    def test_length_response_at_fixed_electrostatics(self):
        # Independent current derivative via direct integration of (417).
        for length, v in CASES:
            hs, hd, _, k, _, uc = sep._inputs(*v, length, sep.VSAT)
            i = local.dc(*v, length=length)
            j = i/(sep.WIDTH*sep.COX*sep.VSAT)

            def weights(h):
                y = (np.sqrt(sep.GAMMA**2+4*(k-h))-sep.GAMMA)/2
                n = 1+sep.GAMMA/(2*y)
                p, r = sep._p(h, n*sep.UT, j)
                return p/n, -p*h*j/(n*(r**3-h*j*j))

            def phi(h):
                w, wj = weights(h)
                return w-j*wj

            mass = quad(phi, hd, hs, epsabs=1e-14)[0]
            expected = uc*j/mass
            a = jac(length, (*v, 0., 0.))
            response = a[0, 4]/i
            self.assertAlmostEqual(response, expected, delta=2e-10)
            self.assertLess(response, 1.)
            self.assertGreater(response, 0.)
            moment = quad(lambda h: (h-hd)*phi(h), hd, hs, epsabs=1e-15)[0]
            dm = -a[2, 4]-a[4, 4]
            self.assertAlmostEqual(dm/(length*sep.WIDTH*sep.COX), -moment/mass, delta=1e-10)
            self.assertLess(dm, 0.)

    def test_zero_bias_and_blind_current_row(self):
        z = (3.25, 0., 0., 0., 0., 0.)
        for mode in ("dense", "sparse"):
            a = jac(4.7e-6, z, mode)
            np.testing.assert_array_equal(a[0, 4:], 0.)
            np.testing.assert_allclose(a[1:5, 4], 0., atol=1e-26)
            self.assertAlmostEqual(a[0, 1], 1.121048186467e-3, places=13)
            for vd in (-1e-14, 1e-14):
                vals = result(4.7e-6, (z[0], vd, *z[2:]))
                self.assertAlmostEqual(vals[0]/vd, a[0, 1], delta=1e-14)
                self.assertAlmostEqual(vals[-1]/vd, a[-1, 1], delta=1e-7)

    def test_all_derivatives_and_conservation(self):
        for length, v in CASES:
            z = np.array([*v, .0, .0])
            delta = 2e-5

            def diff(axis):
                def f(t):
                    return np.array(result(length, z+t*axis, mapped=False, order=192))
                return (f(-2)-8*f(-1)+8*f(1)-f(2))/(12*delta)

            fd = np.array([diff(axis) for axis in delta*np.eye(6)]).T
            for mode in ("dense", "sparse"):
                a = jac(length, z, mode)
                np.testing.assert_allclose(a[0], fd[0], rtol=1e-6, atol=2e-12)
                np.testing.assert_allclose(a[1:5], fd[1:5], rtol=1e-6, atol=2e-21)
                np.testing.assert_allclose(a[5], fd[5], rtol=1e-6, atol=.05)
                np.testing.assert_allclose(a[1:5].sum(axis=0), 0., atol=1e-26)
                np.testing.assert_allclose(a[1:5, :4].sum(axis=1), 0., atol=1e-26)

    def test_swap_contacts_and_move_tail(self):
        perm = [0, 3, 2, 1, 4, 5]
        for length, v in CASES:
            z = np.array([*v, .01, .005])
            rev = z[perm].copy()
            rev[:4] += .25
            for mode in ("dense", "sparse"):
                a = jac(length, z, mode)
                b = jac(length, rev, mode, at_source=True)[:, perm]
                np.testing.assert_allclose(b[0], -a[0], rtol=0, atol=1e-15)
                np.testing.assert_allclose(b[-1], -a[-1], rtol=0, atol=1e-5)
                np.testing.assert_allclose(b[1:5], a[1:5][perm[:4]], rtol=0, atol=1e-25)

    def test_invalid_transport_length(self):
        for s in (1., 1.01, np.nan, -np.inf):
            with self.assertRaises(ValueError):
                clm.probe(3., 1., 0., 0., length=1e-6, shortening=s)

    def test_tail_field_only_defined_at_anchor(self):
        for s, field in ((.01, 1e6), (0., np.nan)):
            with self.assertRaises(ValueError):
                clm.probe(3., 1., 0., 0., length=1e-6, shortening=s, tail_field=field)

    def test_same_current_slope_opposite_mobile_charge_slopes(self):
        # BSIM3v3.3.0 demo card, short geometry C in compact-clm.md.
        length, v = CASES[2]
        a = jac(length, (*v, 0., 0.))
        g = a[0, [1, 4, 5]]
        dm = -(a[2]+a[4])[[1, 4, 5]]
        target = 203.733622e-6
        rates = (target-g[0])/g[1:]
        np.testing.assert_allclose(rates, [.09521779, .06525684], atol=1e-8)
        np.testing.assert_allclose((dm[0]+dm[1:]*rates)*1e15, [-4.10374, 2.27300], atol=1e-5)
        i, *_, field = result(length, (*v, 0., 0.))
        self.assertAlmostEqual(field*1e-6, 47.27198, delta=1e-5)
        self.assertAlmostEqual(i*1e6, 3271.73793, delta=1e-5)

    def test_cutting_same_profile_changes_nothing_to_first_order(self):
        for length, v in CASES:
            *_, edge = result(length, (*v, 0., 0.))
            self.assertGreater(edge, 0.)
            for mode in ("dense", "sparse"):
                ref = jac(length, (*v, 0., 0.), mode)[:5, 4]
                for ratio in (1., .4):
                    a = jac(length, (*v, 0., 0.), mode, tail_field=ratio*edge)
                    want = (1-ratio)*ref
                    self.assertAlmostEqual(a[0, 4], want[0], delta=2e-13)
                    np.testing.assert_allclose(a[1:5, 4], want[1:], rtol=0, atol=5e-23)
