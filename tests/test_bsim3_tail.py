"""Local two-region matching study, SI units and G,D,B,S order."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from ADEngine import ADContext
from examples.bsim3_compare import gradual, local_slope as local, separated as sep, tail
from tests.test_bsim3_lateral import CASES


def outputs(r):
    return r.current, *r.charges


def jac(length, z, mode="dense", **kwargs):
    ctx = ADContext(mode, 5)
    *v, fraction = [ctx.Var(x, k) for k, x in enumerate(z)]
    r = tail.probe(*v, length=length, fraction=fraction, **kwargs)
    return np.array([[a.getDeriv(k) for k in range(5)] for a in outputs(r)])


class TailTests(unittest.TestCase):
    def test_collapse_and_regular_pivot(self):
        for length, v in CASES:
            r = tail.probe(*v, length=length, fraction=0.)
            ref, q, _ = local.evaluate(*v, length=length, order=128)
            np.testing.assert_allclose(outputs(r), (ref, *q), rtol=1e-12, atol=0.)
            _, hd, _, k, _, _ = sep._inputs(*v, length, sep.VSAT)
            y = ((sep.GAMMA**2+4*(k-hd))**.5-sep.GAMMA)/2
            n = 1+sep.GAMMA/(2*y)
            self.assertAlmostEqual(r.pivot, 1+hd/(n*sep.UT), delta=1e-12)
            for mode in ("dense", "sparse"):
                du = jac(length, (*v, 0.), mode)[:, 4]
                self.assertLess(abs(du[0]), 2e-13)
                np.testing.assert_allclose(du[1:], 0., atol=2e-23)

    def test_integrate_tail_backwards_from_contact(self):
        # Independent drift/diffusion IVP from the Boltzmann contact to X.
        # Integral states use the true physical Ward–Dutton coordinate.
        for length, v in CASES:
            u = 5e-9/length
            r = tail.probe(*v, length=length, fraction=u)
            hs, hd, delta, k, nu, uc = sep._inputs(*v, length, sep.VSAT)
            a = gradual.CURVATURE*length**2
            g = r.field*length
            y = ((sep.GAMMA**2+4*(k-r.hx))**.5-sep.GAMMA)/2
            psi_d = y*y+g*u+.5*a*u*u
            hb = sep.N*sep.UT*np.exp((psi_d-sep.PSI-v[1]+v[2])/sep.UT)
            j = r.current/(sep.WIDTH*sep.COX*sep.VSAT)

            def rhs(s, state):
                h = state[0]
                psi = y*y+g*s+.5*a*s*s
                field = g+a*s
                dh = (h*field/np.hypot(1., field/uc)-j*uc)/sep.UT
                return dh, -(k-psi), (1-u+s)*h, sep.GAMMA*np.sqrt(psi), (u-s)*h

            sol = solve_ivp(rhs, (u, 0.), (hb, 0., 0., 0., 0.), method="DOP853",
                            atol=1e-16, rtol=2e-12)
            self.assertTrue(sol.success)
            hx, *q = sol.y[:, -1]
            self.assertAlmostEqual(hx, r.hx, delta=1e-11)
            i, core, _ = local._channel((hs, hx, delta-(hx-hd), k, nu, (1-u)*uc),
                                        (1-u)*length, 128, False, 1., mapped=False, dc_only=False)
            self.assertAlmostEqual(i, r.current, delta=1e-14)
            qg, qd, qb, qs = core
            expected = np.array([qg, (1-u)*qd, qb, qs+u*qd])
            q[1] -= sum(q)
            expected += length*sep.WIDTH*sep.COX*np.array(q)
            np.testing.assert_allclose(r.charges, expected, atol=2e-25, rtol=1e-10)

    def test_implicit_terminal_and_length_derivatives(self):
        for length, v in CASES:
            z = np.array([*v, 10e-9/length])
            step = np.array([1e-4]*4+[1e-12/length])

            def evaluate(x):
                return np.array(outputs(tail.probe(*x[:4], length=length, fraction=x[-1])))

            def diff(axis, h):
                return (evaluate(z-2*axis)-8*evaluate(z-axis)+8*evaluate(z+axis)
                        -evaluate(z+2*axis))/(12*h)

            fd = np.array([diff(a, h) for a, h in zip(np.diag(step), step)]).T
            for mode in ("dense", "sparse"):
                dy = jac(length, z, mode)
                np.testing.assert_allclose(dy[0], fd[0], rtol=2e-6, atol=3e-11)
                np.testing.assert_allclose(dy[1:], fd[1:], rtol=2e-6, atol=3e-20)
                np.testing.assert_allclose(dy[1:].sum(0), 0., atol=1e-26)
                np.testing.assert_allclose(dy[1:, :4].sum(1), 0., atol=1e-25)
                self.assertAlmostEqual(dy[0, :4].sum(), 0., delta=1e-14)

    def test_reversal(self):
        for length, (g, d, b, s) in CASES:
            u = 10e-9/length
            z = [g, d, b, s, u]
            r = [g+.25, s+.25, b+.25, d+.25, u]
            def values(x):
                return np.array(outputs(tail.probe(*x[:4], length=length, fraction=u)))

            perm = [0, 1, 4, 3, 2]
            sign = np.array([-1., 1., 1., 1., 1.])
            np.testing.assert_allclose(values(z), sign*values(r)[perm], rtol=1e-10, atol=0.)
            rev = jac(length, r)[perm][:, [0, 3, 2, 1, 4]]
            np.testing.assert_allclose(jac(length, z), sign[:, None]*rev, rtol=2e-7, atol=1e-26)

    def test_low_field_quadratic_length(self):
        for gate in (.3, 3.):
            for d in (0., 1e-16, -1e-16, 1e-5, -1e-5):
                ctx = ADContext("dense", 4)
                v = [ctx.Var(x, k) for k, x in enumerate((gate, d, -2., 0.))]
                u = .01*(v[1]-v[3])**2
                r = tail.probe(*v, length=.55e-6, fraction=u)
                ref = local.dc(*v, length=.55e-6, mapped=False, order=128)
                self.assertAlmostEqual(r.current.getDeriv(1)/ref.getDeriv(1), 1., delta=2e-10)
                if d:
                    self.assertAlmostEqual(float(r.current)/float(ref), 1., delta=2e-10)
                else:
                    self.assertEqual(float(r.current), 0.)

    def test_onset_curvature_from_local_solution(self):
        for length, v in CASES[:3]:
            hs, hd, delta, k, nu, uc = sep._inputs(*v, length, sep.VSAT)
            p = gradual.profile(*v, length=length, t=1.)
            beta = 1./np.hypot(1., p.field*length/uc)
            n = 1+sep.GAMMA/(2*np.sqrt(p.psi))
            gap = gradual.CURVATURE*(1-p.surface)*length**2
            dz = hd*(1-beta**3)*gap/(sep.UT+hd/n)
            step = ADContext("dense", 1).Var(hd, 0)
            i, q, _ = local._channel((hs, step, delta, k, nu, uc), length, 128,
                                     False, 1., mapped=False, dc_only=False)
            expected = np.array([a.getDeriv(0) for a in (i, *q)])*dz
            u = 1e-12/length
            def derivative(f):
                return jac(length, (*v, f))[:, 4]
            diff = (-1.5*derivative(0.)+2*derivative(u)-.5*derivative(2*u))/u
            np.testing.assert_allclose(diff[0], expected[0], rtol=1e-6, atol=5e-11)
            np.testing.assert_allclose(diff[1:], expected[1:], rtol=1e-6, atol=2e-20)

    def test_invalid_or_unbracketed_tail(self):
        for kwargs in (dict(fraction=-.1), dict(fraction=1.), dict(fraction=np.nan),
                       dict(fraction=.01, curvature=-1.), dict(fraction=.01, curvature=np.inf),
                       dict(fraction=.01, tail_order=0), dict(fraction=.9)):
            with self.assertRaises(ValueError):
                tail.probe(3., .1, 0., 0., length=4.7e-6, **kwargs)
        with self.assertRaises(ValueError):
            tail.probe(3., 0., 0., 0., length=.55e-6, fraction=.01)

    def test_onset_voltage_slopes(self):
        # Stress only. Deliberately start all three trial lengths at A.
        length, (g, d0, b, s) = CASES[0]

        def slope(offset, power):
            d = ADContext("dense", 1).Var(d0+offset, 0)
            u = 0. if offset <= 0. else 20e-9/length*((d-d0)/.2)**power
            r = tail.probe(g, d, b, s, length=length, fraction=u)
            return np.array([a.getDeriv(0) for a in (r.current, r.charges[0])])

        # Extrapolate the square-root right limit using two positive offsets.
        right = 2*slope(1e-8, .5)-slope(4e-8, .5)
        jump = (right-slope(0., .5))*[1e6, 1e15]
        np.testing.assert_allclose(jump, [-7.969084, 2.907288], rtol=2e-5)
        for power in (1., 2.):
            np.testing.assert_allclose(slope(1e-9, power), slope(-1e-9, power),
                                       rtol=5e-8, atol=0.)

    def test_smooth_length_can_still_reduce_conductance(self):
        # A fully smooth length is not sufficient to keep gds nonnegative.
        for l, g, d in ((1.8, 3., 2.1), (2.8, 3.25, 3.3)):
            def current(v, fixed=False):
                u = .02/l*v*v/(v*v+.2**2)
                return tail.probe(g, v, 0., 0., length=l*1e-6,
                                  fraction=float(u) if fixed else u).current

            var = ADContext("dense", 1).Var(d, 0)
            ad = current(var).getDeriv(0)
            self.assertGreater(current(var, fixed=True).getDeriv(0), 0.)
            self.assertLess(ad, 0.)
            for h in (.001, .002):
                a = (current(d+h)-current(d-h))/(2*h)
                b = (current(d+2*h)-current(d-2*h))/(4*h)
                self.assertAlmostEqual(ad, (4*a-b)/3, delta=1e-13)
