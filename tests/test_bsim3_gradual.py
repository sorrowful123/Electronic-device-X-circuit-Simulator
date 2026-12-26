"""Independent checks of the gradual-channel diagnostic (SI units)."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from examples.bsim3_compare import gradual, local_slope as local, separated as sep


CASES = [(4.7e-6, (3.25, 1.81, 0., 0.)), (4.7e-6, (3.25, 2.1, 0., 0.)),
         (.55e-6, (3., 1.81, -2., 0.)), (1e-6, (.9, .1, 0., 0.))]


class GradualTests(unittest.TestCase):
    def test_reference_fields_and_depletion_depth(self):
        for (length, v), field in zip(CASES[:3], (3.36, 15.38, 47.27)):
            p = gradual.profile(*v, length=length, t=[0., 1.])
            self.assertAlmostEqual(p.field[1]*1e-6, field, delta=.005)
            np.testing.assert_allclose(gradual.CURVATURE*p.depth**2, 2*p.psi, rtol=2e-15)
            self.assertGreater(p.surface[1], p.surface[0])

    def test_flat_channel_and_small_signal(self):
        t = np.linspace(0., 1., 9)
        for rho in (1., .25):
            def sample(vd):
                return gradual.profile(3.25, vd, 0., 0., length=4.7e-6, t=t, rho_d=rho)

            p = sample(0.)
            np.testing.assert_array_equal(p.field, 0.)
            np.testing.assert_array_equal(p.surface, 0.)
            np.testing.assert_array_equal(p.edge, 0.)
            np.testing.assert_allclose(p.dx_dt, 4.7e-6, rtol=1e-15)
            for d in (-1e-14, 1e-14):
                a, b = sample(d), sample(2*d)
                self.assertTrue(np.all(a.surface > 0.))
                np.testing.assert_allclose(b.surface, 4*a.surface, rtol=1e-12)
                np.testing.assert_allclose(b.edge, 4*a.edge, rtol=1e-12)
                np.testing.assert_allclose(a.dx_dt, 4.7e-6, rtol=1e-12)

    def test_reverse_and_common_offset(self):
        t = np.linspace(0., 1., 101)
        for length, (g, d, b, s) in CASES:
            for rho in (1., .5, .25):
                kwargs = dict(length=length, t=t, rho_d=rho)
                f = gradual.profile(g, d, b, s, **kwargs)
                r = gradual.profile(g+.25, s+.25, b+.25, d+.25, **kwargs)
                np.testing.assert_allclose(f.field, -r.field[::-1], rtol=1e-11)
                for name in ("depth", "dx_dt", "surface", "edge", "psi"):
                    np.testing.assert_allclose(getattr(f, name), getattr(r, name)[::-1], rtol=1e-11)

    def test_invalid_coordinates_and_transport(self):
        for t in (-.01, 1.01, [0., np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                gradual.profile(3., 1., 0., 0., length=1e-6, t=t)
        for rho in (0., np.nan, 1.1):
            with self.assertRaises(ValueError):
                gradual.profile(3., 1., 0., 0., length=1e-6, t=1., rho_d=rho)

    def test_curvature_at_fixed_physical_depth(self):
        # Integrate in physical x, solving the unsquared velocity law at every
        # step. Differentiate the resulting potential with z held constant.
        for length, v in CASES:
            for rho in (1., .25):
                p = gradual.profile(*v, length=length, t=.9, rho_d=rho)
                _, _, _, k, _, uc = sep._inputs(*v, length, sep.VSAT)
                j = local.dc(*v, length=length, rho_d=rho)/(sep.WIDTH*sep.COX*sep.VSAT)

                def rhs(x, y):
                    root = np.sqrt(y[0])
                    h = k-y[0]-sep.GAMMA*root
                    b = (1+sep.GAMMA/(2*root))*sep.UT

                    def residual(e):
                        u = 1/np.hypot(1., e)
                        return e*(h*u + b*(rho+(1-rho)*u))-j

                    return [uc/length*brentq(residual, 0., 2*j/(rho*b), xtol=1e-16)]

                step = min(length*1e-4, 1e-3/float(p.field))

                def trace(sign):
                    s = solve_ivp(rhs, (0., sign*2*step), [float(p.psi)],
                                  t_eval=sign*step*np.arange(3), rtol=1e-12, atol=1e-14)
                    self.assertTrue(s.success)
                    return s.y[0]

                psi = np.r_[trace(-1)[:0:-1], trace(1)]
                for fraction in (0., .35, .9):
                    z = fraction*p.depth
                    potential = (np.sqrt(psi)-np.sqrt(gradual.CURVATURE/2)*z)**2
                    diff = potential @ np.array([-1., 16., -30., 16., -1.])
                    measured = diff/(12*step**2*gradual.CURVATURE)
                    expected = (1-fraction)*p.surface + fraction*p.edge
                    np.testing.assert_allclose(measured, expected, rtol=2e-5, atol=2e-9)

    def test_integrated_residual_is_net_lateral_flux(self):
        # Check both the x Jacobian and Leibniz's rule at a moving edge.
        nodes, weights = np.polynomial.legendre.leggauss(384)
        for length, v in CASES:
            for rho in (1., .5, .25):
                p = gradual.profile(*v, length=length, t=(1+nodes)/2, rho_d=rho)
                ends = gradual.profile(*v, length=length, t=[0., 1.], rho_d=rho)
                dx = weights*p.dx_dt/2
                self.assertAlmostEqual(dx.sum()/length, 1., delta=2e-12)
                lhs = gradual.CURVATURE*(dx @ (p.depth*p.mean))
                rhs = .5*np.diff(ends.depth*ends.field)[0]
                self.assertAlmostEqual(lhs/rhs, 1., delta=1e-9)
                _, (_, _, qb, _), _ = local.reduced(*v, length=length, rho_d=rho)
                charge = sep.WIDTH*gradual.EPS_SI*gradual.CURVATURE*(dx @ p.depth)
                self.assertAlmostEqual(charge/(-qb), 1., delta=2e-12)
