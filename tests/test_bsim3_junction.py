"""Junction boundary study, G, D, B, S in SI units."""
import unittest

import numpy as np
from scipy.integrate import trapezoid

from examples.bsim3_compare import gradual, junction as model, separated as sep
from tests.test_bsim3_lateral import CASES
from tests.test_bsim3_separated import gradient, variables


class JunctionTests(unittest.TestCase):
    def test_nonuniform_thermal_equilibrium(self):
        for gate in (.3, 3.):
            r = model.solve(gate, 0., -1., 0., length=.55e-6, coupling=1.)
            self.assertEqual(r.current, 0.)
            self.assertGreater(np.ptp(r.psi), 1e-4)
            v = r.psi-sep.PSI-sep.UT*np.log(r.h/(sep.N*sep.UT))
            np.testing.assert_allclose(v, 1., rtol=0., atol=2e-14)
            np.testing.assert_allclose(r.psi, r.psi[::-1], atol=1e-13, rtol=0.)
            self.assertAlmostEqual(r.charges[1], r.charges[3], delta=1e-26)

    def test_fixed_contacts_and_cell_currents(self):
        for l, v in CASES:
            for coupling in (None, .25, 1.):
                r = model.solve(*v, length=l, coupling=coupling)
                hs, hd, _, k, _, uc = sep._inputs(*v, l, sep.VSAT)
                if coupling is None:
                    np.testing.assert_allclose(r.h[[0, -1]], [hs, hd], rtol=1e-11)
                dt = np.diff(r.t)
                u = np.diff(r.psi)/sep.UT
                # Solve the constant-field drift/diffusion law by its two
                # boundary values on each cell, independent of prefix sums.
                weights = np.ones_like(u)
                np.divide(u, np.expm1(u), out=weights, where=u != 0.)
                j = (np.exp(u)*r.h[:-1]-r.h[1:])*weights*sep.UT
                j /= np.hypot(uc*dt, np.diff(r.psi))
                expected = r.current/(sep.WIDTH*sep.COX*sep.VSAT)
                np.testing.assert_allclose(j, expected, rtol=1e-7)
                self.assertGreater(r.h.min(), 0.)
                self.assertAlmostEqual(sum(r.charges), 0., delta=1e-26)
                area = l*sep.WIDTH*sep.COX
                self.assertAlmostEqual(r.charges[0]/area, trapezoid(k-r.psi, r.t), delta=2e-10)

    def test_contact_flux_and_boltzmann_law(self):
        l, v = CASES[2]
        r = model.solve(*v, length=l, coupling=1., built_in=.98)
        edge = r.psi[[0, -1]]
        reservoirs = np.array([v[3]-v[2], v[1]-v[2]])
        np.testing.assert_allclose(edge-sep.PSI-sep.UT*np.log(r.h[[0, -1]]/(sep.N*sep.UT)),
                                   reservoirs, rtol=0., atol=1e-13)
        a = l*sep.WIDTH*sep.COX
        f = (gradual.EPS_SI/sep.COX/l)*(.98+reservoirs-edge)
        for terminal, weight, flux in [(3, 1-r.t, f[0]), (1, r.t, f[1])]:
            q = flux-trapezoid(weight*r.h, r.t)
            self.assertAlmostEqual(r.charges[terminal]/a, q, delta=1e-12)

    def test_implicit_slopes_and_conservation(self):
        for l, v in (CASES[0], CASES[2]):
            for coupling in (None, 1.):
                def evaluate(x):
                    r = model.solve(*x, length=l, coupling=coupling)
                    return r.current, *r.charges, r.mobile, *r.surface

                def diff(axis):
                    def f(step):
                        return np.array(evaluate(v+step*axis))
                    return (f(-2)-8*f(-1)+8*f(1)-f(2))/(12*step_size)

                step_size = 1e-4
                fd = np.array([diff(axis) for axis in step_size*np.eye(4)]).T
                for mode in ("dense", "sparse"):
                    jac = np.array([gradient(a) for a in evaluate(variables(v, mode))])
                    np.testing.assert_allclose(jac[0], fd[0], rtol=2e-6, atol=1e-10)
                    np.testing.assert_allclose(jac[1:6], fd[1:6], rtol=2e-6, atol=2e-20)
                    np.testing.assert_allclose(jac[6:], fd[6:], rtol=2e-6, atol=1e-9)
                    np.testing.assert_allclose(jac[1:5].sum(0), 0., atol=1e-26)
                    np.testing.assert_allclose(jac[1:6].sum(1), 0., atol=1e-25)
                    self.assertAlmostEqual(jac[0].sum(), 0., delta=1e-14)

    def test_ohmic_limit_and_small_bias(self):
        for gate in (.3, 3.):
            for c in (None, .25, 1., 4.):
                kw = dict(length=.55e-6, coupling=c)
                z = model.solve(*variables([gate, 0., -2., 0.]), **kw)
                conductance = z.current.getDeriv(1)
                self.assertGreater(conductance, 0.)
                self.assertEqual(z.current.getDeriv(0), 0.)
                for d in (1e-16, -1e-16):
                    r = model.solve(gate, d, -2., 0., **kw)
                    self.assertAlmostEqual(r.current/(d*conductance), 1., delta=2e-10)

    def test_source_drain_symmetry(self):
        for l, v in CASES:
            for c in (None, 1.):
                kw = dict(length=l, coupling=c)
                g, d, b, s = variables(v)
                a = model.solve(g, d, b, s, **kw)
                r = model.solve(g+.25, s+.25, b+.25, d+.25, **kw)
                self.assertAlmostEqual(float(a.current), -float(r.current), delta=1e-14)
                np.testing.assert_allclose(gradient(a.current), -gradient(r.current), atol=2e-13)
                np.testing.assert_allclose(a.psi, r.psi[::-1], rtol=1e-10)
                for y, i in zip(a.charges, (0, 3, 2, 1)):
                    self.assertAlmostEqual(float(y), float(r.charges[i]), delta=1e-24)
                    np.testing.assert_allclose(gradient(y), gradient(r.charges[i]), atol=1e-24)

    def test_bad_geometry(self):
        for c in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                model.solve(3., 1., 0., 0., length=1e-6, coupling=c)
        for args in (dict(built_in=np.nan), dict(cells=0), dict(cells=1.5)):
            with self.assertRaises(ValueError):
                model.solve(3., 1., 0., 0., length=1e-6, coupling=1., **args)

    def test_refinement_at_short_channel(self):
        l, v = CASES[2]
        for c in (None, 1.):
            def sample(n):
                r = model.solve(*variables(v), length=l, coupling=c, cells=n)
                return np.array([float(r.current), r.current.getDeriv(1),
                                 r.surface[1].getDeriv(1), float(r.mobile)])

            medium, fine, reference = map(sample, (256, 512, 1024))
            np.testing.assert_allclose(fine, reference, rtol=5e-4, atol=0.)
            self.assertLess(np.max(abs(fine/reference-1.)), .4*np.max(abs(medium/reference-1.)))

    def test_zero_bias_conductance_by_quadrature(self):
        # At equilibrium the incremental resistances of all cells add.
        # Use direct Gauss integration of 1/(beta*h), no transport solver.
        points, weights = np.polynomial.legendre.leggauss(16)
        for gate in (.3, 3.):
            v = (gate, 0., -2., 0.)
            length = .55e-6
            uc = sep._inputs(*v, length, sep.VSAT)[-1]
            for c in (None, 1.):
                r = model.solve(*variables(v), length=length, coupling=c)
                dt = np.diff(r.t)
                dp = np.diff(r.psi)
                psi = r.psi[:-1]+np.outer(.5*(points+1), dp)
                h = sep.N*sep.UT*np.exp((psi-sep.PSI-2.)/sep.UT)
                inv_beta = np.hypot(1., dp/(uc*dt))
                resistance = .5*weights @ (inv_beta/h) @ dt
                conductance = sep.WIDTH*sep.COX*sep.VSAT/(uc*resistance)
                self.assertAlmostEqual(r.current.getDeriv(1)/conductance, 1., delta=1e-12)
