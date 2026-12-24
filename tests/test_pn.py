"""Silicon junction equilibrium and non-equilibrium Jacobian checks."""

import math
import unittest

import numpy as np

from ADEngine import ADContext
from device.pn import Junction, NI, VT, edge_flux
from device.pn_solver import equilibrium


class TestJunction(unittest.TestCase):
    def test_midpoint_has_exactly_half_of_each_material(self):
        for count in (50, 200, 400, 800):
            with self.subTest(count=count):
                self.assertEqual(Junction(count).doping[count//2], 0.)
                self.assertEqual(Junction(count, nd=2e21).doping[count//2], 5e20)

    def test_contact_and_control_volume_charge(self):
        for size in (39, 40):
            j = Junction(size, na=3e21, nd=2e21)
            self.assertAlmostEqual(j.doping @ j.mesh.control_lengths / 1e15, -2., places=12)
            if size % 2 == 0:
                self.assertAlmostEqual(j.doping[size//2] / 1e21, -.5, places=12)
            x = equilibrium(j)
            self.assertLess(x.residual, 1e-10)
            np.testing.assert_allclose((x.n-x.p)[[0, -1]], [-3e21, 2e21], rtol=1e-12)
            self.assertAlmostEqual(x.psi[-1]-x.psi[0],
                                   VT*(math.asinh(3e21/(2*NI))+math.asinh(2e21/(2*NI))))

    def test_equilibrium(self):
        j = Junction(srh=True)
        p = equilibrium(j)
        self.assertAlmostEqual(p.psi[-1]-p.psi[0], .5952642933, places=9)
        np.testing.assert_allclose(p.n*p.p/NI**2, 1., rtol=5e-15)
        np.testing.assert_allclose(p.psi, -p.psi[::-1], atol=1e-13)
        for a in (p.jn, p.jp, p.recombination):
            self.assertTrue(np.all(a == 0.))
        self.assertLess(p.field[99], -5e5)
        self.assertAlmostEqual(-p.field @ j.mesh.edge_lengths, p.psi[-1]-p.psi[0])
        self.assertLess(p.residual, 1e-10)
        self.assertLessEqual(p.update, 1e-8)

    def test_local_derivatives(self):
        ctx = ADContext('dense', 6)
        values = np.array([-.9, .12, -.07, -.4, -.03, .02])
        direction = np.array([.03, -.2, .1, .5, .2, -.1])
        def flux(z):
            return edge_flux([ctx.Var(v, k) for k, v in enumerate(z)], .1, 2e-8)
        dx = 1e-6*direction
        for f, pos, neg in zip(flux(values), flux(values+dx), flux(values-dx)):
            fd = (float(pos)-float(neg))/2e-6
            self.assertLess(abs(fd - f.getDeriv() @ direction)/abs(fd), 1e-5)

    def test_scaled_jacobian_and_residual(self):
        j = Junction(17, srh=True)
        rng = np.random.default_rng(31)
        y = rng.normal(size=54) * .2
        y[:18] += np.linspace(-6, 7, 18)
        d = rng.normal(size=y.shape)
        r, jac = j.assemble(y, .01)
        np.testing.assert_allclose(j.residual(y, .01), r, atol=1e-15, rtol=1e-12)
        diff = (j.residual(y+1e-6*d, .01)-j.residual(y-1e-6*d, .01))/2e-6
        for block in np.split(np.arange(y.size), 3):
            mid = block[1:-1]
            rel = np.max(abs((jac@d-diff)[mid]))/np.max(abs(diff[mid]))
            self.assertLess(rel, 1e-5)
        np.testing.assert_allclose(jac@d, diff, rtol=1e-5, atol=1e-8)

    def test_bad_parameters(self):
        for kw in (dict(segments=True), dict(segments=1), dict(segments=7.2), dict(na=0),
                   dict(nd=-1.), dict(na='1e21'), dict(nd=math.inf), dict(srh=1)):
            with self.subTest(kw=kw), self.assertRaises((TypeError, ValueError)):
                Junction(**kw)
