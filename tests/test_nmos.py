"""Independent checks for the low-drain-bias 2D transistor."""
import unittest

import numpy as np

from device.nmos import NMOS, ND, DEPTH
from device.mos import NA, NI, VT
from device.pn_solver import ConvergenceError


class TransistorTests(unittest.TestCase):
    def test_equilibrium_contacts_and_interface(self):
        d = NMOS(.5, 1)
        p = d.equilibrium(.9)
        self.assertEqual(p.psi.size, len(d.stack.points))
        self.assertEqual(p.n.size, len(d.mesh.points))
        self.assertLess(p.n.size, p.psi.size)
        np.testing.assert_allclose(p.psi[d.gate], .9, atol=1e-14)
        np.testing.assert_allclose(p.psi[d.offset+d.body], 0., atol=1e-14)
        built = VT*(np.arcsinh(ND/(2*NI))+np.arcsinh(NA/(2*NI)))
        np.testing.assert_allclose(p.psi[d.offset+d.source], built, atol=1e-12)
        np.testing.assert_allclose(p.n*p.p, NI**2, rtol=2e-14)
        for v in (p.currents, p.jn, p.jp):
            np.testing.assert_array_equal(v, 0.)
        self.assertGreater(p.n[d.center], NA)
        np.testing.assert_allclose(p.psi.reshape(-1,len(d.x)), p.psi.reshape(-1,len(d.x))[:, ::-1],
                                   atol=1e-11)
        # The interface's horizontal face belongs to silicon only.
        i, j = d.edges.T
        edge = (i == d.center) & (j == d.center+1)
        self.assertAlmostEqual(d.faces[edge].item()/d.y[d.interface+1], .5)
        total = ND*2*250e-9*DEPTH-NA*(np.ptp(d.x)*2e-6-2*250e-9*DEPTH)
        self.assertAlmostEqual(d.doping @ d.mesh.areas/total, 1., delta=1e-12)

    def test_bias_and_current_cut(self):
        d = NMOS(1., 1)
        measured = []
        for gate in (0., .9, 1.2):
            eq = d.equilibrium(gate)
            p = d.solve(eq, gate, .05)
            self.assertGreater(p.iterations, 0)
            self.assertGreater(p.currents[0], 0.)
            self.assertEqual(p.currents[3], 0.)
            self.assertTrue(np.all(p.n > 0) and np.all(p.p > 0))
            # Right half includes some back-contact current.
            x = np.asarray(d.mesh.points)[:, 0]
            i, j = d.edges.T
            right = (x > 0).astype(float)
            cut = (right[i]-right[j]) @ (d.faces*(p.jn+p.jp))
            self.assertAlmostEqual(cut, p.currents[0]+p.back_right,
                                   delta=2e-14+1e-6*p.currents[0])
            self.assertLess(abs(sum(p.currents)), 2e-14+1e-6*p.currents[0])
            self.assertLess(p.residual, 1e-10)
            measured.append(p.currents[0])
        self.assertGreater(measured[2], measured[1])
        self.assertGreater(measured[1], 1e4*measured[0])

    def test_biased_contacts_remain_neutral_and_equipotential(self):
        d = NMOS()
        eq = d.equilibrium(.9)
        p = d.solve(eq, .9, .05)
        for contact, voltage in zip(d.contacts, (.05, 0., 0.)):
            np.testing.assert_allclose(p.n[contact]*p.p[contact], NI**2, rtol=2e-14)
            np.testing.assert_allclose(p.n[contact], eq.n[contact], rtol=2e-14)
            np.testing.assert_allclose(p.p[contact], eq.p[contact], rtol=2e-14)
            np.testing.assert_allclose(p.psi[d.offset+contact]-eq.psi[d.offset+contact],
                                       voltage, atol=1e-14)
            along = np.isin(d.edges, contact).all(axis=1)
            np.testing.assert_array_equal(p.jn[along], 0.)
            np.testing.assert_array_equal(p.jp[along], 0.)

    def test_jacobian_on_perturbed_state(self):
        d = NMOS(.5, 1)
        z = d.equilibrium(.75).state
        rng = np.random.default_rng(17)
        z = z + rng.normal(0., .15, z.size)
        direction = rng.normal(size=z.size)
        args = (.77, .01)
        h = 1.e-6
        fd = (d.residual(z+h*direction, *args)-d.residual(z-h*direction, *args))/(2*h)
        product = d.jacobian(z, *args)@direction
        np.testing.assert_allclose(product, fd, rtol=1.e-5, atol=1.e-12)

    def test_invalid_and_failed_trials(self):
        for args in ((.8, 1), (.5, 0), (.5, True)):
            with self.assertRaises(ValueError):
                NMOS(*args)
        d = NMOS()
        eq = d.equilibrium(0.)
        saved = eq.state.copy()
        with self.assertRaises(ConvergenceError):
            d.solve(eq, 0., .01, max_iterations=0)
        with self.assertRaises(ValueError):
            d.solve(eq, np.nan, 0.)
        with self.assertRaises(ValueError):
            NMOS().solve(eq, 0., .01)
        np.testing.assert_array_equal(eq.state, saved)
