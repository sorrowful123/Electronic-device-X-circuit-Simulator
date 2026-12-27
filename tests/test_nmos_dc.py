"""Independent terminal checks on the same low-bias 2D mesh."""
import unittest
from dataclasses import replace

import numpy as np

from device.nmos import NMOS
from device.nmos_dc import TERMINALS, conductance
from device.pn_solver import ConvergenceError


class BiasTests(unittest.TestCase):
    def test_independent_bias_common_shift_and_neutral_contacts(self):
        d = NMOS()
        eq = d.equilibrium(.9)
        p = d.solve(eq, .895, .03, source=.005, body=-.005)
        self.assertEqual((p.drain, p.source, p.body, p.gate), (.03, .005, -.005, .895))
        np.testing.assert_allclose(p.psi[d.gate], .895, atol=1e-14)
        for contact, voltage in zip(d.contacts, (.03, .005, -.005)):
            np.testing.assert_allclose(p.n[contact], eq.n[contact], rtol=2e-14)
            np.testing.assert_allclose(p.p[contact], eq.p[contact], rtol=2e-14)
            ids = d.offset+contact
            np.testing.assert_allclose(p.psi[ids]-eq.psi[ids], voltage, atol=1e-14)
            along = np.isin(d.edges, contact).all(axis=1)
            np.testing.assert_array_equal(p.jn[along], 0.)
            np.testing.assert_array_equal(p.jp[along], 0.)
        shifted = d.solve(eq, 1.095, .23, source=.205, body=.195)
        np.testing.assert_allclose(shifted.psi-p.psi, .2, atol=1e-12)
        np.testing.assert_allclose(shifted.currents, p.currents, rtol=1e-8, atol=1e-15)
        mirrored = d.solve(p, .895, .005, source=.03, body=-.005)
        np.testing.assert_allclose(mirrored.currents, np.array(p.currents)[[1, 0, 2, 3]],
                                   rtol=1e-8, atol=1e-15)

    def test_bad_bias(self):
        d = NMOS()
        eq = d.equilibrium(.9)
        for kwargs in (dict(source=np.inf), dict(body=np.nan)):
            with self.assertRaises(ValueError):
                d.solve(eq, .9, .025, **kwargs)

    def test_numpy_bias_arithmetic_matches_same_values_in_double_precision(self):
        d = NMOS()
        for dtype in (np.float16, np.float32):
            with self.subTest(dtype=dtype):
                gate, drain, source, body = map(dtype, (.895, .03, .005, -.005))
                eq = d.equilibrium(gate)
                p = d.solve(eq, gate, drain, source=source, body=body)
                along = np.isin(d.edges, d.body).all(axis=1)
                np.testing.assert_array_equal(p.jn[along], 0.)
                ref = d.solve(d.equilibrium(float(gate)), float(gate), float(drain),
                              source=float(source), body=float(body))
                np.testing.assert_allclose(p.currents, ref.currents, rtol=1e-11, atol=1e-20)
                residual = d.residual(p.state, gate, drain, source=source, body=body)
                self.assertLess(max(abs(residual)), 1e-10)


class ConductanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = NMOS()
        cls.eq = d.equilibrium(.9)
        cls.p = d.solve(cls.eq, .895, .03, source=.005, body=-.005)

    def test_current_order_sign_and_conservation(self):
        self.assertEqual(TERMINALS, ("D", "S", "B", "G"))
        g = conductance(self.p)
        self.assertEqual(g.shape, (4, 4))
        np.testing.assert_array_equal(g[3], 0.)
        self.assertGreater(g[0, 0], 0.)
        self.assertLess(g[0, 1], 0.)
        self.assertGreater(g[0, 2], 0.)
        self.assertGreater(g[0, 3], 0.)
        # No projection of the measured rows or columns onto either constraint.
        np.testing.assert_allclose(g.sum(axis=0), 0., atol=1e-8)
        np.testing.assert_allclose(g.sum(axis=1), 0., atol=1e-8)

    def test_direct_adjoint_and_resolved_perturbations(self):
        saved = self.p.state.copy()
        direct = conductance(self.p)
        np.testing.assert_allclose(conductance(self.p, method="adjoint"), direct,
                                   rtol=1e-7, atol=1e-13)
        for method, h in (("central", 5e-5), ("polynomial", 5e-4)):
            sampled = conductance(self.p, method=method, step=h)
            np.testing.assert_allclose(sampled, direct, rtol=1e-5, atol=1e-13)
        np.testing.assert_array_equal(self.p.state, saved)

    def test_equilibrium_has_zero_current_but_nonzero_output_conductance(self):
        g = conductance(self.eq)
        self.assertGreater(g[0, 0], 1.)
        np.testing.assert_allclose(g[:, 3], 0., atol=1e-13)
        np.testing.assert_allclose(g, g.T, rtol=1e-7, atol=1e-13)
        np.testing.assert_allclose(g, conductance(self.eq, method="central", step=5e-5),
                                   rtol=1e-5, atol=1e-13)

    def test_bad_method_and_step(self):
        with self.assertRaises(ValueError):
            conductance(self.eq, method="unknown")
        with self.assertRaises(ValueError):
            conductance(self.eq, method="direct", step=.001)
        for h in (0., -1., True, np.nan, np.inf, 1e-20):
            with self.assertRaises(ValueError):
                conductance(self.p, method="central", step=h)

    def test_reject_linearization_of_stale_state(self):
        stale = replace(self.p, gate=.85)
        for method, step in (("direct", None), ("central", 5e-5)):
            with self.assertRaises(ConvergenceError):
                conductance(stale, method=method, step=step)

    def test_reject_collapsed_outer_polynomial_samples(self):
        # At 0.9 V the first step rounds up one ULP and the second to the same value.
        with self.assertRaises(ValueError):
            conductance(self.eq, method="polynomial", step=7e-17)

    def test_off_state_body_current_with_all_terminals_perturbed(self):
        d = self.p.device
        p = d.solve(d.equilibrium(0.), 0., .025)
        h = 1e-5
        direction = np.array([1., -2., 3., 2.])

        def probe(t):
            return d.solve(p, 2*t, .025+t, source=-2*t, body=3*t).currents

        diff = np.subtract(probe(h), probe(-h))/(2*h)
        self.assertGreater(abs(diff[2]), 1e-10)
        np.testing.assert_allclose(conductance(p)@direction, diff, rtol=2e-6, atol=1e-20)
