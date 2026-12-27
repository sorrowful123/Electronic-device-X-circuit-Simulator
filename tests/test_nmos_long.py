"""Device isolation, physical gate, low-bias transport and terminal derivatives."""
from dataclasses import replace
import unittest

import numpy as np

from device import nmos
from device.nmos_dc import conductance
from examples import nmos_long


class ProcessTests(unittest.TestCase):
    def card(self, **changes):
        return replace(nmos.NMOSParameters(), **changes)

    def test_long_gate_and_physical_stack(self):
        card = self.card(oxide_thickness=9e-9, acceptors=1.7e23, flat_band=-.75)
        d = nmos.NMOS(5., parameters=card)
        np.testing.assert_allclose(d.x[d.gate[[0, -1]]], [-2.5e-6, 2.5e-6])
        self.assertAlmostEqual(d.y[0], -9e-9, delta=1e-20)
        self.assertEqual(d.y[d.interface], 0.)
        self.assertAlmostEqual(d.doping[d.center]/1e23, -1.7)
        eq = d.equilibrium(.9)
        np.testing.assert_allclose(eq.psi[d.gate], 1.65, atol=1e-13)
        np.testing.assert_allclose(eq.psi[d.offset+d.body], 0., atol=1e-13)
        self.assertTrue(np.all(np.array(eq.currents) == 0.))

    def test_invalid_process(self):
        for key, value in [('electron_mobility', -1.), ('thermal_voltage', 0.),
                           ('acceptors', np.nan), ('oxide_permittivity', False),
                           ('oxide_thickness', 0.), ('flat_band', np.inf), ('srh', 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.card(**{key: value})

    def test_transport_and_temperature_follow_instance(self):
        # With no SRH, scaling constant electron mobility scales Jn, not n or Jp.
        legacy = nmos.NMOS()
        card = self.card(thermal_voltage=.027, srh=False, electron_mobility=.06)
        def point(params):
            d = nmos.NMOS(parameters=params)
            return d.solve(d.equilibrium(.95), .95, .025)
        a = point(card)
        b = point(replace(card, electron_mobility=.03))
        np.testing.assert_allclose(b.n, a.n, rtol=1e-9)
        np.testing.assert_allclose(b.currents[0]/a.currents[0], .5, rtol=1e-6)
        np.testing.assert_allclose(a.psi[a.device.offset+a.device.source],
                                   .027*(np.arcsinh(1e24/2e16)+np.arcsinh(1e22/2e16)))
        np.testing.assert_allclose(conductance(b), conductance(b, method="central", step=1e-5),
                                   rtol=2e-6, atol=1e-7)
        self.assertAlmostEqual(legacy.y[0], -5e-9, delta=1e-20)
        eq = legacy.equilibrium(1.2)
        self.assertAlmostEqual(legacy.solve(eq, 1.2, .025).currents[0], 10.32962231, places=6)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.ref = nmos_long.reference()
        self.card = nmos_long.process(self.ref)

    def test_matched_boundary_and_geometry(self):
        d = nmos_long.transistor(self.ref, 1)
        self.assertAlmostEqual(np.ptp(d.x[d.gate]), 5e-6, delta=1e-18)
        self.assertAlmostEqual(d.y[0], -9e-9, delta=1e-19)
        self.assertAlmostEqual(d.parameters.acceptors/1e23, 1.767803749, places=8)
        eq = d.equilibrium(.9)
        self.assertAlmostEqual(eq.psi[d.gate[0]], 1.6586304246374, places=10)
        self.assertLess(np.ptp(eq.psi[d.offset+d.center-2:d.offset+d.center+3]), 1e-5)

    def test_charge_mobility_matches_fresh_solve_without_srh(self):
        d = nmos_long.transistor(self.ref, 1)
        p = d.solve(d.equilibrium(1.2), 1.2, .025)
        current, mu = nmos_long.charge_current(p, self.ref['theta_per_V'])
        self.assertGreater(mu, .025)
        self.assertLess(mu, .05)
        scaled = nmos.NMOS(5., parameters=replace(self.card, electron_mobility=mu))
        trial = scaled.solve(scaled.equilibrium(1.2), 1.2, .025)
        self.assertAlmostEqual(current/trial.currents[0], 1., places=8)
        with self.assertRaises(ValueError):
            nmos_long.charge_current(nmos.NMOS().equilibrium(.9), .7)

    def test_width_and_derivative_conventions(self):
        data = nmos_long.compare(self.ref, level=1, single=True)
        self.assertEqual(len(data), 1)
        r = data[0]
        self.assertEqual((r['vg_V'], r['vd_V']), (1.2, .025))
        self.assertTrue(8e-6 < r['constant_id_A'] < 11e-6)
        self.assertTrue(5e-6 < r['compact_id_A'] < 8e-6)
        self.assertLess(r['charge_gm_S'], r['constant_gm_S'])
        # The derivative must include d(mu_eff)/dVg, even as h tends to zero.
        fixed = r['constant_gm_S']*r['charge_mu_m2_Vs']/self.ref['mu0_m2_Vs']
        self.assertLess(r['charge_gm_S'], .98*fixed)
        self.assertLess(r['charge_gds_S'], r['constant_gds_S'])
        self.assertLess(r['fd_relative'], 1e-5)
        self.assertLess(r['charge_gm_S'], r['charge_gds_S'])
        self.assertLess(r['compact_gm_S'], r['compact_gds_S'])
