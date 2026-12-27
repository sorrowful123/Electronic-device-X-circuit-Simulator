"""Opt-in long-channel PB charge model. SI, G/D/B/S terminal order."""
from dataclasses import replace
import unittest

import numpy as np

from ADEngine import ADContext
from device import mos, pn
from device.pb_channel import PBChannel
from examples.nmos_load import load_line, solve_load


class Electrostatics(unittest.TestCase):
    def test_reference_capacitor_and_flat_band_slope(self):
        model = PBChannel(acceptors=mos.NA, intrinsic=pn.NI, cox=mos.COX,
                          thermal_voltage=pn.VT, flat_band=0.)
        ad = ADContext("dense", 1)
        for v in (-1., -.05, -1e-10, 0., 1e-10, .05, .7, 1.4):
            ref = mos.reference(v)
            q = model.sheet(ad.Var(v, 0))
            self.assertAlmostEqual(float(q.surface), ref.surface, delta=1e-13)
            gate = -(q.electrons + q.bulk)
            self.assertAlmostEqual(float(gate), ref.charge, delta=2e-16)
            self.assertAlmostEqual(gate.getDeriv(0), ref.capacitance, delta=2e-13)
            if v:
                self.assertLess(float(q.bulk)*v, 0)
                self.assertLess(float(q.electrons)*v, 0)
            else:
                self.assertEqual(float(q.bulk), 0.)
                self.assertEqual(float(q.electrons), 0.)

    def test_independent_vertical_integral_and_charge_balance(self):
        m = PBChannel()
        # Frozen 96-point reference integral, 27 C, 9 nm oxide.
        q = m.sheet(.65)
        self.assertAlmostEqual(q.surface, .80947409107, delta=1e-10)
        self.assertAlmostEqual(q.electrons, -1.00194562191e-5, delta=1e-14)
        self.assertAlmostEqual(q.bulk, -.00210269636703, delta=1e-13)
        self.assertAlmostEqual(-q.electrons/(pn.Q*q.density)*1e9, 1.293265624, places=7)
        for v in (-1.5, m.flat_band, .55, .8, 1.5):
            for vn in (0., .025, .05):
                q = m.sheet(v, vn)
                self.assertAlmostEqual(q.bulk + q.electrons,
                                       m.cox*(q.surface+m.flat_band-v), delta=2e-15)

    def test_invalid_inputs(self):
        for name in ('width', 'length', 'thermal_voltage', 'acceptors',
                     'intrinsic', 'cox', 'mobility', 'clm', 'theta'):
            with self.assertRaises(ValueError):
                PBChannel(**{name: -1.})
        for x in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                PBChannel().evaluate(.7, x, 0., 0.)

    def test_local_bias_partials_on_both_sides_of_flat_band(self):
        m = PBChannel()
        for g in (-1., m.flat_band, .65, 1.5):
            def values(a, b):
                q = m.sheet(a, b)
                return (q.surface, q.electrons, q.bulk, q.density)
            v = np.array([g, .025])
            ctx = ADContext("dense", 2)
            y = values(ctx.Var(g, 0), ctx.Var(.025, 1))
            jac = np.array([f.getDeriv() for f in y])
            h = 2e-6
            for k, step in enumerate(np.eye(2)*h):
                fd = np.subtract(values(*(v+step)), values(*(v-step)))/(2*h)
                np.testing.assert_allclose(jac[:3, k], fd[:3], rtol=2e-6, atol=2e-12)
                np.testing.assert_allclose(jac[3, k], fd[3], rtol=2e-6, atol=1.)

    def test_bad_material_or_high_injection(self):
        with self.assertRaises(ValueError):
            PBChannel(acceptors=True)
        with self.assertRaises(ValueError):
            PBChannel().sheet(.5, -1.)
        with self.assertRaises(ValueError):
            PBChannel().evaluate(-1., .5, 0., -1.)


class Terminals(unittest.TestCase):
    def test_charge_area_and_zero_bias_conductance(self):
        m = PBChannel()
        for g in (-1., m.flat_band, .55, .9, 1.5):
            z = ADContext('dense', 1).Var(0., 0)
            r = m.evaluate(g, z, 0., 0.)
            s = m.sheet(g)
            area = m.width*m.length
            gate, drain, bulk, source = map(float, r.charges)
            self.assertAlmostEqual(gate/area, -s.bulk-s.electrons, delta=1e-14)
            self.assertAlmostEqual(drain, source, delta=1.e-27)
            self.assertAlmostEqual((drain+source)/area, min(0., s.electrons), delta=1e-14)
            self.assertEqual(float(r.currents[1]), 0.)
            gd = m.mobility*m.width/m.length*max(0., -s.electrons)
            np.testing.assert_allclose(r.currents[1].getDeriv(0), gd, rtol=1e-11, atol=1e-22)

    def test_ward_dutton_moment_in_physical_position(self):
        m = PBChannel()
        g, d = .6, .05
        r = m.evaluate(g, d, 0., 0.)
        # Independent cumulative trapezoids in Vn and then in x/L.
        from scipy.integrate import cumulative_trapezoid, trapezoid
        v = np.linspace(0., d, 1601)
        sheets = [m.sheet(g, x) for x in v]
        q = np.array([s.electrons for s in sheets])
        x = cumulative_trapezoid(-q, v, initial=0.)
        np.testing.assert_allclose(r.currents[1], m.mobility*m.width/m.length*x[-1],
                                   rtol=3e-6)
        x /= x[-1]
        area = m.width*m.length
        np.testing.assert_allclose(r.charges[1:], area*np.array([
            trapezoid(q*x, x), trapezoid([s.bulk for s in sheets], x),
            trapezoid(q*(1-x), x)]), rtol=5e-6)
        self.assertLess(abs(r.charges[1]), abs(r.charges[3]))

    def test_conservation_and_gauge(self):
        m = PBChannel(theta=.7048746518, clm=4.214e-8)
        for v in [(-1., .02, 0., 0.), (.65, .025, 0., 0.), (1.3, 0., -.1, .05)]:
            orig = m.evaluate(*v)
            swapped = m.evaluate(v[0], v[3], v[2], v[1])
            shifted = m.evaluate(*(np.array(v)+.4))
            self.assertGreaterEqual(orig.shortening, 0.)
            for name, tol in [('charges', 1e-26), ('currents', 1e-17)]:
                a = np.asarray(getattr(orig, name))
                self.assertAlmostEqual(sum(a), 0., delta=tol)
                np.testing.assert_allclose(a, getattr(shifted, name), rtol=2e-12, atol=tol)
                np.testing.assert_allclose(a[[0, 3, 2, 1]], getattr(swapped, name),
                                           rtol=2e-12, atol=tol)

    def test_implicit_voltage_derivatives(self):
        m = PBChannel(theta=.7048746518, clm=4.214e-8)
        def values(v):
            r = m.evaluate(*v)
            return np.array(r.currents+r.charges)
        for g, d in [(-1., .01), (m.flat_band, 0.), (.55, .0), (.65, .025), (1.3, -.05)]:
            v = np.array([g, d, 0., 0.])
            ctx = ADContext('dense', 4)
            a = values([ctx.Var(x, i) for i, x in enumerate(v)])
            jac = np.array([x.getDeriv() for x in a])
            h = 1e-6
            fd = np.array([(values(v+e)-values(v-e))/(2*h) for e in h*np.eye(4)]).T
            for sl, tol in ((slice(4), 3e-13), (slice(4, 8), 4e-22)):
                np.testing.assert_allclose(jac[sl], fd[sl], rtol=1e-6, atol=tol)
                for axis in (0, 1):
                    np.testing.assert_allclose(jac[sl].sum(axis=axis), 0., atol=tol*1e-3)

    def test_circuit_load_and_mobility_control(self):
        m = PBChannel()
        ad = ADContext('dense', 1)
        def evaluate(d):
            i = m.evaluate(.65, ad.Var(d, 0), 0., 0.).currents[1]
            return float(i), i.getDeriv(0)
        root = solve_load(evaluate, 5e5)[-1].drain
        ref = load_line(lambda d: m.evaluate(.65, d, 0., 0.).currents[1], 5e5)
        self.assertAlmostEqual(root, ref, delta=1e-10)
        i = m.evaluate(.65, .025, 0., 0.).currents[1]
        self.assertAlmostEqual(i*1e9, 44.0, delta=.002)
        self.assertLess(replace(m, theta=.7048746518).evaluate(.65, .025, 0., 0.).currents[1], i)


class Regression(unittest.TestCase):
    def test_sweep_keeps_mesh_and_bias_separate(self):
        from examples import pb_channel
        q = list(pb_channel.equilibrium())
        self.assertEqual(len(q), 112)
        for key in ('native', 'aligned'):
            a = [r for r in q if r['card'] == key and r['mesh'] == 4]
            self.assertEqual(len(a), 42)
            self.assertTrue(any(r['Qsi_C_m2'] > 0 for r in a))
            self.assertTrue(any(r['Qsi_C_m2'] < 0 for r in a))
            self.assertLess(max(abs(r['Qsi_C_m2']/r['tcad_Qsi_C_m2']-1) for r in a), .001)
        dc = list(pb_channel.dc())
        self.assertEqual(len(dc), 54)
        v = next(r for r in dc if (r['mesh'], r['VGS_V'], r['VDS_V']) == (4, .65, .025))
        self.assertAlmostEqual(v['old_matched_A']*1e9, 36.427, delta=.001)
        self.assertAlmostEqual(v['tcad_A']*1e9, 47.093, delta=.001)
        self.assertAlmostEqual(v['pb_matched_A']*1e9, 44., delta=.001)
        self.assertAlmostEqual(v['pb_theta_A']*1e9, 31.721, delta=.001)
        self.assertGreater(v['pb_theta_clm_A'], v['pb_theta_A'])


if __name__ == '__main__':
    unittest.main()
