"""End-to-end compact-model stamps using driven and free nodes."""
from dataclasses import replace
import unittest

import numpy as np

from examples.bsim3_compare.bench import Bench, inverter
from examples.bsim3_compare.compact import MOS, Extrinsic


class BenchTests(unittest.TestCase):
    def test_linear_rc(self):
        b = Bench(("in", "0"), (), resistors=(("in", "out", 1e3),),
                  capacitors=(("out", "0", 1e-12),))
        x = b.dc({"in": 0., "0": 0.})
        self.assertAlmostEqual(b.ac(x, {"in": 1}, 1e9/(2*np.pi))["out"], .5-.5j)
        one = {"in": 1., "0": 0.}
        for k in range(1, 5):
            x = b.step(one, 1e-9, x)
            self.assertAlmostEqual(x.voltage["out"], 1-2.**-k)

    def test_series_resistance_and_charge_stamp(self):
        m = MOS(extrinsic=Extrinsic())
        pins = ("g", "d", "0", "0")
        fixed = {"g": 3., "d": 1., "0": 0.}
        b = Bench(tuple(fixed), ((m, *pins),))
        x = b.dc(fixed)
        ref = m.evaluate(3., 1., 0., 0.).currents[1]
        self.assertGreater(x.i[1], 0.)
        self.assertLess(x.i[1], ref)
        self.assertLess(np.max(abs(x.i[3:])), 2e-12)
        self.assertAlmostEqual(x.q.sum(), 0., delta=1e-26)
        np.testing.assert_allclose(x.c.sum(axis=0), 0., atol=1e-25)
        no_r = replace(m, extrinsic=replace(m.extrinsic, resistance=0.))
        x0 = Bench(tuple(fixed), ((no_r, *pins),)).dc(fixed)
        self.assertEqual(len(x0.i), 3)
        self.assertAlmostEqual(x0.i[1], ref, delta=1e-16)

    def test_cmos_dc_and_ac(self):
        b = inverter()
        def bias(g, old=None):
            return b.dc({"in": g, "0": 0., "vdd": 3.3}, old)
        x = bias(0.)
        self.assertGreater(x.voltage["out"], 3.29)
        for g in np.linspace(0., 3.3, 23)[1:]:
            old = x
            x = bias(g, old)
            self.assertLessEqual(x.voltage["out"], old.voltage["out"]+1e-5)
        self.assertLess(x.voltage["out"], .01)
        x = bias(1.65)
        gain = b.ac(x, {"in": 1.}, 0.)["out"]
        self.assertLess(gain.real, -1.)
        d = 1e-5
        def out(k):
            return bias(1.65+k*d, x).voltage["out"]
        fd = (out(-2)-8*out(-1)+8*out(1)-out(2))/(12*d)
        self.assertAlmostEqual(fd/gain.real, 1., delta=1e-5)
        self.assertLess(abs(b.ac(x, {"in": 1.}, 1e10)["out"]), abs(gain))

    def test_cmos_backward_euler_uses_charge_history(self):
        b = inverter()
        fixed = {"in": 0., "0": 0., "vdd": 3.3}
        x = b.dc(fixed)
        # Include 1 ns at high input for the 0.5 pF load to discharge.
        for g in np.r_[np.linspace(0., 3.3, 15)[1:], np.full(10, 3.3)]:
            old = x
            x = b.step({**fixed, "in": g}, 1e-10, old)
            kcl = x.i+(x.q-old.q)/1e-10
            np.testing.assert_allclose(kcl[3:], 0., atol=2e-12)
        self.assertLess(x.voltage["out"], .1)
        with self.assertRaises(ValueError):
            b.step(fixed, 0., x)
        with self.assertRaises(ValueError):
            inverter().step(fixed, 1e-10, x)

    def test_transient_refinement(self):
        from examples.bsim3_compare.compact_report import pulse
        results = []
        for dt in (200., 100., 50.):
            wave = np.array(list(pulse(dt)))
            self.assertGreater(wave[-1, 2], 3.25)
            self.assertLess(wave[:, 2].min(), .05)
            results.append(wave[::int(200/dt), 2])
        errors = [np.max(abs(a-b)) for a,b in zip(results, results[1:])]
        self.assertLess(errors[1], .8*errors[0])

    def test_undetermined_dc_node_is_not_a_solution(self):
        b = Bench(("in",), (), capacitors=(("in", "floating", 1e-12),))
        with self.assertRaises(ArithmeticError):
            b.dc({"in": 1.})

    def test_temperature_sweep_and_small_signal_stability(self):
        for temp in (260., 300.15, 380.):
            b = inverter(temperature=temp)
            x = b.dc({"0": 0., "in": 1.65, "vdd": 3.3})
            poles = np.linalg.eigvals(np.linalg.solve(x.c[3:, 3:], -x.g[3:, 3:]))
            self.assertTrue(np.all(poles.real < 0.))
