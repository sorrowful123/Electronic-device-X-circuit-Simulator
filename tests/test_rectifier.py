import math
import unittest

from scipy.optimize import brentq

from examples.rectifier import simulate, metrics


class RectifierTests(unittest.TestCase):
    def test_matches_independent_scalar_diode_equation_and_charge(self):
        points = simulate(100, cycles=2)
        self.assertEqual(len(points), 401)
        old = 0.
        for p in points[1:]:
            # Replace the parallel load and BE capacitor with their Thevenin equivalent.
            g = 1/1000 + 47e-6 / 100e-6
            open_voltage = old * (47e-6 / 100e-6) / g
            drive = 5 * math.sin(100 * math.pi * p.time) - open_voltage
            def balance(vd):
                return vd + (100 + 1/g) * 1e-12 * math.expm1(vd / .025851999786435535) - drive
            vd = brentq(balance, -11, 1, xtol=1e-14)
            i = (drive - vd) / (100 + 1/g)
            out = open_voltage + i/g
            self.assertAlmostEqual(p.voltage["out"], out, delta=3e-9)
            self.assertAlmostEqual(p.current["D1"], i, delta=2e-11)
            self.assertAlmostEqual(p.current["D1"] - p.current["R2"],
                                   47e-6 * (p.voltage["out"]-old) / 100e-6, delta=3e-11)
            old = p.voltage["out"]
        self.assertLess(points[150].current["D1"], 0)
        self.assertGreater(points[150].voltage["out"], 1.)
        self.assertLess(points[150].current["C1"], 0.)

    def test_filter_reduces_ripple_and_refinement_reduces_change(self):
        bare = metrics(simulate(100, filtered=False))
        samples = [metrics(simulate(step)) for step in (200, 100, 50)]
        self.assertGreater(bare["ripple"], 3.8)
        self.assertLess(samples[-1]["ripple"], bare["ripple"] / 2)
        self.assertGreater(samples[-1]["peak"], bare["peak"])
        for key in ("ripple", "peak"):
            a, b, c = (s[key] for s in samples)
            self.assertLess(abs(c-b), .8 * abs(b-a))
        self.assertLess(samples[-1]["period_error"], 1e-4)
        self.assertLess(samples[-1]["charge_error"], 1e-12)
        self.assertLess(samples[-1]["kcl"], 1e-10)
