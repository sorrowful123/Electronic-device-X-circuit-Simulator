import math
import unittest

from examples import circuit_demo


class DemoTests(unittest.TestCase):
    def test_report_contains_real_dc_and_transient_samples(self):
        data = circuit_demo.experiments()
        dc = next(p for p in data["dc"] if p["vin"] == 1.)
        self.assertAlmostEqual(dc["out"], .51692820758, delta=1e-9)
        self.assertAlmostEqual(dc["id"], dc["ir"], delta=2e-12)
        for dt in ("200", "50", "10"):
            rc = data["rc"][dt]
            clamp = data["clamp"][dt]
            k = 4000 // int(dt)
            self.assertEqual(len(rc), 2*k + 1)
            self.assertEqual(len(rc), len(clamp))
            self.assertEqual(rc[k]["vin"], 1.)
            self.assertEqual(rc[k+1]["vin"], 0.)
            self.assertAlmostEqual(rc[k]["exact"], 1. - math.exp(-4))
            self.assertAlmostEqual(rc[-1]["exact"], math.exp(-4) - math.exp(-8))
            self.assertLess(abs(rc[-1]["out"] - rc[-1]["exact"]), .01)
            self.assertAlmostEqual(clamp[k]["out"], dc["out"], delta=1e-7)
            for p in clamp:
                self.assertAlmostEqual(p["ir"], p["ic"] + p["id"], delta=2e-12)
