"""Single-device BSIM3v3.3 comparison. No dependency on the project solver."""
import unittest
from ctypes.util import find_library

import numpy as np

from examples.bsim3_compare import model, reference


class CandidateTests(unittest.TestCase):
    def test_book_bias_and_source_drain_symmetry(self):
        kw = dict(vr=.5, n=1.1116607063416881, mu=.045, ut=.0259,
                  cox=.0086, width=1e-6, length=10e-6)
        p = model.evaluate(.8, .4, 0, **kw)
        self.assertAlmostEqual(p["id"] * 1e6, 1.486403, places=6)
        self.assertAlmostEqual(p["gm"] * 1e6, 9.20415, places=5)
        self.assertAlmostEqual(p["cgg"] * 1e15, 54.92799, places=5)
        self.assertAlmostEqual(p["qd"] * 1e15, -5.61631, places=5)
        rev = model.evaluate(.8, 0, 0, vs=.4, **kw)
        self.assertEqual(rev["id"], -p["id"])
        self.assertAlmostEqual(rev["qd"] * 1e15, -8.89804, places=5)
        for k in ("id", "gm", "gds", "cgg", "qch", "qd"):
            shifted = model.evaluate(.9, .5, .1, vs=.1, **kw)
            np.testing.assert_allclose(p[k], shifted[k], rtol=1e-12)
        eq = model.evaluate(.8, 0, 0, **kw)
        self.assertEqual(eq["id"], 0)
        self.assertEqual(eq["qd"] / eq["qch"], .5)

    def test_reject_incomplete_or_invalid_data(self):
        for rows in (np.zeros((2, 4)), np.full((3301, 13), np.nan)):
            with self.assertRaises(ValueError):
                reference.validate(reference.SWEEPS[0], rows)

    def test_slope_checks_detect_missing_charge_and_bad_derivative(self):
        x = np.linspace(0, 3.3, 3301)
        for f, g in [(np.zeros_like(x), x), (x*x, x), (x, np.zeros_like(x))]:
            with self.assertRaises(ValueError):
                reference.check_slope(f, g, "test")
        self.assertLess(reference.check_slope(x*x, 2*x, "test"), 1e-10)

    def test_model_identification(self):
        reference.verify_model("stdout BSIM3 models\nstdout version 3.3.0\n")
        for response in ("", "stdout BSIM3 models\nstdout version 3.2.4\n"):
            with self.assertRaises(RuntimeError):
                reference.verify_model(response)


@unittest.skipUnless(find_library("ngspice"), "requires libngspice")
class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.version, cls.data = reference.simulate()

    def test_spice_channels_and_zero(self):
        self.assertRegex(self.version, r"ngspice-\d+")
        self.assertEqual(len(self.data), 17)
        for sweep in reference.SWEEPS:
            p = self.data[sweep.name]
            self.assertEqual(len(p["id"]), 331)
            self.assertTrue(np.all(p["cgg"] > 0))
            if sweep.axis == "vd":
                self.assertLess(abs(p["id"][0]), 1e-18)
            else:
                self.assertTrue(np.all(p["id"] > 0))
        low = self.data["long_low"]
        self.assertLess(low["id"][0], 1e-14)  # Supply current includes gmin.
        self.assertAlmostEqual(low["id"][120] * 1e6, 13.70811, places=4)
        self.assertAlmostEqual(low["cgg"][120] * 1e12, .355736, places=5)
        np.testing.assert_allclose(low["id"], self.data["long_cap2"]["id"], rtol=1e-10)
        self.assertGreater(abs(low["cgg"][120]-self.data["long_cap2"]["cgg"][120]), 1e-15)
