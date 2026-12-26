"""Single-device BSIM3v3.3 comparison. No dependency on the project solver."""
import unittest
from ctypes.util import find_library
from pathlib import Path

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

    def test_partition_filter_detects_cancellation_and_inconsistent_signs(self):
        from examples.bsim3_compare import compare
        gate = np.full(4, 1.e-13)
        body = np.array([-1.e-13, -1.e-13 + 1.e-28, 0., 0.])
        p = dict(qg=gate, qb=body, qch=-(gate+body), qd=np.array([1.e-30, -4.e-29, 1.e-28, -4.e-14]))
        np.testing.assert_array_equal(compare.partition_resolved(p), [False, False, False, True])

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
        self.assertEqual(len(self.data), 18)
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

    def test_controls_and_floor(self):
        from examples.bsim3_compare import compare
        nominal = self.data["long_low"]
        self.assertGreater(self.data["long_flat_mu"]["id"][-1], nominal["id"][-1])
        self.assertTrue(reference.SWEEPS[-1].control)
        sample = dict(nominal, id=np.full_like(nominal["id"], 1e-20))
        self.assertIsNone(compare.metrics(reference.SWEEPS[0], sample, sample)["low_log_rmse_dec"])

    def test_calibration_does_not_read_validation_points(self):
        from examples.bsim3_compare import compare
        params = compare.fit(self.data["long_low"])
        self.assertTrue(1 < params["n"] < 3)
        p = self.data["long_low"]
        usable = compare.training_mask(p["vg"])
        self.assertEqual(usable.sum(), 109)
        self.assertFalse(usable[60] or usable[120])
        altered = np.where(usable, p["id"], np.nan)
        self.assertEqual(params, compare.fit(dict(p, id=altered)))
        with self.assertRaises(ValueError):
            compare.fit(dict(p, id=0*p["id"]))

    def test_candidate_derivatives(self):
        from examples.bsim3_compare import compare
        params = compare.fit(self.data["long_low"])
        for s in reference.SWEEPS:
            p = self.data[s.name]
            m = compare.predict(p, s.length, params)
            for axis, qty, slope in [("vg","id","gm"), ("vd","id","gds"),
                                     ("vg","qd","cdg"), ("vd","qg","cgd"), ("vg","qg","cgg")]:
                h = 1.e-6
                def at(delta):
                    point = {**p, axis: p[axis]+delta}
                    result = compare.predict(point, s.length, params)
                    if qty == "qg":
                        # The constant gate charge offset drops out.
                        area = compare.COX * reference.WIDTH * s.length
                        return (area*(params["n"]-1)*(point["vg"]-point["vb"])
                                - result["qch"])/params["n"]
                    return result[qty]
                plus, minus = at(h), at(-h)
                actual = (plus-minus)/(2*h)
                # In saturation the two DC values can round to the same float.
                roundoff = 20*np.finfo(float).eps * np.max(abs(plus)+abs(minus)) / h
                np.testing.assert_allclose(m[slope], actual, atol=roundoff, rtol=1e-7)

    def test_outputs(self):
        import csv
        import json
        from tempfile import TemporaryDirectory
        from examples.bsim3_compare import compare
        with TemporaryDirectory() as folder:
            out = Path(folder)
            compare.write_results(out, self.version, self.data)
            meta = json.loads((out / "metrics.json").read_text())
            self.assertEqual(meta["engine"], self.version)
            self.assertEqual(len(meta["curves"]), len(reference.SWEEPS))
            with (out / "curves.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 18*331)
            fit = {(r["L_m"], r["VG_V"], r["VD_V"], r["VB_V"])
                   for r in rows if r["role"] == "fit"}
            self.assertEqual(len(fit), 109)
            for row in rows:
                for col in ("VG_V", "VD_V", "VB_V"):
                    self.assertEqual(float(row[col]), round(float(row[col]), 3))
                if row["role"] == "validation":
                    self.assertNotIn(tuple(row[k] for k in ("L_m","VG_V","VD_V","VB_V")), fit)
                if float(row["VD_V"]) == 0:
                    self.assertEqual(row["bsim_gm_id_per_V"], "")
                    self.assertEqual(row["candidate_gm_id_per_V"], "")
            zero = [r for r in rows if float(r["bsim_qch_C"]) == 0]
            self.assertTrue(all(r["bsim_partition_resolved"] == "0" for r in zero))
            for key, stats in meta["curves"].items():
                flagged = sum(r["bsim_partition_resolved"] == "0" for r in rows if r["curve"] == key)
                self.assertEqual(stats["partition_excluded"], flagged)
            self.assertEqual(meta["curves"]["long_out12"]["partition_excluded"], 0)
            self.assertLess(meta["curves"]["long_out12"]["at_zero_abs_A"], 1e-17)
            self.assertGreater(meta["curves"]["short_high"]["high_id_nrmse"], 0)

    def test_report_artifacts(self):
        from tempfile import TemporaryDirectory
        from examples.bsim3_compare import compare, figures
        import matplotlib.image as mpimg
        with TemporaryDirectory() as folder:
            out = Path(folder)
            _, models = compare.write_results(out, self.version, self.data)
            figures.draw(out, self.data, models)
            for name in ("transfer", "output", "controls"):
                image = mpimg.imread(out / (name + ".png"))
                self.assertGreater(image.shape[1], 1200)
                self.assertGreater(np.std(image[:, :, :3]), .05)
