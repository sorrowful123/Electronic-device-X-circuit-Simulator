"""DC transport extensions of the independent BSIM3 comparison."""
from ctypes.util import find_library
from itertools import combinations, product
import unittest

import numpy as np

from examples.bsim3_compare import model, reference, study


BOOK = dict(vr=.5, n=1.1116607063416881, mu=.045, ut=.0259,
            cox=.0086, width=1e-6, length=10e-6)
BIAS = dict(vg=.8, vd=.4, vs=0., vb=0.)
EFFECTS = ("dibl", "clm", "mobility", "velocity")


class TransportTests(unittest.TestCase):
    def test_book_and_all_off(self):
        p = model.dc(**BIAS, **BOOK)
        self.assertAlmostEqual(p["id"] * 1e6, 1.597252, places=6)
        self.assertEqual(set(p), {"id", "gm", "gds", "gs", "gmb"})
        off = model.Corrections().without(*EFFECTS)
        base = model.evaluate(**BIAS, **BOOK)
        for name in ("id", "gm", "gds"):
            self.assertAlmostEqual(model.dc(**BIAS, **BOOK, corrections=off)[name],
                                   base[name], delta=1e-19)

    def test_each_effect_and_smooth_length(self):
        base = model.evaluate(**BIAS, **BOOK)
        for effect in EFFECTS:
            only = model.Corrections().without(*(e for e in EFFECTS if e != effect))
            result = model.dc(**BIAS, **BOOK, corrections=only)
            if effect in ("dibl", "clm"):
                self.assertGreater(result["id"], base["id"])
            else:
                self.assertLess(result["id"], base["id"])
            if effect == "clm":
                w = np.hypot(.4, .025) - .025
                k = w**2/(w+.2)
                dk = w*(w+.4)/(w+.2)**2 * .4/(w+.025)
                self.assertAlmostEqual(result["id"], base["id"]*(1+.06*k), delta=1e-19)
                self.assertAlmostEqual(result["gds"], base["gds"]*(1+.06*k)
                                       + base["id"]*.06*dk, delta=1e-19)

    def test_four_terminal_slopes_and_reciprocity(self):
        # Volume 2 p.19, 40 biases, including zero and reversed VDS.
        pts = [(g, d, s, b) for g, b, (d, s) in product(
            (.3, .5, .8, 1.1), (0., -.1), ((0, 0), (.01, 0), (.4, 0), (0, .01), (0, .4)))]
        bias = dict(zip(("vg", "vd", "vs", "vb"), np.array(pts).T))
        for count in range(5):
            for disabled in combinations(EFFECTS, count):
                def evaluate(**changes):
                    return model.dc(**{**bias, **changes}, **BOOK,
                                    corrections=model.Corrections().without(*disabled))
                y = evaluate()
                self.assertTrue(np.all(y["id"][bias["vd"] == bias["vs"]] == 0))
                shifted = evaluate(**{k: v + .37 for k, v in bias.items()})
                reverse = evaluate(vs=bias["vd"], vd=bias["vs"])
                np.testing.assert_allclose(y["id"], -reverse["id"], atol=1e-20)
                for terminal, g, gr in zip(bias, ("gm", "gds", "gs", "gmb"),
                                           ("gm", "gs", "gds", "gmb")):
                    h = 1.e-6
                    plus = evaluate(**{terminal: bias[terminal]+h})["id"]
                    minus = evaluate(**{terminal: bias[terminal]-h})["id"]
                    np.testing.assert_allclose(y[g], (plus-minus)/(2*h), rtol=1e-7, atol=1e-14)
                    np.testing.assert_allclose(y[g], -reverse[gr], atol=1e-19)
                for key in y:
                    np.testing.assert_allclose(y[key], shifted[key], atol=1e-19)
                np.testing.assert_allclose(y["gm"]+y["gds"]+y["gs"]+y["gmb"], 0, atol=1e-19)

    def test_invalid_coefficients(self):
        for args in (dict(delta=0), dict(vk=-1), dict(vsat=0), dict(lam=-1),
                     dict(theta=-.1), dict(eta=np.nan)):
            with self.assertRaises(ValueError):
                model.Corrections(**args)
        with self.assertRaises(ValueError):
            model.Corrections().without("unknown")

    def test_deep_off_state(self):
        y = model.dc([-50., .8], [1., 0.], 0., **BOOK)
        self.assertTrue(all(np.isfinite(v).all() for v in y.values()))
        np.testing.assert_array_equal(y["id"], [0, 0])


@unittest.skipUnless(find_library("ngspice"), "requires libngspice")
class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.version, cls.data = reference.simulate(include_dc=True)
        cls.fits = study.calibrate(cls.data)

    def test_fair_calibration_and_unseen_length(self):
        train, validation = set(), set()
        reduced = {}
        for s in study.SWEEPS:
            self.assertFalse(s.control)
            p = self.data[s.name]
            used = study.training_mask(s, p)
            def keys(mask):
                return {(s.length, vg, vd, vb) for vg, vd, vb in zip(
                    p["vg"][mask], p["vd"][mask], p["vb"][mask])}
            if s.name in study.TRAIN:
                self.assertNotEqual(s.length, 1e-6)
                train.update(keys(used))
                reduced[s.name] = {k: np.where(used, p[k], np.nan) if k == "id" else p[k]
                                   for k in ("vg", "vd", "vb", "id")}
                reduced[s.name]["gds"] = np.where(
                    used & (p["vd"] > 1.8), p["gds"], np.nan)
            else:
                self.assertFalse(used.any())
                validation.update(keys(~used))
        self.assertTrue(train.isdisjoint(validation))
        self.assertTrue(any(length == 1e-6 for length, *_ in validation))
        self.assertEqual(len(study.TRAIN), 6)
        self.assertEqual(len(study.SWEEPS), 22)
        self.assertEqual(self.fits, study.calibrate(reduced))
        self.assertEqual(set(self.fits["a"]["params"]), {"vr", "n", "mu"})
        self.assertEqual(set(self.fits["b"]["params"]),
                         {"vr", "n", "mu", "eta", "lam_1um", "theta", "vsat"})
        self.assertEqual(self.fits["b"]["slope_count"], 298)
        self.assertEqual(self.fits["current_only"]["slope_count"], 0)
        self.assertIn("lam", self.fits["shared"]["params"])
        self.assertGreater(self.fits["b"]["params"]["lam_1um"], 0.)
        self.assertEqual(self.fits["b"]["count"], len(train))
        self.assertEqual(self.fits["a"]["count"], len(train))
        self.assertEqual(len(reference.SWEEPS), 18)

    def test_length_scaling_and_switches(self):
        params = dict(self.fits["b"]["params"])
        for s in study.SWEEPS:
            p = self.data[s.name]
            scaled = study.predict(s, p, params)
            local = dict(params)
            local["lam"] = local.pop("lam_1um") * 1e-6/s.length
            direct = study.predict(s, p, local)
            np.testing.assert_allclose(scaled["id"], direct["id"], rtol=1e-13)
            bare = study.predict(s, p, params, EFFECTS)
            base = study.predict(s, p, {k: params[k] for k in ("vr", "n", "mu")})
            np.testing.assert_array_equal(bare["id"], base["id"])
            if s.name == "long_out12":
                no_clm = study.predict(s, p, params, ("clm",))
                self.assertGreater(scaled["gds"][-1], no_clm["gds"][-1])

    def test_sweep_derivatives(self):
        for s in study.SWEEPS:
            p = self.data[s.name]
            y = study.predict(s, p, self.fits["b"]["params"])
            for key, derivative in (("vg", "gm"), ("vd", "gds")):
                def current(step):
                    return study.predict(s, {**p, key: p[key]+step}, self.fits["b"]["params"])["id"]
                h = 1e-6
                np.testing.assert_allclose(y[derivative], (current(h)-current(-h))/(2*h),
                                           rtol=1e-6, atol=2e-11)
            self.assertTrue(np.isfinite(y["id"]).all())
            self.assertTrue((y["id"][p["vd"] == 0] == 0).all())
            np.testing.assert_allclose(y["gm"]+y["gds"]+y["gs"]+y["gmb"], 0, atol=1e-16)

    def test_dc_export_and_selected_switches(self):
        import csv
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            out = Path(folder)
            disabled = ("clm", "velocity")
            models = study.export(out, self.version, self.data, self.fits, disabled)
            info = json.loads((out/"metrics.json").read_text())
            with (out/"curves.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(info["disabled"], list(disabled))
            self.assertEqual(info["engine"], self.version)
            self.assertEqual(len(info["curves"]), 22)
            self.assertEqual(len(rows), 22*331)
            self.assertEqual(sum(r["role"] == "fit" for r in rows), self.fits["b"]["count"])
            self.assertEqual(sum(int(r["fit_gds"]) for r in rows), 298)
            self.assertEqual(len({r["curve"] for r in rows if r["role"] == "validation"}), 16)
            for metric, size in (("id_nrmse", 16), ("gm_nrmse", 16), ("gds_nrmse", 16),
                                 ("tail_gds_rmse_S", 8)):
                summary = info["validation"][metric]
                valid = [v for v in info["curves"].values()
                         if v["role"] == "validation" and metric in v["a"]]
                self.assertEqual(summary["count"], size)
                self.assertEqual(summary["b_lower_than_a"],
                                 sum(v["b"][metric] < v["a"][metric] for v in valid))
                for name in ("a", "b", "shared", "current_only"):
                    self.assertEqual(summary["median"][name], np.median([v[name][metric] for v in valid]))
            self.assertNotIn("b_cgg_F", rows[0])
            for s in study.SWEEPS:
                p = self.data[s.name]
                cases = models[s.name]
                expected = study.predict(s, p, self.fits["b"]["params"], disabled)
                sample = [r for r in rows if r["curve"] == s.name]
                for name, key in (("id", "A"), ("gm", "S"), ("gds", "S")):
                    np.testing.assert_allclose([float(r[f"selected_{name}_{key}"]) for r in sample],
                                               expected[name], rtol=1e-12)
                for effect in EFFECTS:
                    self.assertIn(f"no_{effect}_id_A", sample[-1])
                for key in ("a", "b"):
                    ref = p["id"]
                    nrms = np.linalg.norm(cases[key]["id"]-ref)/np.linalg.norm(ref)
                    self.assertAlmostEqual(nrms, info["curves"][s.name][key]["id_nrmse"])

    def test_dc_figures(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import matplotlib.image as mpimg
        from examples.bsim3_compare import figures
        with TemporaryDirectory() as folder:
            out = Path(folder)
            models = study.export(out, self.version, self.data, self.fits)
            self.assertNotIn("selected", models["long_low"])
            figures.draw_dc(out, self.data, models)
            for name in ("dc_output", "dc_effects"):
                image = mpimg.imread(out / (name + ".png"))
                self.assertGreater(image.shape[1], 1200)
                self.assertGreater(np.std(image[:, :, :3]), .05)
