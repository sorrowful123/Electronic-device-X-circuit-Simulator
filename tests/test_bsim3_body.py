"""Independent checks on the nonlinear depletion option (volume 5)."""
from ctypes.util import find_library
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from examples.bsim3_compare import model, reference, study


BOOK = dict(vr=.5, n=1.1116607063416881, mu=.045, ut=.0259,
            cox=.0086, width=1e-6, length=10e-6)
OFF = model.Corrections().without(*model.EFFECTS)


def curve(vg=.8, vd=.4, vb=0., vs=0., corrections=OFF, **kwargs):
    return model.dc(vg, vd, vb, vs=vs, psi_ref=.9, corrections=corrections, **(BOOK | kwargs))


class BodyTests(unittest.TestCase):
    def test_volume_2_page_13_and_zero_depletion(self):
        self.assertAlmostEqual(curve()["id"]*1e6, 1.495635, places=6)
        v = np.array([0., .001, .4, 1.8])
        for c in (OFF, model.Corrections()):
            flat = model.dc(.8, v, -.1, **(BOOK | dict(n=1.)), corrections=c)
            exact = curve(vd=v, vb=-.1, n=1., corrections=c)
            for k in flat:
                np.testing.assert_allclose(exact[k], flat[k], rtol=2e-12, atol=2e-19)

    def test_independent_channel_integrals(self):
        # Integrate h and h² directly over the local quasi-Fermi voltage.
        # Solve the gate equation for log(q) with a bracket independent of Newton.
        ut, n = BOOK["ut"], BOOK["n"]
        gamma = 2*(n-1)*np.sqrt(.9)
        scale = BOOK["mu"]*BOOK["cox"]*BOOK["width"]/BOOK["length"]
        for gate, drain, bulk in ((.8, .4, 0.), (.1, .05, -1.), (3.3, 2., -1.),
                                  (1.2, 3.3, -3.3), (.85, .001, 0.)):
            k = gate-bulk-.5+.9+gamma*np.sqrt(.9)+n*ut

            def h(v):
                def residual(z):
                    psi = max(0., .9 + v-bulk + ut*z)
                    return psi + gamma*np.sqrt(psi) + n*ut*np.exp(z) - k
                return n*ut*np.exp(brentq(residual, -(.9+v-bulk)/ut, np.log(k/(n*ut)),
                                          xtol=1e-13))

            a, b = (quad(lambda v: h(v)**p, 0., drain, epsabs=1e-100,
                         epsrel=2e-11)[0] for p in (1, 2))
            mobility = model.Corrections(theta=1.5).without("dibl", "clm", "velocity")
            current = curve(gate, drain, bulk)
            np.testing.assert_allclose(current["id"], scale*a, rtol=2e-10)
            # Equation (157) with all corrections disabled.
            ys, yd = (np.sqrt(.9+v-bulk+ut*np.log(h(v)/(n*ut))) for v in (0., drain))
            np.testing.assert_allclose(current["gmb"]/current["gm"], gamma/(ys+yd),
                                       rtol=2e-10)
            np.testing.assert_allclose(curve(gate, drain, bulk, corrections=mobility)["id"],
                                       scale*a/(1+1.5*b/a), rtol=2e-10)

    def test_zero_and_tiny_signed_vds(self):
        for gate in (.05, .5, 2.8):
            for c in (OFF, model.Corrections()):
                zero = curve(vg=gate, vd=0., corrections=c)
                self.assertEqual(zero["id"], 0.)
                self.assertGreater(zero["gds"], 0.)
                for v in (-1e-15, 1e-15, -1e-10, 1e-10):
                    slope = curve(vg=gate, vd=v, corrections=c)["id"]/v
                    np.testing.assert_allclose(slope, zero["gds"], rtol=5e-9)

    def test_four_partials_and_symmetry(self):
        g, d, b, s = np.meshgrid([0., .35, .9, 2.4, 3.3], [0., .05, .4, 3.3],
                                 [0., -.1, -1., -3.3], [0., .05], indexing="ij")
        for c in (OFF, model.Corrections()):
            def run(a):
                return curve(*a, corrections=c)

            bias = np.array([g, d, b, s])
            y, rev, shift = run(bias), run([g, s, b, d]), run(bias+.3)
            np.testing.assert_allclose(y["id"], -rev["id"], rtol=2e-12)
            for k in y:
                np.testing.assert_allclose(y[k], shift[k], rtol=5e-11, atol=1e-18)
            for i, key in enumerate(("gm", "gds", "gmb", "gs")):
                step = np.zeros_like(bias)
                step[i] = 1e-6
                diff = (run(bias+step)["id"] - run(bias-step)["id"])/2e-6
                np.testing.assert_allclose(y[key], diff, rtol=1e-6, atol=1e-13)
                other = ("gm", "gs", "gmb", "gds")[i]
                np.testing.assert_allclose(y[key], -rev[other], rtol=2e-12, atol=1e-18)
            np.testing.assert_allclose(y["gm"]+y["gds"]+y["gs"]+y["gmb"], 0., atol=1e-18)

    def test_domain(self):
        for changes in (dict(n=.95), dict(vg=-2.), dict(vb=1.5), dict(vg=np.nan)):
            with self.assertRaises(ValueError):
                curve(**changes)


@unittest.skipUnless(find_library("ngspice"), "requires libngspice")
class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.version, cls.data = reference.simulate(include_body=True)
        # Leave out even the keys of every validation curve.
        train = {name: cls.data[name] for name in study.TRAIN}
        cls.fits = study.calibrate(train, psi_ref=.9)

    def test_reference_and_fit(self):
        self.assertEqual(len(reference.BODY_EXTRA), 8)
        self.assertTrue(all(np.all(self.data[name]["vb"] == 0.) for name in study.TRAIN))
        for s in reference.BODY_EXTRA:
            self.assertNotIn(s.name, study.TRAIN)
            p = self.data[s.name]
            self.assertEqual(len(p["gmb"]), 331)
            self.assertGreater(p["gmb"][-1], 0.)
        b, c = (self.fits[key] for key in ("b", "c"))
        self.assertEqual(set(b["params"]), set(c["params"]))
        self.assertEqual(c["count"], 1926)
        self.assertEqual(c["slope_count"], 298)
        self.assertEqual(c["psi_ref_V"], .9)


    def test_held_out_metrics_and_curves(self):
        import csv
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from examples.bsim3_compare import body_study

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            body_study.export(root, self.version, self.data, self.fits)
            info = json.loads((root/"metrics.json").read_text())
            with (root/"curves.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 30*331)
            self.assertEqual(info["groups"]["reverse"]["count"], 12)
            self.assertEqual(info["groups"]["grounded"]["count"], 12)
            self.assertEqual(info["groups"]["new_reverse"]["count"], 8)
            self.assertEqual(sum(r["role"] == "fit" for r in rows), 1926)
            self.assertGreater((root/"body.png").stat().st_size, 10000)
            for s in reference.BODY_EXTRA:
                sample = [r for r in rows if r["curve"] == s.name]
                self.assertTrue(all(r["role"] == "validation" for r in sample))
                p = self.data[s.name]
                q = p["id"]*s.length/reference.WIDTH
                mask = (q >= 1e-12) & (q <= 1e-9)
                np.testing.assert_array_equal(mask, [int(r["weak"]) for r in sample])
                for name in ("b", "frozen", "c"):
                    current = np.array([float(r[name+"_id_A"]) for r in sample])
                    err = np.log10(current[mask]/p["id"][mask])
                    self.assertAlmostEqual(np.sqrt(np.mean(err**2)),
                                           info["curves"][s.name][name]["weak_rmse_dec"])
                frozen = study.predict(s, p, self.fits["b"]["params"], psi_ref=.9)
                np.testing.assert_allclose(frozen["gmb"], [float(r["frozen_gmb_S"]) for r in sample])

    def test_fitted_four_partials(self):
        from examples.bsim3_compare import compare

        params = self.fits["c"]["params"]
        for s in study.SWEEPS + reference.BODY_EXTRA:
            p = self.data[s.name]
            bias = np.array([p["vg"], p["vd"], p["vb"], np.zeros_like(p["vg"])])
            coeff = model.Corrections(eta=params["eta"], lam=study.local_lambda(params, s.length),
                                      theta=params["theta"], vsat=params["vsat"])

            def run(x):
                return model.dc(*x[:3], vs=x[3], length=s.length, width=reference.WIDTH,
                                vr=params["vr"], n=params["n"], mu=params["mu"], ut=compare.UT,
                                cox=compare.COX, psi_ref=.9, corrections=coeff)

            y = run(bias)
            for i, key in enumerate(("gm", "gds", "gmb", "gs")):
                dx = np.zeros_like(bias)
                dx[i] = 1e-6
                numerical = (run(bias+dx)["id"] - run(bias-dx)["id"])/2e-6
                np.testing.assert_allclose(y[key], numerical, rtol=1e-6, atol=2e-11)

    def test_load_line_newton(self):
        from examples.bsim3_compare import body_study

        for key in ("b", "c"):
            fit = self.fits[key]
            voltages, counts = body_study.load_line(fit)
            self.assertEqual(voltages.size, 360)
            self.assertTrue(np.all(counts <= 40))
            # Off-state from zero: a trial at the upper rail is admissible.
            self.assertEqual(counts[0, -1, 0, 0, 0], 1)
            np.testing.assert_allclose(voltages[..., 0], voltages[..., 1], atol=1e-8, rtol=0)
            s = reference.Sweep("load", 5e-6, "vd", 3.3)

            def residual(vd):
                p = dict(vg=3.3, vd=vd, vb=-3.3)
                y = study.predict(s, p, fit["params"], psi_ref=fit.get("psi_ref_V"))
                return vd - 3.3 + 1e5*y["id"]
            root = brentq(residual, 0., 3.3)
            self.assertAlmostEqual(root, voltages[0, -1, -1, -1, 0], places=8)
