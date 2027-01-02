"""Bounded synthetic variation and the fixed-temperature NMOS DC teacher."""
import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
from examples.mos_cvae import process_dc as dc, process_report, process_study as study, small_ann as ann


class ProcessTests(unittest.TestCase):
    def test_gpu_training_requires_one_worker(self):
        with TemporaryDirectory() as td, self.assertRaises(ValueError):
            study.run(Path(td), "smoke", (21,), ("P7",), 2, device="cuda")

    def test_training_split_and_resume(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            study.run(root, "smoke", (21,), ("P7",), 1)
            path = study.folder(root, "P7")
            ck = ann.checkpoint(path, "smoke", "device", "30x5", 21)
            stamp = ck.stat().st_mtime_ns
            study.run(root, "smoke", (21,), ("P7",), 1)
            self.assertEqual(stamp, ck.stat().st_mtime_ns)
            raw = study.read(path, "smoke", "P7")
            self.assertEqual(raw["train_obs"].shape, (4, 162))
            self.assertEqual(raw["test_probe"].shape, (2, 268, 3))
            self.assertEqual(raw["test_random"].shape, (2, 16, 3))
            np.testing.assert_allclose(raw["test_probe"][0],
                                       dc.labels(raw["test_card"][0], ann.cv.grid("probe")))
            with self.assertRaises(ValueError):
                study.read(path, "smoke", "P4")
            process_report.evaluate(root, root/"report", "smoke", (21,), ("P7",))
            with (root/"report"/"scores.csv").open() as f:
                scores = {r["sweep"]: int(r["count"]) for r in csv.DictReader(f)}
            self.assertEqual(scores["probe"], 536)
            self.assertEqual(scores["random"], 32)
            self.assertEqual(scores["raw_zero"], 268)
            for sweep in ("vd0.7", "vd1.8", "vg1.5", "vg2.8"):
                self.assertEqual(scores[sweep], 134)

    def test_bounded_paired_nonuniform(self):
        draws = np.stack([dc.draw("full", "train", i, "P7") for i in range(4096)])
        self.assertEqual(draws.shape, (4096, 7))
        self.assertTrue((np.abs(draws) < .05).all())
        self.assertTrue((np.abs(draws.mean(0)) < .001).all())
        self.assertTrue(((abs(draws) < .02).mean(0) > .7).all())
        self.assertTrue((draws.std(0) > .010).all())
        for row in draws:
            self.assertLess(max(abs(dc.derived(row))), .05)
        for i in range(8):
            for group, n in dc.GROUPS.items():
                d = dc.draw("full", "train", i, group)
                np.testing.assert_array_equal(d[:n], draws[i, :n])
                np.testing.assert_array_equal(d[n:], 0.)
            self.assertFalse(np.array_equal(draws[i], dc.draw("full", "test", i, "P7")))
        with self.assertRaises(ValueError):
            dc.labels(np.full(7, .051), np.ones((1, 2)))

    def test_nominal_and_geometry_agree_with_v11_dual_numbers(self):
        pts = np.array([[0., .05], [.8, .12], [1.2, 0.], [1.5, 1e-8], [1.8, .7],
                        [2.9, 1.8], [3.2, 1.8], [3.3, 3.3]])
        for d in (np.zeros(7), dc.draw("full", "train", 10, "P4"),
                  np.array([-.01, .02, -.03, .025, 0., 0., .012])):
            ref, mu, w, length, _, _, speed = 1+d
            base = ann.data.MOS("n")
            mos = ann.data.MOS("n", reference=base.reference*ref, mobility=mu*base.mu0,
                               width=w*10e-6, length=length*.55e-6, vsat=speed*base.speed)
            np.testing.assert_allclose(dc.labels(d, pts), ann._label(mos, pts),
                                       rtol=1e-9, atol=2e-15)

    def test_coupled_oxide_doping_and_voltage_derivatives(self):
        d = np.array([-.004, -.021, .025, .001, .02, .03, -.01])
        cox, psi, gamma, n, ref = dc.derived(d)
        self.assertAlmostEqual(cox, 1/1.02-1)
        self.assertAlmostEqual(gamma, 1.02*np.sqrt(1.03)-1)
        self.assertTrue(psi > 0 and n > 0 and ref > 0)
        pts = np.array([[.8, .05], [1.2, 2.4], [2.3, .7], [3.1, 1.8]])
        pred = dc.labels(d, pts)
        step = 2e-5
        for j, dv in enumerate(np.eye(2)*step):
            a, b, c, e = [dc.labels(d, pts+k*dv)[:, 0] for k in (-2, -1, 1, 2)]
            np.testing.assert_allclose(pred[:, j+1], (a-8*b+8*c-e)/(12*step),
                                       rtol=1e-7, atol=2e-12)
