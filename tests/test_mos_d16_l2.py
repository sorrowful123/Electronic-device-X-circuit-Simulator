"""Loss, random streams and restart isolation for the D16 L2 comparison."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import d16_encoder as enc, train


class RegularizationTests(unittest.TestCase):
    def test_weight_norm_and_gradient(self):
        layer = torch.nn.Linear(2, 1).double()
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[3., 4.]]))
            layer.bias.fill_(20)
        norm = train.weight_norm(layer)
        self.assertEqual(float(norm.detach()), 5.)
        norm.backward()
        np.testing.assert_allclose(layer.weight.grad, [[.6, .8]])
        self.assertIsNone(layer.bias.grad)
        layer.zero_grad()
        with torch.no_grad():
            layer.weight.zero_()
        train.weight_norm(layer).backward()
        self.assertEqual(layer.weight.grad.abs().sum(), 0.)

    def test_paired_training(self):
        from examples.mos_cvae import d16_l2 as exp
        for width in enc.ARMS:
            base = enc.preset("pilot", 18)
            old = enc.batch.spec(base, enc.ARMS[width], -1)
            for arm, weight, count in (("free", 0., 20), ("l2", 5e-5, 20), ("long", 5e-5, 60)):
                settings = exp.spec(base, width, arm, -1)
                self.assertEqual(settings["mono"], 0.)
                cfg = train.RegularizedConfig(**settings["config"])
                self.assertEqual((cfg.l2, cfg.epochs, cfg.tune, cfg.wg), (weight, 120, count, 1.))
                self.assertEqual(settings["extension"], 60)
                ori = enc.batch.depth._config(base, -1)
                expected = enc.batch._training_plan(ori, enc.ARMS[width], 96, 48)
                plan = exp.plan(base, width, -1, cfg, 96, 48)
                self.assertEqual(plan.shape, ((180+count)*6, 16, 18))
                np.testing.assert_array_equal(expected, plan[:1200])
                seeds = [train._epoch_seed(cfg, phase, k)
                         for phase, length in zip(("base", "tune", "final"), (120, count, 60))
                         for k in range(length)]
                order = list(range(140))+list(range(200, 180+count))+list(range(140, 200))
                self.assertEqual(seeds, [old["config"]["train_seed"]+s for s in order])
                for a, b in zip(enc.batch._initial(settings).parameters(),
                                enc.batch._initial(old).parameters()):
                    self.assertTrue(torch.equal(a, b))

    def test_runs_and_selection(self):
        from examples.mos_cvae import d16_l2 as exp
        from examples.mos_cvae.report import read_rows
        from unittest.mock import patch
        import json
        cfg = enc.preset("smoke")
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp)/"data", Path(tmp)/"s17"
            enc.prepare(root, cfg, progress=lambda _: None)
            with patch.object(train, "prior_queries", side_effect=AssertionError("Unexpected prior")):
                for arm in ("long", "free", "l2"):
                    h = exp.fit_one(root, out, cfg, "E2", arm, 1)
                    folder = exp.folder(out, "E2", arm, 1)
                    count = 6 if arm == "long" else 2
                    self.assertEqual(sum(r["phase"] == "tune" for r in h), count)
                    for r in h:
                        self.assertFalse(any("mono" in k for k in r))
                        for key, beta in (("train_", r["beta"]), ("val_", cfg.beta)):
                            expected = sum(r[key+k]*a for k, a in [
                                ("linear", 1), ("log", 1), ("charge", 1), ("conductance", 1),
                                ("capacitance", cfg.wc), ("kl", beta)])
                            if key == "train_" and arm != "free":
                                expected += exp.LAMBDA*r["train_l2"]
                            self.assertAlmostEqual(expected, r[key+"loss"])
                    before = (folder/"final.pt").stat().st_mtime_ns
                    self.assertEqual(exp.fit_one(root, out, cfg, "E2", arm, 1), h)
                    self.assertEqual((folder/"final.pt").stat().st_mtime_ns, before)
                    self.assertEqual(len(read_rows(folder, "history.csv")), len(h))
            self.assertEqual(read_rows(exp.folder(out, "E2", "l2", 1), "history.csv")[:28],
                             read_rows(exp.folder(out, "E2", "long", 1), "history.csv")[:28])
            file = exp.folder(out, "E2", "long", 1)/"spec.json"
            spec = json.loads(file.read_text())
            spec["config"]["l2"] = 0
            train.write_json(file, spec)
            with self.assertRaises(ValueError):
                exp.fit_one(root, out, cfg, "E2", "long", 1)

    def test_reports_and_diagnostics(self):
        from examples.mos_cvae import d16_l2 as exp
        from examples.mos_cvae.report import read_rows
        cfg = enc.preset("smoke")
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp)/"data", Path(tmp)/"s17"
            exp.prepare(root, cfg, progress=lambda _: None)
            exp.fit(root, out, cfg, widths=("E0",))
            exp.measure(root, out, cfg, "E0")
            dest = Path(tmp)/"results"
            exp.export([out], dest, widths=("E0",))
            scores = read_rows(dest, "summary.csv")
            self.assertEqual(len(scores), 3*4*5)
            self.assertEqual({q["model"] for q in scores}, set(exp.ARMS))
            self.assertEqual(len(read_rows(dest, "variation.csv")), 3*4)
            self.assertEqual(len(read_rows(dest, "stages.csv")), 2*3*4)
            self.assertTrue((dest/"report.pdf").is_file())
            with np.load(out/"eval"/"E0"/"fresh.npz") as a:
                self.assertEqual(a["long_z"].shape[1], 4)
                gds = np.split(a["long"], 4, axis=1)[2][..., 2]
                row = next(r for r in scores if r["model"] == "long" and r["sweep"] == "vds1.8"
                           and r["draw"] == "fresh")
                self.assertEqual(int(row["negative"]), (gds < -1e-11).sum())
            prior = read_rows(dest, "prior.csv")
            self.assertEqual(len(prior), 4)
            self.assertTrue(all(0 <= int(r["negative"]) <= int(r["points"]) for r in prior))
            trials = exp.dc(root, out, cfg, "fresh", 0, widths=("E0",))
            self.assertEqual(len(trials), 5*33)
            self.assertEqual(len({(r["model"], r["vin"]) for r in trials}), 5*33)
            with self.assertRaises(ValueError):
                exp.export([out, out], dest, widths=("E0",))
