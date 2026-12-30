"""Current mismatch across same-size devices at a shared operating point."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import batch_bias, data, depth, model, observation, study, variation


class VariationTests(unittest.TestCase):
    def test_centering_and_gradient(self):
        group = torch.tensor([1, 0, 1, 0, 2])
        err = torch.tensor([[2.], [6.], [4.], [2.], [-1.]], dtype=torch.float64,
                           requires_grad=True)
        result = model._variation(err, group)
        self.assertAlmostEqual(result.item(), 2.)
        result.backward()
        np.testing.assert_allclose(err.grad.flatten(), [-.4, .8, .4, -.8, 0.])
        offsets = torch.tensor([9., 10., 9., 10., 12.])[:, None]
        self.assertAlmostEqual(model._variation(err + offsets, group).item(), 2.)
        self.assertTrue(torch.autograd.gradcheck(lambda e: model._variation(e, group), err))

    def test_only_the_training_objective_changes(self):
        raw = [data.sample("smoke", 137, g, "train", i) for g in (0, 1) for i in range(3)]
        tr = study._partition({k: np.stack([c[k] for c in raw]) for k in raw[0]}, 1, "cpu")
        scales = dict(model.fit_scales(tr), protocol="E")
        control = batch_bias.shared_queries(tr, scales, 17, size=16, same=True)
        exp = variation.samples(tr, scales, 17)
        for k in control:
            torch.testing.assert_close(control[k], exp[k], rtol=0, atol=0)
        net = observation.initial("E", 1, 17)
        base = model.losses(net, control, scales, training=True)
        parts = model.losses(net, exp, scales, training=True)
        self.assertLessEqual(float(parts["variation"].detach()), float(parts["linear"].detach())+1e-15)
        self.assertGreater(float(parts["variation"].detach()), 0.)
        for key, value in base.items():
            torch.testing.assert_close(value, parts[key], rtol=0, atol=0)
        def objective(p):
            return model.objective(p, 1e-4, .25, .25)
        torch.testing.assert_close(objective(parts), objective(base)+parts["variation"])
        self.assertNotIn("variation", model.losses(net, exp, scales))

    def test_new_holdout_and_spec(self):
        cfg = depth.preset("pilot")
        self.assertNotIn(variation.test_seed(cfg), (cfg.seed, batch_bias.test_seed(cfg)))
        for name in variation.ARMS[:-1]:
            self.assertEqual(variation.spec(cfg, name, 1), batch_bias.spec(cfg, name, 1))
        self.assertNotEqual(variation.spec(cfg, variation.EXTRA, 1),
                            batch_bias.spec(cfg, "E_same_batch", 1))

    def test_separates_drains_and_temperature(self):
        # Same geometry, but every measurement is at a different VDS or T.
        cards = [data.sample("smoke", 137, 0, "train", i) for i in range(3)]
        tr = study._partition({k: np.stack([v[k] for v in cards]) for k in cards[0]}, 1, "cpu")
        scales = dict(model.fit_scales(tr), protocol="E")
        sample = variation.samples(tr, scales, 17)
        sample["v"][1, 0, 1] += .2
        sample["temp"][2, 0, 0] += 10.
        net = observation.initial("E", 1, 17)
        terms = model.losses(net, sample, scales, training=True)
        self.assertEqual(terms["variation"].item(), 0.)
        with self.assertRaises(ValueError):
            model._with_variation(tr, tr["group"])

    def test_smoke_end_to_end(self):
        from examples.mos_cvae import variation_plots
        cfg = depth.preset("smoke")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            root, out = path/"data", path/"s17"
            variation.prepare(root, cfg, progress=lambda _: None)
            variation.fit(root, out, cfg)
            folder = out/(variation.EXTRA+"n")
            before = (folder/"final.pt").stat().st_mtime_ns
            variation.fit_one(root, out, cfg, variation.EXTRA, 1)
            self.assertEqual(before, (folder/"final.pt").stat().st_mtime_ns)
            self.assertIn("train_variation", (folder/"history.csv").read_text().splitlines()[0])
            self.assertNotIn("train_variation", (out/"E_same_batchn"/"history.csv").read_text())
            with self.assertRaises(ValueError):
                variation.load(out, depth.preset("smoke", 18))
            check = variation.measure(root, out, cfg, points=3)
            self.assertEqual([r["model"] for r in check], list(variation.ARMS))
            dest = path/"report"
            with self.assertRaises(ValueError):
                variation_plots.export([out, out], dest)
            rows = variation_plots.export([out], dest)
            self.assertEqual(len(rows), 5)
            for row in rows:
                self.assertEqual(row["dc_points"], 3)
                self.assertTrue(np.isfinite(row["sweep_skill"]))
            self.assertTrue((dest/"report.pdf").is_file())
