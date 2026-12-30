"""Same-bias versus cross-bias MOS supervision."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import data, depth, model, observation, same_bias, study


class PairingTests(unittest.TestCase):
    def test_single_query_matches_selected_observation(self):
        cards = [data.sample("smoke", 137, 0, "train", i) for i in range(5)]
        batch = study._partition({k: np.stack([c[k] for c in cards]) for k in cards[0]}, 1, "cpu")
        rows = torch.arange(len(cards))
        for protocol in "BE":
            scales = dict(model.fit_scales(batch), protocol=protocol)
            for seed in (17, 18, 19):
                rng = torch.Generator().manual_seed(seed + 500000)
                anchors = torch.randint(16, (len(cards),), generator=rng)
                ref = observation.queries(batch, scales, seed)
                same = same_bias.one_query(batch, scales, seed, same=True)
                other = same_bias.one_query(batch, scales, seed, same=False)
                for result in (same, other):
                    torch.testing.assert_close(result["x"], ref["x"], rtol=0, atol=0)
                    self.assertEqual(set(result), {"x", "c", "v", "temp", "y", "j"})
                    self.assertEqual(result["v"].shape, (5, 1, 4))
                for k in ("v", "temp", "y", "j"):
                    torch.testing.assert_close(same[k][:, 0], batch[k][rows, anchors])
                self.assertTrue((other["v"] != same["v"]).any(-1).all())
                for i, v in enumerate(other["v"][:, 0]):
                    self.assertTrue(any(torch.equal(v, q) for q in batch["v"][i, :16]))
                torch.testing.assert_close(other, same_bias.one_query(batch, scales, seed, same=False))

    def test_holdout(self):
        cfg = depth.preset("pilot")
        self.assertNotIn(same_bias.test_seed(cfg), (cfg.seed, observation.test_seed(cfg),
                                                   depth.test_seed(cfg)))
        self.assertNotEqual(same_bias.test_seed(cfg), same_bias.test_seed(depth.preset("full")))

    def test_grid_distinguishes_copying_from_transfer(self):
        truth = np.array([[1., 10.], [3., 14.]])
        # Both observations decode perfectly at their own point only.
        prediction = np.stack([np.diag(row) for row in truth])
        score = same_bias.grid_scores(truth, prediction)
        self.assertAlmostEqual(score["same_skill"], 1.)
        self.assertAlmostEqual(score["same_error"], 0.)
        self.assertAlmostEqual(score["other_skill"], 0.)
        self.assertGreater(score["other_error"], .5)
        np.testing.assert_allclose(same_bias.grid_scores(truth, prediction.transpose(0, 2, 1))
                                   ["same_error"], 0.)
        prediction[:] = truth[:, None, :]
        score = same_bias.grid_scores(truth, prediction)
        self.assertEqual(score["other_error"], 0.)
        self.assertEqual(score["other_skill"], 1.)

    def test_smoke_end_to_end(self):
        cfg = depth.preset("smoke", 17)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "s17"
            same_bias.prepare(root/"data", cfg, progress=lambda _: None)
            same_bias.fit(root/"data", out, cfg)
            path = out/"E_samen"/"final.pt"
            old = path.stat().st_mtime_ns
            same_bias.fit_one(root/"data", out, cfg, "E_same", 1)
            self.assertEqual(old, path.stat().st_mtime_ns)
            with self.assertRaises(ValueError):
                same_bias.load(out, depth.preset("smoke", 18))
            records = same_bias.measure(root/"data", out, cfg, points=3)
            self.assertEqual([x["model"] for x in records], list(same_bias.ARMS))
            with np.load(out/"grid.npz") as g, np.load(out/"predictions.npz") as curves:
                for name in same_bias.ARMS:
                    self.assertEqual(g[name].shape, (16, 16, 16))
                    np.testing.assert_allclose(g[name+"_z"][:, model.ANCHOR], curves[name+"_z"])
            from examples.mos_cvae import same_bias_plots
            with self.assertRaises(ValueError):
                same_bias_plots.export([out, out], root/"report")
            rows = same_bias_plots.export([out], root/"report")
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r["dc_points"] == 3 for r in rows))
            self.assertGreater((root/"report"/"report.pdf").stat().st_size, 1024)
