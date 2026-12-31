"""Tests for the two-stage, fixed-bias transfer-curve experiment."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")

import torch
from examples.mos_cvae import curve_vae as cv, data


class CurveTest(unittest.TestCase):
    def test_layout_and_identity(self):
        x = cv.grid("obs")
        self.assertEqual(x.shape, (162, 2))
        np.testing.assert_allclose(x[[0, 80, 81, 161]], [[0, .05], [3.3, .05], [0, 3.3], [3.3, 3.3]])
        self.assertTrue(set(map(tuple, cv.grid("probe"))).isdisjoint(
            map(tuple, np.vstack([x, cv.grid("extra")]))))
        cards = [cv.device("full", s, 0) for s in data.SPLITS]
        self.assertEqual(len(set(cards)), 4)
        raw = data.sample("full", data.default_seed("full"), 0, "train", 0)
        np.testing.assert_equal([cards[0].reference, cards[0].mu0], raw["card"])
        self.assertEqual(cards[0].temperature, data.T0)

    def test_vae_loss_shapes_and_scaling(self):
        net = cv.VAE().double()
        x = torch.randn(5, 162, dtype=torch.float64)
        mu, lv = net.encode(x)
        self.assertEqual(mu.shape, (5, 3))
        self.assertEqual(net.decode(mu).shape, x.shape)
        eps = torch.zeros_like(mu)
        loss = cv.vae_loss(net, x, eps)
        mse = (net.decode(mu)-x).square().mean()
        kl = .5*(lv.exp()+mu.square()-1-lv).sum(-1).mean()
        torch.testing.assert_close(loss, .99*mse+.01*kl)
        self.assertFalse(torch.equal(loss, cv.vae_loss(net, x, eps+1)))
        lo, scale = cv.z_range(mu.detach())
        norm = (mu-lo)/scale
        torch.testing.assert_close(norm.min(0).values, torch.zeros_like(lo))
        torch.testing.assert_close(norm.max(0).values, torch.ones_like(lo))

    def test_ann_jacobian_and_output(self):
        net = cv.Current().double()
        z = torch.randn(3, 3, dtype=torch.float64)
        v = torch.tensor([[1., 0.], [1.4, .05], [2., 3.3]], dtype=torch.float64)
        out = cv.response(net, v, z)
        self.assertEqual(out.shape, (3, 3))
        self.assertEqual(out[0, 0], 0.)
        torch.testing.assert_close(out[:, 0], v[:, 1]*10**net.log_g(v, z))
        for k, dv in enumerate(torch.eye(2, dtype=v.dtype)*1.e-5):
            fd = (net(v+dv, z)-net(v-dv, z))/2.e-5
            torch.testing.assert_close(fd, out[:, k+1], rtol=1e-6, atol=1e-9)
        self.assertEqual([l.out_features for l in net.modules() if isinstance(l, torch.nn.Linear)],
                         [30, 30, 1])

    def test_wasserstein(self):
        x = torch.tensor([2., 1., 4.])
        y = torch.tensor([1., 2., 6.])
        torch.testing.assert_close(cv.ann_loss(x, y), ((x-y)**2).mean()+.005*2/3)

    def test_two_stages(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            raw = cv.generate(path, "smoke", 1)
            self.assertEqual(raw["train_obs"].shape, (4, 162))
            self.assertEqual(raw["test_probe"].shape, (2, 268, 3))
            run = cv.fit(path, "smoke", 21, raw)
            saved = torch.load(run, weights_only=True)
            torch.testing.assert_close(saved["center"], torch.from_numpy(raw["train_obs"]).log10().mean(0))
            self.assertEqual(set(saved["models"]), {"two", "eight"})
            self.assertTrue(all(torch.isfinite(t).all() for t in saved["vae"].values()))
            self.assertEqual(len(saved["history"]), 6)

    def test_variation_metric_separates_common_bias(self):
        from examples.mos_cvae.curve_results import scores
        ref = np.arange(1., 19.).reshape(3, 2, 3)
        pred = ref + np.array([3., 0., -1.])
        row = scores(pred, ref)
        self.assertAlmostEqual(row["variation_r2"], 1.)
        self.assertGreater(row["id_nrmse"], 0.)
        self.assertAlmostEqual(row["gds_rmse_S"], 1.)
        self.assertAlmostEqual(scores(np.broadcast_to(ref.mean(0), ref.shape), ref)["variation_r2"], 0.)

    def test_report_and_fixed_code(self):
        from examples.mos_cvae import curve_results as cr
        with TemporaryDirectory() as tmp:
            raw = cv.generate(tmp, "smoke", 1)
            path = cv.fit(tmp, "smoke", 22, raw)
            cr.evaluate(tmp, "smoke", (22,), raw)
            with np.load(path.parent/"signals.npz") as f:
                self.assertEqual(f["code"].shape, (2, 3))
                self.assertEqual(f["two_probe"].shape, (2, 268, 3))
                self.assertEqual(f["eight_mc"].shape, (8, 4))
                self.assertTrue(np.isfinite(f["recon"]).all())
                self.assertTrue((f["two_probe"][:, [134, 201], 0] == 0).all())
                net = cv.Current().double()
                net.load_state_dict(torch.load(path, weights_only=True)["models"]["two"])
                v = torch.tensor(cv.grid("probe")[50:51])
                z = torch.tensor(f["code"][1:2])
                np.testing.assert_allclose(cv.response(net, v, z).numpy()[0],
                                           f["two_probe"][1, 50], rtol=1.e-10, atol=1.e-12)

    def test_summary_takes_median_and_pools_negative_counts(self):
        from examples.mos_cvae.curve_plots import summary
        rows = [dict(arm=arm, sweep=sweep, seed=i, id_nrmse=x, gm_nrmse=x,
                     gds_rmse_S=x, variation_r2=x, negative=i, count=20)
                for arm in cv.ARMS for sweep in ("obs", "probe")
                for i, x in enumerate((.2, .1, 1.))]
        table = summary(rows)
        self.assertEqual(len(table), 4)
        self.assertEqual(table[0]["id_nrmse"], .2)
        self.assertEqual((table[0]["negative"], table[0]["count"]), (3, 60))
