"""Paired electrical supervision with an unfrozen, stochastic encoder."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")

import torch
from examples.mos_cvae import curve_joint as j, curve_vae as cv, curve_gds as gd


class JointTest(unittest.TestCase):
    def test_no_reconstruction_head_and_paired_initialization(self):
        net = j.Joint(21, "cpu")
        self.assertEqual(sum(p.numel() for p in net.parameters()), 83270+1201)
        rows = torch.randint(160, (256,))
        expected = gd.initial(10021, "cpu", True)
        torch.testing.assert_close(expected.state_dict(), net.decoder.state_dict(), atol=0., rtol=0.)
        self.assertTrue(torch.equal(rows, torch.randint(160, (256,))))
        torch.manual_seed(21)
        torch.testing.assert_close(cv.VAE().double().encoder.state_dict(), net.encoder.state_dict(),
                                   atol=0., rtol=0.)

    def test_shared_draw_and_inference(self):
        net = j.Joint(22, "cpu")
        x = torch.randn(4, 162, dtype=torch.double)
        i = torch.tensor([1, 1, 2, 3])
        mu, lv = net.posterior(x)
        eps = torch.ones_like(mu)
        codes, kl = net.draw(x, i, eps)
        expected = .5+(mu+(lv/2).exp())/6
        torch.testing.assert_close(codes, expected[i])
        torch.testing.assert_close(codes[0], codes[1])
        torch.testing.assert_close(net.codes(x), .5+mu/6)
        target = .5*(mu**2+lv.exp()-lv-1).sum(-1)[i].mean()
        torch.testing.assert_close(kl, target)

    def test_gds_loss_alone_updates_encoder_but_derivative_holds_z_fixed(self):
        net = j.Joint(23, "cpu")
        v = torch.tensor([[1.2, .7], [2.9, 1.8]], dtype=torch.double)
        x = torch.randn(2, 162, dtype=v.dtype)
        z = net.codes(x)
        target = net.decoder.log_g(v, z).detach()
        slope = torch.zeros(2, dtype=v.dtype)
        loss = gd.objective(net.decoder, v, z, target, slope, .001, True, joint=True)
        loss.backward()
        self.assertGreater(net.encoder[0].weight.grad.abs().max().item(), 0.)
        self.assertGreater(net.decoder.ann[0].weight.grad.abs().max().item(), 0.)
        h = torch.tensor([0., 1.e-5], dtype=v.dtype)
        fd = (net.decoder(v+h, z)-net.decoder(v-h, z))/2.e-5
        torch.testing.assert_close(loss, 25.*(fd/.001).square().mean(), rtol=1e-8, atol=1e-10)

    def test_train_reload_and_resume_without_pretrained_vae(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            raw, slopes = {}, {}
            rng = np.random.default_rng(27)
            for split, n in (("train", 4), ("val", 2)):
                raw[split+"_obs"] = rng.uniform(1.e-9, 1.e-3, (n, 162))
                raw[split+"_extra"] = rng.uniform(1.e-9, 1.e-3, (n, 486))
                slopes[split] = rng.uniform(1.e-7, 1.e-3, (n, 648))
            extra = rng.uniform(1.e-4, 1.e-3, (4, 16, 5))
            args = root, "smoke", 21, raw, slopes, extra
            j.train(*args)
            self.assertFalse(cv.folder(root, "smoke").exists())
            for arm in j.ARMS:
                ck = j.load(root, "smoke", 21, arm)
                self.assertEqual(ck["points"], 664)
                self.assertEqual(ck["history"][-1]["step"], 4)
                self.assertAlmostEqual(ck["scale_S"], np.sqrt((slopes["train"]**2).mean()))
                self.assertEqual(ck["mono"], 25. if arm == "joint_mono" else 0.)
                self.assertFalse(torch.equal(ck["state"]["encoder.0.weight"],
                                             j.Joint(21, "cpu").encoder[0].weight))
                self.assertAlmostEqual(ck["center"][0].item(), np.log10(raw["train_obs"][:, 0]).mean())
            path = j.checkpoint(root, "smoke", 21, "joint")
            stamp = path.stat().st_mtime_ns
            j.train(*args)
            self.assertEqual(stamp, path.stat().st_mtime_ns)

    def test_turn_uses_fixed_gate_voltages_and_detects_reversed_shape(self):
        from examples.mos_cvae.curve_joint_report import turning
        x = np.linspace(0., 3.3, 67)
        g = np.zeros(67)
        g[58] = 103.
        g[64] = 64.
        g[66] = 67.
        row = turning(x, g)
        self.assertAlmostEqual(row["peak_V"], 2.90)
        self.assertEqual(row["fall_uS"], 39.)
        self.assertEqual(row["rise_uS"], 3.)
        self.assertAlmostEqual(turning(x, x)["fall_uS"], -.3)
        with self.assertRaises(ValueError):
            turning(x[:-1], g[:-1])

    def test_electrical_loss_changes_the_posterior_variance(self):
        net = j.Joint(21, "cpu")
        x = torch.randn(3, 162, dtype=torch.double)
        idx = torch.arange(3)
        z, _ = net.draw(x, idx, torch.ones(3, 3, dtype=x.dtype))
        v = torch.ones(3, 2, dtype=x.dtype)
        y = torch.zeros(3, dtype=x.dtype)
        loss = gd.objective(net.decoder, v, z, y, y, .001, True, mono=25., joint=True)
        loss.backward()
        self.assertGreater(net.encoder[-1].weight.grad[3:].abs().max().item(), 0.)
