"""Regression tests for the paired G1–G6 decoder-depth study."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")

import numpy as np
import torch

from examples.mos_cvae import data, model, train
from examples.mos_cvae.circuit import DecoderDevice
from tests.test_compact import check_derivatives


class DepthTests(unittest.TestCase):
    def test_bias_errors_use_each_devices_peak(self):
        from examples.mos_cvae.depth_plots import bias_errors
        ref = np.array([[0., 1., 2.], [0., -5., -10.]])
        pred = np.array([[.1, 1.2, 2.], [-1., -4., -11.]])
        errors = bias_errors(ref, pred)
        np.testing.assert_allclose(errors, [[.05, .1, 0], [.1, .1, .1]])

    def test_identity_and_projected_input(self):
        torch.manual_seed(23)
        net = model.CVAE((12,)*5, 1, residual=True)
        short = model.CVAE((12,), 1)
        layers = net.decoder.layers
        short.decoder.layers[0].load_state_dict(layers[0].state_dict())
        short.decoder.layers[-1].load_state_dict(layers[-1].state_dict())
        with torch.no_grad():
            for layer in (layers[2], layers[4]):
                layer.weight.zero_()
                layer.bias.zero_()
        c = torch.zeros((1, 2), dtype=torch.float64)
        args = (c, c, c.new_tensor([[[1., .7, 0., 0.]]]), c.new_full((1, 1, 1), data.T0))
        for a, b in zip(short.decoder.stamp(*args), net.decoder.stamp(*args)):
            torch.testing.assert_close(a, b, atol=1e-26, rtol=1e-11)
        with self.assertRaises(ValueError):
            model.CVAE((12,)*4, 1, residual=True)
        with self.assertRaises(ValueError):
            model.compact(net, [list(range(10))]*5)

    def test_matching_inputs_and_initial_parameters(self):
        from examples.mos_cvae import depth
        ref = depth.initial("G1", 1, 17)
        for i, count in enumerate((67716, 100740, 133764), 1):
            a = depth.initial(f"G{i}", 1, 17)
            b = depth.initial(f"G{i+3}", 1, 17)
            self.assertEqual(len(a.decoder.widths), 3+i*2)
            self.assertEqual(sum(p.numel() for p in b.decoder.parameters()), count)
            self.assertFalse(a.decoder.residual)
            self.assertTrue(b.decoder.residual)
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(p, q)
            for p, q in zip(ref.encoder.parameters(), b.encoder.parameters(), strict=True):
                torch.testing.assert_close(p, q)

    def test_short_run_and_resume(self):
        from examples.mos_cvae import depth
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"run"
            cfg = depth.preset("smoke")
            data.generate(root, cfg.profile, cfg.seed, lambda _: None)
            rows = depth.fit_one(root, dest, cfg, "G4", -1)
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows, depth.fit_one(root, dest, cfg, "G4", -1))
            net, scales = train.load_model(dest/"G4p"/"final.pt")
            self.assertTrue(net.decoder.residual)
            self.assertEqual(len(scales["mean"]), 4)
            self.assertEqual(net.decoder.polarity, -1)
            c = torch.tensor(data.conditions(7))
            dev = DecoderDevice(net.decoder, c.new_tensor([0., 1.]), c)
            check_derivatives(dev, np.array([-2., -.7, .5, 0.]))

    def test_independent_holdout_and_reporting(self):
        from examples.mos_cvae import depth, depth_plots, report
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"run"
            cfg = depth.preset("smoke")
            depth.prepare(root, cfg, progress=lambda _: None)
            self.assertNotEqual(cfg.seed, depth.HOLDOUT)
            depth.fit(root, dest, cfg)
            results = depth.measure(root, dest, cfg, points=3)
            self.assertEqual([r["model"] for r in results], list(depth.ARMS))
            with np.load(dest/"predictions.npz") as pred:
                held = data.read(root, cfg.profile, depth.HOLDOUT, "test")
                np.testing.assert_array_equal(pred["card"], held["card"])
                for arm in depth.ARMS:
                    self.assertEqual(pred[arm].shape, pred["ref"].shape)
            for a in depth.ARMS:
                self.assertEqual(len(report.read_rows(dest/(a+"n"), "history.csv")), 5)
            depth_plots.export([dest], root/"report")
            rows = report.read_rows(root/"report", "summary.csv")
            self.assertEqual(len(rows), 6)
            for a, row in zip(depth.ARMS, rows):
                self.assertEqual(int(row["dc_points"]), 3)
                self.assertEqual(row["model"], a)
            for name in ("loss", "derivatives", "nmos", "pmos", "nmos-pairs", "pmos-pairs", "metrics", "bias"):
                self.assertGreater((root/"report"/(name+".png")).stat().st_size, 1000)
            self.assertTrue((root/"report"/"report.pdf").read_bytes().startswith(b"%PDF"))
            with self.assertRaises(ValueError):
                depth.measure(root, dest, depth.preset("smoke", 19), points=3)
            with self.assertRaises(ValueError):
                depth_plots.export([dest, dest], root/"invalid")
