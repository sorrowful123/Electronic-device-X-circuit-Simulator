"""D16 × 2 paired encoder-width checks."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import device_batch as batch, depth, observation, train


class EncoderTests(unittest.TestCase):
    def test_wider_encoder_preserves_decoder_and_draws(self):
        cfg = replace(batch.preset("pilot", 18), wg=1.)
        wide = "device16x2E2"
        for sign in (1, -1):
            c = depth._config(cfg, sign)
            original = batch.spec(cfg, batch.LONG, sign)
            larger = batch.spec(cfg, wide, sign)
            self.assertEqual(larger["config"], original["config"])
            self.assertEqual(larger["extension"], 60)
            np.testing.assert_array_equal(batch._training_plan(c, wide, 96, 48),
                                          batch._training_plan(c, batch.LONG, 96, 48))
            base = observation.initial("E", sign, c.train_seed)
            net = batch._initial(larger)
            self.assertEqual([(layer.in_features, layer.out_features) for layer in net.encoder
                              if isinstance(layer, torch.nn.Linear)], [(7, 128), (128, 64), (64, 8)])
            self.assertEqual(sum(p.numel() for p in net.encoder.parameters()), 9800)
            self.assertEqual(net.decoder.latent, 4)
            for name, param in base.decoder.state_dict().items():
                self.assertTrue(torch.equal(net.decoder.state_dict()[name], param))
            for name, param in batch._initial(larger).state_dict().items():
                self.assertTrue(torch.equal(net.state_dict()[name], param))

    def test_holdout_and_matched_control(self):
        from examples.mos_cvae import d16_encoder as exp
        cfg = exp.preset("pilot", 17)
        self.assertEqual(cfg.wg, 1.)
        self.assertEqual(exp.draws(cfg)["original"], 20270211)
        self.assertNotIn(exp.draws(cfg)["unseen"], {cfg.seed, 20270211, 20270221, 20270301})
        with self.assertRaises(ValueError):
            exp.prepare(None, replace(cfg, seed=exp.draws(cfg)["unseen"]))

    def test_resume_and_measure(self):
        from examples.mos_cvae import d16_encoder as exp
        from examples.mos_cvae.report import read_rows
        cfg = exp.preset("smoke")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"s17"
            exp.prepare(root, cfg, progress=lambda _: None)
            exp.fit(root, folder, cfg)
            snapshots = [folder/"wg1"/(arm+suffix)/"final.pt"
                         for arm in (batch.LONG, batch.WIDE) for suffix in "np"]
            times = [f.stat().st_mtime_ns for f in snapshots]
            exp.fit(root, folder, cfg)
            self.assertEqual(times, [f.stat().st_mtime_ns for f in snapshots])
            for i, f in enumerate(snapshots):
                net, scales = train.load_model(f)
                self.assertEqual(scales["protocol"], "E")
                self.assertEqual(net.encoder[0].out_features, 32 if i < 2 else 128)
                self.assertEqual(net.decoder.layers[0].in_features, 10)
                self.assertEqual(net.decoder.polarity, 1 if i % 2 == 0 else -1)
            with self.assertRaises(ValueError):
                exp.load(folder, replace(cfg, wg=.25))
            exp.measure(root, folder, cfg)
            dest = root/"report"
            summary = exp.export([folder], dest)
            self.assertEqual(len(summary), 20)
            self.assertTrue((dest/"report.pdf").is_file())
            scores = read_rows(dest, "variation.csv")
            self.assertEqual(len(scores), 4)
            for row in scores:
                with np.load(folder/"encoder"/(row["draw"]+".npz")) as ar:
                    self.assertEqual(ar[row["model"]+"_z"].shape[1], 4)
                    y = np.split(ar["ref"][..., 0], 4, 1)
                    p = np.split(ar[row["model"]][..., 0], 4, 1)
                    # Two devices per design in smoke. Centering them is equivalent
                    # to evaluating the difference of the two currents at each bias.
                    dy, dp = [np.diff(np.concatenate((a[1], a[3]), axis=1), axis=0)[::2]
                              for a in (y, p)]
                    skill = 1 - np.sum((dy-dp)**2, axis=1)/np.sum(dy**2, axis=1)
                    self.assertAlmostEqual(float(row["skill"]), np.median(skill))
            snapshots[2].write_bytes(snapshots[0].read_bytes())
            with self.assertRaises(ValueError):
                exp.load(folder, cfg)
