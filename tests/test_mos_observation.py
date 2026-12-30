"""Checks for the ordinary CVAE observation experiment."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import data, model, train
from examples.mos_cvae.circuit import DecoderDevice
from tests.test_compact import check_derivatives


class ObservationTests(unittest.TestCase):
    def test_four_latent_and_small_head(self):
        from examples.mos_cvae import observation as obs
        weights = []
        for arm, width in zip("ABCDE", (3, 7, 18, 66, 7)):
            net = obs.initial(arm, 1, 17)
            self.assertEqual(net.encoder[0].in_features, width)
            self.assertEqual(net.encoder[-1].out_features, 8)
            self.assertEqual(net.decoder.layers[0].in_features, 10)
            weights.append(net.decoder.state_dict())
        for w in weights[1:]:
            torch.testing.assert_close(w, weights[0], rtol=0, atol=0)
        c = torch.tensor(data.conditions(0))
        check_derivatives(DecoderDevice(net.decoder, c.new_zeros(4), c), np.array([2., .7, -.5, 0.]))

    def test_information_and_query_separation(self):
        from examples.mos_cvae import observation as obs
        cards = [data.sample("smoke", 137, 0, "train", i) for i in range(2)]
        b = train.inputs({k: np.stack([card[k] for card in cards]) for k in cards[0]}, "cpu")
        self.assertNotIn("card", b)
        for arm, width in zip("ABCDE", (1, 5, 16, 64, 5)):
            sc = dict(model.fit_scales(b), protocol=arm)
            x = model.observations(b, sc)
            self.assertEqual(x.shape, (2, width))
            changed = dict(b, y=b["y"].clone())
            changed["y"][:, data.N_OBS:] = float("nan")
            if arm != "D":
                changed["y"][:, :, 4:] = float("nan")
            if arm in "ABE":
                changed["y"][:, :obs.ANCHOR, 1] = float("nan")
                changed["y"][:, obs.ANCHOR+1:, 1] = float("nan")
            torch.testing.assert_close(x, model.observations(changed, sc))
            self.assertTrue(torch.isfinite(x).all())
            if arm == "E":
                full = model.observations(b, dict(sc, protocol="C"))
                torch.testing.assert_close(x[:, 0], full[:, obs.ANCHOR])
                raw = model.observations(b, dict(sc, protocol="B"))
                torch.testing.assert_close(x[:, 1:], raw[:, 1:])
            pack = obs.queries(b, sc, 32)
            self.assertEqual(pack["v"].shape[1], obs.BUDGET)
            self.assertTrue(torch.isfinite(pack["x"]).all())
            for i, v in enumerate(pack["v"]):
                self.assertTrue(all(any(torch.equal(row, q) for q in b["v"][i,16:]) for row in v))
            torch.testing.assert_close(pack, obs.queries(b, sc, 32))

    def test_same_design_score_detects_constant_and_reversed_ranking(self):
        from examples.mos_cvae import observation as obs
        y = np.array([[0., 2.], [0., 4.], [0., 6.]])
        self.assertAlmostEqual(obs.skill(y, y+0.01), 1.)
        self.assertAlmostEqual(obs.skill(y, y*0), 0.)
        self.assertAlmostEqual(obs.skill(y, y[::-1]), -3.)

    def test_paired_smoke_and_resume(self):
        from examples.mos_cvae import depth, observation as obs
        with TemporaryDirectory() as folder:
            path = Path(folder)
            cfg = depth.preset("smoke")
            obs.prepare(path/"data", cfg, progress=lambda _: None)
            run = path/"smoke"/"s17"
            obs.fit(path/"data", run, cfg)
            first = (run/"Bn"/"final.pt").stat().st_mtime_ns
            rows = obs.fit_one(path/"data", run, cfg, "B", 1)
            self.assertEqual(len(rows), 5)
            self.assertEqual((run/"Bn"/"final.pt").stat().st_mtime_ns, first)
            results = obs.measure(path/"data", run, cfg, points=3)
            self.assertEqual([r["model"] for r in results], list("ABCDE")+["G6"])
            self.assertTrue(all(int(r["dc_points"]) == 3 for r in results))
            with np.load(run/"predictions.npz") as a:
                self.assertEqual(a["B_z"].shape[-1], 4)
                self.assertEqual(a["G6_z"].shape[-1], 2)
                self.assertEqual(a["draw"].shape[-1], 4)
            with self.assertRaises(ValueError):
                obs.load(run, depth.preset("smoke", 18))
            self.assertNotEqual(obs.test_seed(cfg), depth.test_seed(cfg))
            from examples.mos_cvae import observation_plots
            with self.assertRaises(ValueError):
                observation_plots.export([run, run], path/"report")
            observation_plots.export([run], path/"report")
            self.assertGreater((path/"report"/"report.pdf").stat().st_size, 1000)
            self.assertTrue((path/"report"/"mismatch.png").is_file())
            self.assertEqual(len((path/"report"/"summary.csv").read_text().splitlines()), 7)

    def test_individual_offsets_use_the_same_reference_scale(self):
        from examples.mos_cvae.observation_plots import offsets
        group = np.array([0, 0, 4, 4])
        ref = np.array([3., 5., -3., -5.])
        # Positive offsets mean stronger devices for either polarity.
        np.testing.assert_allclose(offsets(ref, ref, group), [-25., 25., -25., 25.])
        np.testing.assert_allclose(offsets(ref, ref+1., group), [-25., 25., -25., 25.])
        np.testing.assert_allclose(offsets(ref, ref*0., group), 0.)
