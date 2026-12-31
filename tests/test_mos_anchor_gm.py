"""Same-point ID vs ID + gm, without query or parameter-card inputs."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import single_device as exp


class AnchorTests(unittest.TestCase):
    def test_derivative_at_anchor_and_only_there(self):
        with TemporaryDirectory() as root:
            raw = exp.samples(root, "smoke", "train", True)
            b = exp.with_anchor_gm(raw)
            self.assertNotIn("anchor_gm", raw)
            self.assertNotIn("a", b)
            self.assertEqual(b["anchor_gm"].shape, (4,))
            self.assertTrue(torch.equal(b["j"], raw["j"]))
            base = exp.data.MOS("n")
            for idx, (u, w) in enumerate(raw["a"].numpy()):
                card = exp.data.card(0, base.reference+.01*u, base.mu0*np.exp(.05*w))
                def current(offset):
                    return float(card.evaluate(1.5+offset, 1.8, 0., 0.).currents[1])
                d = 2e-5
                fd = (current(-2*d)-8*current(-d)+8*current(d)-current(2*d))/(12*d)
                self.assertAlmostEqual(fd, float(b["anchor_gm"][idx]), delta=1e-11)
            with self.assertRaises(ValueError):
                exp.with_anchor_gm(dict(raw, anchor=raw["anchor"]+.001))

    def test_same_start_then_independent_gm_gradient(self):
        with TemporaryDirectory() as root:
            b = exp.with_anchor_gm(exp.samples(root, "smoke", "train", True))
            sc = exp.scales(b)
            self.assertTrue(torch.equal(sc["gm_mean"], b["anchor_gm"].mean()))
            self.assertTrue(torch.equal(sc["gm_std"], b["anchor_gm"].std(unbiased=False)))
            for arm in "BD":
                old, new = (exp.build(arm, t, 21) for t in ("V", "Vgm"))
                self.assertEqual(new.encoder[0].in_features, 8)
                for p, q in zip(old.decoder.parameters(), new.decoder.parameters()):
                    self.assertTrue(torch.equal(p, q))
                z0, _ = exp.latent(old, b, sc)
                z1, _ = exp.latent(new, b, sc)
                torch.testing.assert_close(z0, z1, atol=1e-15, rtol=1e-14)
                self.assertEqual(new.encoder[0].weight[:, -1].count_nonzero(), 0)
                sum(exp.loss(new, b, sc, training=True).values()).backward()
                self.assertGreater(new.encoder[0].weight.grad[:, -1].abs().sum(), 0)
                with torch.no_grad():
                    new.encoder[0].weight[:, -1].fill_(.1)
                z, _ = exp.latent(new, b, sc)
                self.assertFalse(torch.equal(z, z1))
                changed = dict(b, a=torch.randn(4, 2), j=b["j"]+1., y=b["y"]+1., v=b["v"]+1.)
                self.assertTrue(torch.equal(z, exp.latent(new, changed, sc)[0]))
                self.assertTrue(torch.equal(z0, exp.latent(old, dict(b, anchor_gm=None), sc)[0]))

    def test_replay(self):
        with TemporaryDirectory() as root:
            path = exp.fit(root, "smoke", "Vgm", "B", 21)
            net, sc, h = exp.restore(path)
            b = exp.with_anchor_gm(exp.samples(root, "smoke", "val", True))
            self.assertAlmostEqual(float(sum(exp.loss(net, b, sc).values()).detach()),
                                   min(row["val"] for row in h))
            before = path.stat().st_mtime_ns
            exp.fit(root, "smoke", "Vgm", "B", 21)
            self.assertEqual(before, path.stat().st_mtime_ns)
            self.assertNotIn("Vgm", exp.TASKS)  # Old job list remains fixed.

    def test_heldout_and_voltage_limits(self):
        from examples.mos_cvae import anchor_gm as study
        with TemporaryDirectory() as tmp:
            a = study.fresh(tmp, "smoke")
            b = exp.samples(tmp, "smoke", "test", True)
            self.assertTrue(torch.equal(a["v"][0], b["v"][0]))
            self.assertFalse(set(map(tuple, a["a"].tolist())) & set(map(tuple, b["a"].tolist())))
            self.assertTrue(torch.equal(a["a"], study.fresh(tmp, "smoke")["a"]))
            raw = exp.biases("pilot", "train")
            bounds = {r["name"]: r for r in study.voltages(raw)}
            self.assertAlmostEqual(bounds["VDS"]["max_V"], 3.29417570, places=7)
            self.assertAlmostEqual(bounds["VSB"]["max_V"], -bounds["VBS"]["min_V"])
            self.assertAlmostEqual(bounds["VDB"]["max_V"], (raw[:, 1]+raw[:, 2]).max())

    def test_pairs_and_summary(self):
        from examples.mos_cvae import anchor_gm as study
        import csv
        with TemporaryDirectory() as tmp:
            for model in "BD":
                for task in study.TASKS:
                    exp.fit(tmp, "smoke", task, model, 21)
            dest = study.report(tmp, "smoke", [21], plots=False)
            with (dest/"pairs.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual({r["draw"] for r in rows}, {"original", "fresh"})
            with (dest/"matched.csv").open() as f:
                example = list(csv.DictReader(f))
            for row in example:
                if row["task"] == "V":
                    self.assertLess(abs(float(row["predicted_gap_A"])), 1e-15)
            with (dest/"summary.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
