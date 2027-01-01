"""Generalization in two separate MOS dimensions, with fixed process and temperature."""
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import ann_geometry as geo, single_device as single


class GeometryTests(unittest.TestCase):
    def test_interpolation_and_bias_splits(self):
        self.assertEqual(len(geo.TRAIN), 9)
        self.assertEqual(len(set(geo.ALL)), 25)
        counts = [sum(geo.group(w, l) == name for w, l in geo.ALL)
                  for name in ("seen", "new_w", "new_l", "new_both")]
        self.assertEqual(counts, [9, 6, 6, 4])
        for w, length in geo.ALL:
            self.assertEqual((w, length) in geo.TRAIN, geo.group(w, length) == "seen")
            self.assertTrue(10 <= w <= 20 and .55 <= length <= 1.)
        pts = geo.points("pilot")
        keys = set()
        for name in ("train", "val", "test", "scan"):
            rows = set(map(tuple, pts[name]))
            self.assertTrue(keys.isdisjoint(rows))
            keys.update(rows)

    def test_log_geometry_not_aspect_ratio_only(self):
        two = [(12.5, .625), (15., .75)]
        c = geo.conditions(two)
        self.assertEqual(c.shape, (2, 2))
        self.assertTrue((c[0] != c[1]).all())
        np.testing.assert_allclose(np.exp(c)*[10., 1.], two)
        np.testing.assert_allclose(geo.conditions([(10., .55)])[0], geo.data.conditions(0)[1:])
        for bad in [(0., .55), (10., float("nan")), (10., -1.)]:
            with self.assertRaises(ValueError):
                geo.conditions([bad])

    def test_geometry_labels_alignment_and_cache(self):
        with TemporaryDirectory() as root:
            geo.prepare(root, "smoke")
            train = geo.read(root, "smoke", "train")
            val = geo.read(root, "smoke", "val")
            test = geo.read(root, "smoke", "test")
            self.assertEqual(train["v"].shape[:2], (9, 64))
            self.assertTrue(torch.equal(train["c"], val["c"]))
            self.assertEqual(len(test["c"]), 25)
            np.testing.assert_array_equal(train["c"].numpy(), geo.conditions(geo.TRAIN))
            pts = geo.points("smoke")["test"][:4]
            for i, (w, length) in enumerate(geo.ALL):
                expected = geo.data.labels(geo.data.MOS("n", width=w*1e-6, length=length*1e-6), pts)
                for field in ("v", "temp", "y", "j"):
                    np.testing.assert_allclose(test[field][i, :4].numpy(), expected[field], rtol=1e-10, atol=1e-24)
            path = geo.directory(root, "smoke")/"train.npz"
            with np.load(path) as f:
                raw = dict(f)
            raw["c"][0] = raw["c"][1]
            np.savez(path, **raw)
            with self.assertRaises(ValueError):
                geo.read(root, "smoke", "train")

    def test_balanced_reproducible_batches(self):
        batches = geo.order("pilot", 21)
        self.assertEqual(batches.shape, (6144, 9, 16))
        np.testing.assert_array_equal(batches, geo.order("pilot", 21))
        self.assertFalse(np.array_equal(batches[:, 0], batches[:, 1]))
        for i in range(9):
            np.testing.assert_array_equal(np.bincount(batches[:, i].ravel()), np.full(4096, 24))

    def test_only_gds_is_reweighted_and_both_features_reach_network(self):
        net = single.build("D", "M", 21)
        self.assertIsNone(net.encoder)
        v = geo.points("smoke")["train"][:8]
        arrays = [geo._labels((w, l, v)) for w, l in geo.TRAIN[:2]]
        b = {k: torch.from_numpy(np.stack([r[k] for r in arrays])) for k in arrays[0]}
        b["c"] = torch.tensor(geo.conditions(geo.TRAIN[:2]), requires_grad=True)
        sc = geo.scales(b)
        base = single.loss(net, b, sc)
        loss = geo.objective(net, b, sc, 25, training=True)
        _, j = net.decoder.stamp(b["c"].new_zeros(2, 4), b["c"], b["v"], b["temp"])
        delta = ((j[..., 1, 1]-b["j"][..., 1, 1])/sc["g"][1]).square().mean()
        torch.testing.assert_close(loss, sum(base.values())+6*delta)
        torch.testing.assert_close(geo.objective(net, b, sc, 1), sum(base.values()))
        loss.backward()
        self.assertTrue(torch.isfinite(b["c"].grad).all())
        self.assertTrue((b["c"].grad.abs().sum(0) > 0).all())

    def test_paired_training_and_resume(self):
        with TemporaryDirectory() as root:
            geo.prepare(root, "smoke")
            val = geo.read(root, "smoke", "val")
            for w in geo.WEIGHTS:
                path = geo.fit(root, "smoke", w, 21)
                net, sc, hist = single.restore(path)
                self.assertEqual(len(hist), 2)
                self.assertAlmostEqual(geo.objective(net, val, sc, 1).item(), min(x["val"] for x in hist))
                self.assertEqual(geo.trace(net).shape, (67,))
                stamp = path.stat().st_mtime_ns
                geo.fit(root, "smoke", w, 21)
                self.assertEqual(stamp, path.stat().st_mtime_ns)
            ck = torch.load(path, weights_only=True)
            ck["gds_weight"] = 1
            torch.save(ck, path)
            with self.assertRaises(ValueError):
                geo.fit(root, "smoke", w, 21)

    def test_electrical_metrics_and_holdout_accounting(self):
        from examples.mos_cvae import ann_geometry_report as report
        grid = geo.points("smoke")["scan"]
        raw = geo._labels((10., .55, grid))
        target = report.ev.components(raw["y"], raw["j"])
        self.assertEqual(report.turn(target)["fall_uS"], 1.e6*(target[125, 6]-target[131, 6]))
        self.assertAlmostEqual(report.turn(target)["peak_V"], 2.9)
        rows = []
        for w in geo.WEIGHTS:
            for seed in (21, 22, 23):
                for width, length in geo.ALL:
                    rows.append(dict(weight=w, seed=seed, group=geo.group(width, length),
                                     **report.metrics(target, target)))
        summary = report.summary(rows)
        self.assertEqual(len(summary), 10)
        for row in summary:
            self.assertEqual(row["id_pct"], 0.)
            self.assertEqual(row["gds_uS"], 0.)
            if row["group"] == "unseen":
                self.assertEqual(row["sizes"], 16)
                self.assertEqual(row["count"], 16*3*len(target))
