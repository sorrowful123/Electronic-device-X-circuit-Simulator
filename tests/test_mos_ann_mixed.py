"""Fixed-budget sampling on the round 27 pure ANN."""
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import ann_geometry as geo, ann_mixed as mix


class MixedTests(unittest.TestCase):
    def test_bias_budget_and_disjoint_probes(self):
        self.assertEqual(len(set(mix.FRESH)-set(geo.ALL)), 4)
        for profile in ("smoke", "pilot"):
            old = geo.points(profile)
            train = mix.training_points(profile)
            n = len(old["train"])
            self.assertEqual(train.shape, (n, 4))
            self.assertEqual(len(np.unique(train, axis=0)), n)
            np.testing.assert_array_equal(train[:3*n//4], old["train"][:3*n//4])
            self.assertTrue((train[3*n//4:, 2] == 0.).all())
            self.assertTrue((train[:, 3] == geo.data.T0).all())
            self.assertTrue(((train[:, :3] >= 0.) & (train[:, :3] <= 3.3)).all())
            for name in ("val", "test", "scan"):
                self.assertTrue(set(map(tuple, train)).isdisjoint(map(tuple, old[name])))
            self.assertFalse(np.isin(train[:, 1], [.7, 1.8]).any())
            self.assertFalse((train[:, 0] == 2.5).any())
        g, d, b, _ = train.T
        region = (g >= 2.9) & (g <= 3.2) & (abs(d-1.8) <= .1) & (b <= .1)
        self.assertGreater(region.sum(), 10)

    def test_paired_data_scales_and_separate_checkpoints(self):
        with TemporaryDirectory() as root:
            profile = "smoke"
            mix.prepare_training(root, profile, 1)
            base = geo.read(root, profile, "train")
            hybrid = mix.read(root, profile, "train")
            for key in ("v", "temp", "y", "j"):
                torch.testing.assert_close(hybrid[key][:, :48], base[key][:, :48], atol=0., rtol=0.)
            torch.testing.assert_close(geo.scales(base), geo.scales(hybrid), atol=0., rtol=0.)
            for i, (w, l) in enumerate(geo.TRAIN):
                expected = geo._labels((w, l, mix.training_points(profile)[48:]))
                for key in ("v", "temp", "y", "j"):
                    np.testing.assert_allclose(hybrid[key][i, 48:].numpy(), expected[key],
                                               rtol=1e-10, atol=1e-24)
            p0 = geo.fit(root, profile, 1, 21)
            p1 = mix.fit(root, profile, 1, 21)
            self.assertNotEqual(p0, p1)
            saved = p1.stat().st_mtime_ns
            mix.fit(root, profile, 1, 21)
            self.assertEqual(saved, p1.stat().st_mtime_ns)
            self.assertNotEqual(geo.check(root, profile, 1, 21)["history"],
                                mix.check(root, profile, 1, 21)["history"])
            p1.write_bytes(p0.read_bytes())
            with self.assertRaises(ValueError):
                mix.fit(root, profile, 1, 21)

    def test_fresh_independent_bias_sets(self):
        sets = mix.probes("pilot")
        keys = set(map(tuple, mix.training_points("pilot")))
        for pts in geo.points("pilot").values():
            keys.update(map(tuple, pts))
        for name, n in (("volume", 4096), ("plane", 2048), ("near", 1024)):
            x = sets[name]
            self.assertEqual(x.shape, (n, 4))
            self.assertTrue(np.array_equal(x, mix.probes("pilot")[name]))
            self.assertEqual(len(set(map(tuple, x))), n)
            self.assertTrue(keys.isdisjoint(map(tuple, x)))
            keys.update(map(tuple, x))
        self.assertTrue((sets["plane"][:, 2] == 0).all())
        v = sets["near"][:, :3]
        self.assertTrue(((v >= [2.6, 1.6, 0.]) & (v <= [3.3, 2., .1])).all())

    def test_fixed_voltage_direction_and_pairing(self):
        from examples.mos_cvae import ann_mixed_report as report
        a = np.zeros((67, 25))
        a[[58, 64, 66], 6] = np.array([100., 60., 66.])*1e-6
        b = a.copy()
        b[66, 6] = 42.e-6
        b[58, 6] = 80.e-6
        self.assertEqual(report.bend(a, a)["matched"], 1)
        row = report.bend(a, b)
        self.assertEqual(row["matched"], 0)
        self.assertAlmostEqual(row["fall_error_uS"], 20.)
        self.assertAlmostEqual(row["rebound_uS"], -18.)
        self.assertAlmostEqual(row["tail_rmse_uS"], np.sqrt((20**2+24**2)/19))
        b[[58, 64, 66], 6] = [6e-6, 9e-6, 11e-6]
        self.assertEqual(report.bend(a, b)["matched"], 0)

    def test_pair_coverage_and_reductions(self):
        from examples.mos_cvae import ann_mixed_report as report
        rows = []
        for method, factor in (("random", 2.), ("mixed", 1.)):
            for seed, errors in enumerate(((1., 20.), (2., 6.), (9., 10.)), 1):
                for size, err in zip(mix.FRESH, errors):
                    rows.append(dict(sampling=method, weight=25, split="volume", seed=seed,
                                     **report.size_meta(size), points=10, below_minus_1uS=2,
                                     min_gds_uS=-4., **{k: err*factor for k in report.METRICS}))
        summary = report.summarize(rows)
        self.assertEqual([r["gds_uS"] for r in summary], [19., 9.5])
        self.assertEqual(summary[1]["negative_pct"], 20.)
        pair, = report.pairs(rows)
        self.assertEqual(pair["pairs"], 6)
        self.assertEqual(pair["gds_uS_wins"], 6)
        with self.assertRaises(ValueError):
            report.pairs(rows[:-1])
        with self.assertRaises(ValueError):
            report.pairs(rows+[rows[-1]])

    def test_bend_uses_pointwise_median(self):
        from examples.mos_cvae import ann_mixed_report as report
        sets = {("V1.1", 0, 0): np.zeros((len(report.SIZES), 201, 25))}
        for m in report.SAMPLERS:
            for weight in geo.WEIGHTS:
                for s, (hi, lo) in enumerate(((7., 5.), (5., 1.), (9., 2.)), 1):
                    a = np.zeros_like(sets["V1.1", 0, 0])
                    a[:, 125, 6], a[:, 131, 6] = hi*1.e-6, lo*1.e-6
                    sets[m, weight, s] = a
        _, curves, bends = report._tables(sets, (1, 2, 3))
        self.assertEqual(len(curves), len(report.SIZES)*67)
        med = [r for r in bends if r["seed"] == "median"]
        self.assertEqual(len(med), 4*len(report.SIZES))
        self.assertAlmostEqual(med[0]["fall_uS"], 5.)

    def test_adjacent_training_lines_use_only_added_rows(self):
        from examples.mos_cvae import ann_mixed_neighbors as local
        x = mix.training_points("pilot")
        for drain in local.DRAINS:
            indices = local.indices("pilot", drain)
            self.assertEqual(len(indices), 64)
            self.assertTrue((indices >= 3072).all())
            self.assertTrue((x[indices, 1] == drain).all())
            self.assertTrue((x[indices, 2] == 0.).all())
            self.assertTrue((np.diff(x[indices, 0]) > 0.).all())
            self.assertEqual((x[indices, 0] >= 2.4).sum(), 17)
        with self.assertRaises(ValueError):
            local.indices("pilot", 1.8)
