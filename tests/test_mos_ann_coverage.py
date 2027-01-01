"""Nominal decoder coverage. No validation or sweep rows may leak into training."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import single_device as single


class CoverageTests(unittest.TestCase):
    def setUp(self):
        from examples.mos_cvae import ann_coverage
        self.exp = ann_coverage

    def test_same_card_disjoint_holdouts_and_nested_random_design(self):
        e = self.exp
        sets = e.points("pilot")
        np.testing.assert_array_equal(sets["sparse"], sets["random"][:48])
        held = set()
        for name in ("val", "test", "plane", "sweeps"):
            rows = set(map(tuple, np.round(sets[name], 10)))
            if name != "sweeps":
                self.assertFalse(held & rows)
            held |= rows
        for name in e.ARMS:
            points = sets[name]
            self.assertEqual(len(np.unique(points, axis=0)), 48 if name == "sparse" else 4096)
            self.assertTrue((points[:, 3] == 300.15).all())
            self.assertTrue(((points[:, :3] >= 0) & (points[:, :3] <= 3.3)).all())
            self.assertFalse(held.intersection(map(tuple, np.round(points, 10))))
        self.assertEqual([len(np.unique(col)) for col in sets["grid"][:, :3].T], [16]*3)
        self.assertTrue(np.any(np.all(np.isclose(sets["sweeps"], [1.375, .7, .5, 300.15]), axis=1)))

    def test_every_label_gets_equal_exposure_without_duplicate_batch_rows(self):
        e = self.exp
        for size in (48, 4096):
            rows = e.schedule(size, 384, 21)
            self.assertEqual(rows.shape, (384, 32))
            self.assertTrue((np.diff(np.sort(rows), axis=1) > 0).all())
            self.assertEqual(np.ptp(np.bincount(rows.ravel(), minlength=size)), 0)
            np.testing.assert_array_equal(e.schedule(size, 384, 21), rows)
        # An incomplete pass would silently reduce the optimizer budget.
        for size in (48, 4096):
            with self.assertRaises(ValueError):
                e.schedule(size, 385, 21)

    def test_paired_training_checks_validation_minimum_and_reloads(self):
        e = self.exp
        with TemporaryDirectory() as folder:
            root = Path(folder)
            e.prepare(root, "smoke")
            val = e.read(root, "smoke", "val")
            sparse = e.read(root, "smoke", "sparse")
            self.assertEqual(sparse["a"].tolist(), [[0., 0.]])
            for arm in e.ARMS:
                path = e.fit(root, "smoke", arm, 21)
                net, scales, history = single.restore(path)
                self.assertIsNone(net.encoder)
                self.assertEqual(net.task, "M")
                for key, target in single.scales(sparse).items():
                    torch.testing.assert_close(scales[key], target)
                self.assertGreater(len(history), 1)
                self.assertAlmostEqual(float(sum(single.loss(net, val, scales).values()).detach()),
                                       min(h["val"] for h in history))
                time = path.stat().st_mtime_ns
                e.fit(root, "smoke", arm, 21)
                self.assertEqual(path.stat().st_mtime_ns, time)


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        from examples.mos_cvae import ann_coverage_report
        self.report = ann_coverage_report

    def test_scores_use_reference_peak_and_signed_drain_column(self):
        true = np.ones((2, 25))*1e-6
        true[:, 0] = [0., 4e-6]
        pred = true.copy()
        pred[:, 0] += 1e-6
        pred[:, 6] = [-2e-6, 5e-6]
        m = self.report.scores(true, pred)
        self.assertAlmostEqual(m["id_pct"], 25.)
        self.assertAlmostEqual(m["gm_uS"], 0.)
        self.assertAlmostEqual(m["gds_uS"], 12.5**.5)
        self.assertEqual(m["negative"], 1)
        self.assertEqual(m["below_minus_1uS"], 1)
        pred[0, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            self.report.scores(true, pred)

    def test_smoke_has_independent_sweeps_and_checks_all_terminals(self):
        import csv
        from examples.mos_cvae import ann_coverage as exp
        with TemporaryDirectory() as folder:
            exp.run(folder, "smoke", [21])
            dest = self.report.evaluate(folder, "smoke", [21])
            with (dest/"metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            for arm in exp.ARMS:
                counts = {r["split"]: int(r["points"]) for r in rows if r["arm"] == arm}
                self.assertEqual(counts["test"], 32)
                self.assertEqual(counts["plane"], 25)
                self.assertEqual(counts["mid"], 13)
            with (dest/"checks.csv").open() as f:
                checks = list(csv.DictReader(f))
            self.assertEqual(len(checks), 4)
            for row in checks:
                self.assertLess(float(row["fd_S"]), 1e-9)
                self.assertLess(float(row["fd_F"]), 1e-21)
                self.assertLess(float(row["sum_Q_C"]), 1e-26)
                self.assertEqual(float(row["zero_A"]), 0.)
            with np.load(dest/"signals.npz") as signals:
                self.assertEqual(signals["sweeps_ref"].shape, (52, 25))
                self.assertEqual(signals["plane_sobol_21"].shape, (25, 25))


class FigureTests(unittest.TestCase):
    def test_summary_uses_seed_median_and_pools_negative_point_counts(self):
        from examples.mos_cvae import ann_coverage_plots as plots
        rows = [dict(arm="sobol", split="test", seed=str(i), points="10",
                     negative=str(i), below_minus_1uS="0", id_uA=str(v))
                for i, v in enumerate([17, 5, 1])]
        med = plots.summary(rows)[0]
        self.assertEqual(med["id_uA"], 5.)
        self.assertEqual(med["points"], 30)
        self.assertEqual(med["negative"], 3)

    def test_each_seed_retains_its_own_body_charge_and_small_gds_errors(self):
        from examples.mos_cvae import ann_coverage_report as report
        true = np.zeros((3, 25))
        true[:, 3] = [-1e-15, -2e-15, -3e-15]
        true[:, 6] = [1e-9, 6e-6, 1e-3]
        pred = true.copy()
        pred[:, 3] = 0.
        pred[:, 6] = [-2e-6, -2e-6, 0.]
        row = report.detail(true, pred)
        self.assertAlmostEqual(row["qb_pct"], 100.)
        self.assertAlmostEqual(row["median_abs_QB_fC"], 0.)
        self.assertAlmostEqual(row["ref_median_abs_QB_fC"], 2.)
        self.assertEqual(row["small"], 1)
        self.assertEqual(row["small_negative"], 1)
        self.assertAlmostEqual(row["small_gds_uS"], 8.)
