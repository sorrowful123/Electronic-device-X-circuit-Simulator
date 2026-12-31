"""Regression checks for the longer one-device curriculum."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import depth, device_batch as batch


class EpochTests(unittest.TestCase):
    def test_double_every_phase_without_changing_original(self):
        for sign in (1, -1):
            cfg = batch.preset("pilot", 19)
            old = batch.spec(cfg, "device16", sign)
            new = batch.spec(cfg, batch.LONG, sign)
            for s, lengths in ((old, (60, 10, 30)), (new, (120, 20, 60))):
                c = s["config"]
                self.assertEqual((c["epochs"], c["tune"], s["extension"]), lengths)
                self.assertEqual((c["batch"], s["budget"]), (16, 16))
            self.assertNotIn(batch.LONG, batch.ARMS)
            self.assertEqual(depth.EXTRA["pilot"], 30)
            self.assertEqual(batch.spec(cfg, "device16", sign), old)
            run = depth._config(cfg, sign)
            plan = batch._training_plan(run, batch.LONG, 96, 48)
            self.assertEqual(plan.shape, (1200, 16, 18))
            np.testing.assert_array_equal(plan[:600], batch.schedule(run, 96, 48, single=True))
            self.assertFalse(np.array_equal(plan[:600], plan[600:]))
            self.assertTrue(np.all(np.ptp(plan[:, :, 0], axis=1) == 0))
            self.assertTrue(np.all(np.diff(np.sort(plan[:, :, 1], axis=1), axis=1) > 0))
            self.assertTrue(np.all((plan[:, :, 2:] >= 16) & (plan[:, :, 2:] < 64)))

    def test_sweep_aggregation_keeps_each_drain_separate(self):
        from examples.mos_cvae import d16_epochs as exp
        target = np.ones((16, 20, 4))
        estimate = target.copy()
        estimate[:, :5, 2] = -.5
        estimate[:, 5:10, 2] = 1.1
        estimate[:, -5:, 2] = 3.
        g = np.repeat(np.arange(8), 2)
        rows = exp.score(g, target, estimate)
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["negative"] for r in rows], [80, 0, 0, 0, 0])
        np.testing.assert_allclose([r["gds"] for r in rows[:4]], [1.5, .1, 0., 2.])
        self.assertAlmostEqual(rows[-1]["gds"], 1.05)
        self.assertEqual(rows[0]["ID"], 0.)

    def test_smoke_training_resume_and_evaluation(self):
        from examples.mos_cvae import d16_epochs as exp
        cfg = batch.preset("smoke")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"s17"
            exp.prepare(root, cfg, progress=lambda _: None)
            exp.fit(root, folder, cfg)
            model = folder/(batch.LONG+"n")
            before = (model/"final.pt").stat().st_mtime_ns
            history = batch.fit_one(root, folder, cfg, batch.LONG, 1)
            self.assertEqual(before, (model/"final.pt").stat().st_mtime_ns)
            self.assertEqual(len(history), 32)
            for phase, count in zip(exp.PHASES, (28, 2, 2)):
                last = torch.load(model/(phase+"-resume.pt"), weights_only=True)
                self.assertEqual(last["schedule"]["T_max"], count)
                self.assertEqual(last["epoch"], count)
            with self.assertRaises(ValueError):
                exp.load(folder, batch.preset("smoke", 18))
            exp.measure(root, folder, cfg)
            from examples.mos_cvae.d16_epoch_plots import export
            with self.assertRaises(ValueError):
                export([folder, folder], root/"invalid")
            report = root/"report"
            result = export([folder], report)
            self.assertEqual(len(result), 30)
            self.assertTrue(all(np.isfinite(row["gm"]) for row in result))
            self.assertTrue((report/"report.pdf").is_file())

            # Reuse the trained control. A different loss must not resume it.
            from examples.mos_cvae import d16_weight as weights
            weights.prepare(root, cfg, progress=lambda _: None)
            weights.fit(root, folder, cfg)
            self.assertEqual(before, (model/"final.pt").stat().st_mtime_ns)
            new = folder/"wg1"/(batch.LONG+"n")
            self.assertTrue((new/"final.pt").exists())
            with self.assertRaises(ValueError):
                batch.fit_one(root, folder/"wg1", cfg, batch.LONG, 1)

            # The first batch has identical predictions before the first update.
            # Only the conductance coefficient should change its objective.
            from examples.mos_cvae.report import read_rows
            base, high = (read_rows(d, "history.csv")[0] for d in (model, new))
            self.assertEqual(base["train_conductance"], high["train_conductance"])
            gain = .75 * float(base["train_conductance"])
            self.assertGreater(gain, 0.)
            self.assertAlmostEqual(float(high["train_loss"])-float(base["train_loss"]), gain)
            weights.measure(root, folder, cfg)
            summary = weights.export([folder], root/"wg-report")
            self.assertEqual(len(summary), 30)
            self.assertEqual({r["model"] for r in summary}, {"wg025", "wg1"})
            self.assertEqual({r["draw"] for r in summary}, {"original", "fresh", "unseen"})
            with np.load(folder/"original.npz") as old, np.load(folder/"wg1"/"original.npz") as pair:
                np.testing.assert_array_equal(old[batch.LONG], pair["wg025"])
                self.assertFalse(np.array_equal(pair["wg025"], pair["wg1"]))
            self.assertTrue((root/"wg-report"/"report.pdf").is_file())
