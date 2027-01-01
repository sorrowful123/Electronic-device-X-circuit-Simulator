"""Independent controls for activation depth, hidden width and drain supervision."""
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import ann_shape as shape, single_device as single


class CapacityTests(unittest.TestCase):
    def test_matched_parameter_counts_and_residual_blocks(self):
        for arm, width, depth, count in (("D", 128, 9, 134020), ("D_wide", 192, 9, 299332),
                                          ("D_deep", 128, 19, 299140)):
            net = single.build(arm, "M", 21)
            self.assertTrue(net.decoder.residual)
            self.assertEqual(net.decoder.widths, (width,)*depth)
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
            x = torch.tensor([-1., 0., 1.])
            for k in range(depth):
                torch.testing.assert_close(net.decoder._activate(k, x), x.tanh())

    def test_three_seed_protocol_with_two_capacity_controls(self):
        from examples.mos_cvae import ann_capacity as exp
        jobs = exp.jobs_for([21, 22, 23])
        self.assertEqual(len(jobs), 36)
        self.assertEqual(len(set(jobs)), 36)
        for name in ("base", "wide", "deep"):
            for case in ("P1", "F5"):
                self.assertIn((name, case, 21), jobs)
        for k, alpha in enumerate([.99, .95, .9, .99, .95, .9], 1):
            meta = exp.metadata("pilot", "base", f"F{k}", 22)
            self.assertEqual(meta["alpha"], alpha)
            self.assertEqual(meta["delta"], float(k > 3))
            self.assertTrue(meta["grouped"])
            self.assertEqual(meta["gds_weight"], 25)
        for seeds, cases, nets in [([], ["P1"], ["base"]), ([21, 21], ["F3"], ["wide"]),
                                    ([21], ["C"], ["base"]), ([21], ["P1"], ["D"])]:
            with self.assertRaises(ValueError):
                exp.jobs_for(seeds, cases, nets)

    def test_only_exact_baselines_load_round29(self):
        from examples.mos_cvae import ann_capacity as exp
        for case in ("P0", "P1"):
            self.assertEqual(exp.checkpoint("demo", "pilot", "base", case, 23),
                             shape.checkpoint("demo", "pilot", "tanh", case, 23))
        jobs = exp.jobs_for([21], ["P1", "F5"], ["base", "wide", "deep"])
        self.assertEqual(len({exp.checkpoint("demo", "pilot", *j) for j in jobs}), 6)

    def test_resume_and_restore_with_the_correct_geometry(self):
        from examples.mos_cvae import ann_capacity as exp
        with TemporaryDirectory() as root:
            jobs = exp.jobs_for([21], ["F5"], ["wide", "deep"])
            exp.train_all(root, "smoke", jobs, 1, "cpu")
            wide, deep = [exp.checkpoint(root, "smoke", *job) for job in jobs]
            net, sc, history = single.restore(deep)
            self.assertEqual(len(net.decoder.layers), 20)
            self.assertTrue(np.isfinite([row["val"] for row in history]).all())
            stamp = deep.stat().st_mtime_ns
            exp.fit(root, "smoke", *jobs[1])
            self.assertEqual(deep.stat().st_mtime_ns, stamp)
            wide.write_bytes(deep.read_bytes())
            with self.assertRaises(ValueError):
                exp.fit(root, "smoke", *jobs[0])

    def test_new_geometry_and_bias_holdout(self):
        from examples.mos_cvae import ann_capacity_report as report
        self.assertEqual(len(set(report.SIZES)), 37)
        old = np.array(report.SIZES[:33])
        for width, length in report.NEW:
            self.assertNotIn(width, old[:, 0])
            self.assertNotIn(length, old[:, 1])
            self.assertTrue(10 < width < 20 and .55 < length < 1.)
        training = set(map(tuple, shape.points("pilot")))
        new = report.probes("pilot")
        for name in ("volume", "near"):
            self.assertTrue(training.isdisjoint(map(tuple, new[name])))
            self.assertTrue(set(map(tuple, new[name])).isdisjoint(
                map(tuple, report.prev.probes("pilot")[name])))

    def test_paired_scores_do_not_mix_seeds_or_measurement_regions(self):
        from examples.mos_cvae import ann_capacity_report as report
        scores = []
        for seed, base, wide in [(21, 2., 1.), (22, 3., 4.), (23, 6., 6.)]:
            for name, value in (("B-P1", base), ("W-P1", wide)):
                scores.append(dict(group="new4", w_um=11.9, l_um=.56, seed=seed, model=name,
                                   split="volume", gds_uS=value, id_pct=1., small_gds_uS=""))
        rows = report.paired(scores[::-1])
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["wins"], rows[0]["ties"], rows[0]["pairs"]), (1, 1, 3))
        self.assertEqual(rows[0]["median_delta_uS"], 0.)

    def test_end_to_end_subgrid_and_timings(self):
        from examples.mos_cvae import ann_capacity as exp
        import csv
        with TemporaryDirectory() as root:
            dest = exp.run(root, "smoke", [21], ["F5"], ["base", "wide", "deep"])
            with (dest/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r["model"] for r in rows}, {"B-F5", "W-F5", "D-F5"})
            self.assertEqual({r["group"] for r in rows}, {"seen", "old16", "old4", "r29", "new4"})
            with (dest/"timing.csv").open() as f:
                samples = list(csv.DictReader(f))
            self.assertEqual({int(r["parameters"]) for r in samples}, {134020, 299332, 299140})
            self.assertEqual({int(r["points"]) for r in samples}, {1, 64})
            self.assertTrue(all(float(r["stamp_us"]) > 0 for r in samples))
            with (dest/"charge.csv").open() as f:
                charge = list(csv.DictReader(f))
            self.assertEqual([r["model"] for r in charge], ["B-F5", "W-F5", "D-F5"])
            self.assertTrue(all(float(r["mobile_min"]) < float(r["mobile_max"]) and
                                float(r["bulk_min"]) < float(r["bulk_max"]) for r in charge))
            net, _, _ = single.restore(exp.checkpoint(root, "smoke", "deep", "F5", 21))
            val = exp.geo.read(root, "smoke", "val")
            y, _ = net.decoder.stamp(val["c"].new_zeros(9, 4), val["c"], val["v"], val["temp"])
            q = val["y"][..., 4:]
            relative = ((y[..., 4:]-q).square().sum()/q.square().sum()).sqrt()
            self.assertAlmostEqual(float(charge[-1]["val_q_pct"]), 100*relative.item())
            self.assertTrue((dest/"Capacity30.pdf").stat().st_size > 5000)
            with np.load(dest/"scans.npz") as f:
                self.assertEqual(f["D-F5_s21"].shape, (37, 201, 25))
