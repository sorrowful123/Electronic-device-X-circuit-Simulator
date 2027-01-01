"""Round 31. Keep the original current head and pair sampling across network sizes."""
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import curve_gds as gd, curve_vae as cv, small_ann as ann


class SmallAnnTests(unittest.TestCase):
    def test_original_state_and_first_batch(self):
        old = gd.initial(10021, "cpu", True)
        expected = torch.randint(648, (256,))
        for arm in ann.ARMS:
            net = ann.initial("device", arm, 21, "cpu")
            torch.testing.assert_close(torch.randint(648, (256,)), expected)
            if arm == "30x2":
                torch.testing.assert_close(net.state_dict(), old.state_dict(), rtol=0, atol=0)
                v = torch.tensor([[.5, .7], [1.2, 1.8]], dtype=torch.float64)
                z = v.new_ones((2, 3))
                torch.testing.assert_close(cv.response(net, v, z), cv.response(old, v, z), rtol=0, atol=0)

    def test_geometry_has_no_latent_and_differentiates_current(self):
        c = torch.from_numpy(ann.conditions(((10., .55), (20., 1.))))
        torch.testing.assert_close(c, torch.tensor([[0., 0.], [1., 1.]], dtype=torch.float64))
        v = c.new_tensor([[1.6, 0.], [2.1, 1.8]])
        for arm, count in zip(ann.ARMS, (1111, 4021, 3901, 15001), strict=True):
            net = ann.initial("size", arm, 21, "cpu")
            self.assertEqual(sum(t.numel() for t in net.parameters()), count)
            self.assertEqual(net.ann[0].in_features, 4)
            result = cv.response(net, v, c)
            self.assertEqual(result[0, 0].item(), 0.)
            torch.testing.assert_close(result[0, 2], 10.**net.log_g(v, c)[0])

    def test_held_out_axes(self):
        self.assertEqual(len(set(ann.SIZES)), 29)
        self.assertEqual(len(set(ann.TRAIN)), 9)
        for size in ann.SIZES[9:]:
            self.assertNotIn(size, ann.TRAIN)
        pts = ann.grids("full")
        self.assertEqual(len(pts["train"]), 648)
        self.assertEqual(len(pts["random"]), 1024)
        for i, a in enumerate(pts.values()):
            for b in list(pts.values())[i+1:]:
                self.assertTrue(set(map(tuple, a)).isdisjoint(map(tuple, b)))

    def test_resume_and_reject_mismatched_network(self):
        with TemporaryDirectory() as root:
            data = ann.size_data(root, "smoke", 1)
            path = ann.fit(root, "smoke", "size", "30x2", 21, data)
            stamp = path.stat().st_mtime_ns
            ann.fit(root, "smoke", "size", "30x2", 21, data)
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            ann.checkpoint(root, "smoke", "size", "60x2", 21).write_bytes(path.read_bytes())
            with self.assertRaises(ValueError):
                ann.restore(root, "smoke", "size", "60x2", 21)

    def test_splits_separate_size_and_bias(self):
        from examples.mos_cvae import small_ann_report as report
        groups = report.size_groups()
        self.assertEqual([len(groups[k]) for k in ("seen", "new_w", "new_l", "new_both", "fresh")],
                         [9, 6, 6, 4, 4])
        self.assertEqual(sorted(groups["unseen"]), list(range(9, 29)))
        self.assertEqual(set(groups["seen"]) & set(groups["unseen"]), set())

    def test_same_grid_cross_check_does_not_train_on_new_sizes(self):
        from examples.mos_cvae import small_ann_report as report
        from unittest.mock import patch
        train = np.ones((9, 648, 3))
        held = np.zeros((20, 648, 3))
        with patch.object(ann, "size_split", return_value=held) as sample:
            _, _, tests = report._test(".", "full", "size",
                                       dict(train=train, probe=None, random=None), 21)
        self.assertEqual(sample.call_args.args[3], ann.SIZES[9:])
        grid, ref = tests["grid8"]
        np.testing.assert_array_equal(grid, ann.grids("full")["train"])
        np.testing.assert_array_equal(ref[:9], train)
        np.testing.assert_array_equal(ref[9:], held)

    def test_end_to_end(self):
        import csv
        with TemporaryDirectory() as root:
            folder = ann.run(root, "smoke", [21], workers=1)
            with (folder/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            for group, count in (("device", 2), ("seen", 9), ("unseen", 20)):
                sub = [r for r in rows if r["group"] == group and r["sweep"] == "probe"]
                self.assertEqual({r["arm"] for r in sub}, set(ann.ARMS))
                self.assertTrue(all(int(r["count"]) == 268*count for r in sub))
                name, points = ("extra6", 486) if group == "device" else ("grid8", 648)
                extra = [r for r in rows if r["group"] == group and r["sweep"] == name]
                self.assertEqual(len(extra), 4)
                self.assertTrue(all(int(r["count"]) == points*count for r in extra))
            with np.load(folder/"signals.npz") as f:
                self.assertEqual(f["device_30x2_21"].shape, (2, 268, 3))
                self.assertEqual(f["size_60x5_21"].shape, (29, 268, 3))
            self.assertTrue((folder/"Small31.pdf").stat().st_size > 5000)
            self.assertTrue((folder/"seeds.png").stat().st_size > 5000)
            path = ann.checkpoint(root, "smoke", "device", "30x2", 21)
            stamp = path.stat().st_mtime_ns
            ann.run(root, "smoke", [21], evaluate_only=True)
            self.assertEqual(path.stat().st_mtime_ns, stamp)
