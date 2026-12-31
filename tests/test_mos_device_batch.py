"""Does the optimizer see one device at sixteen distinct random biases?"""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import data, depth, device_batch as exp, model, observation, train


class DeviceBatchTests(unittest.TestCase):
    def test_same_records_and_budget(self):
        for profile in ("smoke", "pilot"):
            cfg = depth._config(exp.preset(profile, 17), -1)
            n = data.SIZES[profile][0]*4
            points = data.SIZES[profile][4]+24
            device = exp.schedule(cfg, n, points, single=True)
            mixed = exp.schedule(cfg, n, points, single=False)
            if profile == "pilot":
                self.assertEqual(device.shape, (600, 16, 18))
            np.testing.assert_array_equal(device, exp.schedule(cfg, n, points, single=True))
            for block in device:
                self.assertEqual(len(np.unique(block[:, 0])), 1)
                self.assertEqual(len(np.unique(block[:, 1])), 16)
                self.assertTrue((np.diff(np.sort(block[:, 2:], axis=1), axis=1) > 0).all())
            self.assertEqual(set(np.unique(device[:, :, 1])), set(range(48)))
            self.assertTrue(np.all((device[:, :, 2:] >= 16) & (device[:, :, 2:] < points+16)))
            self.assertLessEqual(np.ptp(np.bincount(device[:, 0, 0], minlength=n)), 1)
            self.assertTrue(all(len(set(b[:, 0])) == 16 for b in mixed))
            def records(array):
                return sorted(map(tuple, array.reshape(-1, 18)))
            self.assertEqual(records(device), records(mixed))

    def test_actual_optimizer_minibatches(self):
        # Use the voltage grid itself as an index. Encode row and point in y.
        cfg = depth._config(exp.preset("pilot", 17), 1)
        n, k = 96, 48
        def block(points):
            v = torch.zeros(n, points, 4, dtype=torch.float64)
            v[:, :, 0] = torch.arange(points) / 20.
            y = torch.zeros(n, points, 8, dtype=v.dtype)
            y[:, :, 1] = (torch.arange(n)[:, None]*100+torch.arange(points)+1)*1e-8
            return dict(c=torch.stack((torch.arange(n)/n, torch.zeros(n)), 1).double(),
                        group=torch.arange(n) % 4, v=v, y=y, temp=v[:, :, 3:]+data.T0,
                        j=torch.zeros(n, points, 8, 4, dtype=v.dtype))
        bank, original = block(k), block(64)
        scales = exp.calibration(original, bank)
        self.assertEqual(scales["mean"].shape, (4, 4*k))
        plan = exp.schedule(cfg, n, 48, single=True)
        net = observation.initial("E", 1, 17)
        opt = torch.optim.Adam(net.parameters(), lr=0.)
        for same in (True, False):
            samples = exp.epoch_rows(original, scales, 17, cfg=cfg, bank=bank, plan=plan, same=same)
            with patch.object(train, "losses", wraps=train.losses) as calls:
                train.epoch(net, samples, scales, cfg, cfg.beta, 17, opt)
            self.assertEqual(calls.call_count, 6)
            for expected, call in zip(plan, calls.call_args_list):
                b = call.args[1]
                self.assertEqual(set(b), {"v","c","temp","x","y","j"})
                ids = (b["c"][:, 0]*n).round().long()
                self.assertEqual(ids.unique().numel(), 1)
                self.assertEqual(b["x"][:, 1:].unique(dim=0).size(0), 16)
                np.testing.assert_array_equal(ids, expected[:, 0])
                anchors = torch.as_tensor(expected[:, 1])
                x = model.observations(train.subset(bank, ids), scales, anchors)
                torch.testing.assert_close(b["x"], x)
                indices = expected[:, 1:2] if same else expected[:, 2:]
                for key in ("v", "y", "temp", "j"):
                    torch.testing.assert_close(b[key], (bank if same else original)[key][ids[:, None], indices])

    def test_fix_query_vary_observation(self):
        from examples.mos_cvae.device_batch_plots import consistency
        truth = np.array([[1., 2., 4.], [1., 2., 8.]])
        z = np.array([[[1., -1.], [1., -1.]], [[1., 1.], [5., 5.]]])
        prediction = truth[:, None, :] + np.array([[0., 0.], [2., -2.]])[:, :, None]
        drift, spread = consistency(z, prediction, truth)
        np.testing.assert_allclose(drift, [0., 2.])
        np.testing.assert_allclose(spread, [0., .25])

    def test_smoke_end_to_end(self):
        from examples.mos_cvae import device_batch_plots as plots
        from examples.mos_cvae.report import read_rows
        cfg = exp.preset("smoke")
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            root, out = path/"data", path/"s17"
            exp.prepare(root, cfg, progress=lambda _: None)
            exp.fit(root, out, cfg)
            best = out/"device16n"/"final.pt"
            before = best.stat().st_mtime_ns
            exp.fit_one(root, out, cfg, "device16", 1)
            self.assertEqual(before, best.stat().st_mtime_ns)
            with self.assertRaises(ValueError):
                exp.load(out, exp.preset("smoke", 18))
            check = exp.measure(root, out, cfg, points=3)
            self.assertEqual([r["model"] for r in check], list(exp.ARMS))
            first = read_rows(out, "first_batch.csv")
            for kind in "np":
                rows = [r for r in first if r["kind"] == kind]
                self.assertEqual(len(rows), 16)
                self.assertEqual(len({r["uid"] for r in rows}), 1)
                self.assertEqual(len({r["anchor"] for r in rows}), 16)
            dest = path/"report"
            with self.assertRaises(ValueError):
                plots.export([out, out], dest)
            rows = plots.export([out], dest)
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(row["dc_points"], 3)
                self.assertTrue(np.isfinite(row["spread"]))
                self.assertTrue(np.isfinite(row["z_rms"]))
            self.assertTrue((dest/"report.pdf").is_file())
