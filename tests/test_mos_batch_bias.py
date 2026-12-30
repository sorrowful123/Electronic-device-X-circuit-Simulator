"""Regression checks on the actual shuffled mini-batches seen by the CVAE."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import batch_bias as exp, data, depth, model, observation, same_bias, train


def synthetic(n, sign):
    v = torch.tensor(data.OBS, dtype=torch.float64).repeat(n, 2, 1)
    v[:, :, 3] = 0.
    v[:, :, 2] *= -1.
    y = torch.zeros(n, 32, 8, dtype=v.dtype)
    y[:, :, 1] = sign * (torch.arange(n)[:, None]*100 + torch.arange(32) + 1)*1e-8
    return dict(c=torch.stack((torch.arange(n)/n, torch.zeros(n)), 1).double(),
                group=torch.arange(n) % 4, v=v*sign, y=y,
                temp=torch.full((n, 32, 1), data.T0, dtype=v.dtype),
                j=torch.zeros(n, 32, 8, 4, dtype=v.dtype))


class BatchBiasTests(unittest.TestCase):
    def test_one_bias_after_shuffle_and_individual_targets(self):
        # Inspect the real loss calls, including a short last batch.
        for arm, sign in (("B", 1), ("E", -1)):
            cfg = depth._config(depth.preset("pilot", 17), sign)
            self.assertEqual(cfg.batch, 16)
            n, seed = 93, cfg.train_seed
            batch = synthetic(n, sign)
            scales = dict(model.fit_scales(batch), protocol=arm)
            net = observation.initial(arm, sign, seed)
            opt = torch.optim.Adam(net.parameters(), lr=0.)
            samples = exp.shared_queries(batch, scales, seed, size=16, same=True)
            self.assertEqual(set(samples), {"x", "c", "v", "temp", "y", "j"})
            with patch.object(train, "losses", wraps=train.losses) as calls:
                train.epoch(net, samples, scales, cfg, cfg.beta, seed, opt)
            self.assertEqual(calls.call_count, 6)
            seen, used = [], []
            for call in calls.call_args_list:
                b = call.args[1]
                ids = (b["c"][:, 0]*n).round().long()
                seen.extend(ids.tolist())
                self.assertEqual(torch.unique(b["x"][:, 1:], dim=0).size(0), 1)
                self.assertEqual(torch.unique(b["x"][:, 0]).numel(), len(ids))
                j = int(torch.where((batch["v"][0, :16] == b["v"][0, 0]).all(-1))[0].item())
                used.append(j)
                torch.testing.assert_close(b["x"], model.observations(batch, scales, j)[ids])
                for key in ("y", "j", "v", "temp"):
                    torch.testing.assert_close(b[key][:, 0], batch[key][ids, j])
            self.assertEqual(sorted(seen), list(range(n)))
            self.assertGreater(len(set(used)), 1)

    def test_broad_queries_unchanged_and_reproducible(self):
        batch = synthetic(96, 1)
        scales = dict(model.fit_scales(batch), protocol="E")
        for seed in (17, 18):
            control = observation.queries(batch, scales, seed)
            result = exp.shared_queries(batch, scales, seed, size=16, same=False)
            torch.testing.assert_close(result, exp.shared_queries(batch, scales, seed, size=16, same=False))
            for k in ("v", "temp", "c", "y", "j"):
                torch.testing.assert_close(result[k], control[k], atol=0., rtol=0.)
            self.assertFalse(torch.equal(result["x"], control["x"]))
            same = exp.shared_queries(batch, scales, seed, size=16, same=True)
            torch.testing.assert_close(same["x"], result["x"], atol=0., rtol=0.)
        cfg = depth.preset("pilot")
        self.assertNotIn(exp.test_seed(cfg), (cfg.seed, same_bias.test_seed(cfg),
                                             observation.test_seed(cfg)))

    def test_linear_probe_uses_train_reference_and_exact_noise_variance(self):
        x = np.array([[-1.], [1.]])
        y = 3.+2*x
        held = np.array([[2.], [4.]])
        target = 3.+2*held
        zero = np.zeros_like(x)
        # A constant code has no predictive power. A noiseless affine code does.
        np.testing.assert_allclose(exp.probe(zero, zero, y, held, zero, target), 0.)
        np.testing.assert_allclose(exp.probe(x, zero, y, held, zero, target), 1.)
        # Noise variance 1 halves the optimal slope. SSE=(2²+4²)+2*1.
        one = np.ones_like(x)
        np.testing.assert_allclose(exp.probe(x, one, y, held, one, target), 1.-22./80.)

    def test_smoke_and_resume(self):
        cfg = depth.preset("smoke")
        with TemporaryDirectory() as folder:
            root = Path(folder)/"data"
            out = Path(folder)/"s17"
            exp.prepare(root, cfg, progress=lambda _: None)
            exp.fit(root, out, cfg)
            path = out/"E_batchn"/"final.pt"
            old = path.stat().st_mtime_ns
            exp.fit_one(root, out, cfg, "E_batch", 1)
            self.assertEqual(old, path.stat().st_mtime_ns)
            with self.assertRaises(ValueError):
                exp.load(out, depth.preset("smoke", 18))
            rows = exp.measure(root, out, cfg, points=3)
            self.assertEqual([row["model"] for row in rows], list(exp.ARMS))
            from examples.mos_cvae import batch_bias_plots, report
            with self.assertRaises(ValueError):
                batch_bias_plots.export([out, out], out/"report")
            summary = batch_bias_plots.export([out], out/"report")
            self.assertEqual(len(summary), 8)
            for row in summary:
                self.assertEqual(row["dc_points"], 3)
                self.assertAlmostEqual(row["input_ID"], 1., places=6)
            self.assertEqual(len(report.read_rows(out, "first_batch.csv")), 32)
            self.assertGreater((out/"report"/"report.pdf").stat().st_size, 1024)
