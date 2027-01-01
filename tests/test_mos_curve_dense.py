"""Paired comparisons on the frozen two-curve encoder."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")

import torch
from examples.mos_cvae import curve_dense as dense, curve_vae as cv, curve_gds as gd


class DenseTest(unittest.TestCase):
    def test_split_sampling(self):
        train = dense.biases("full", "train", 0)
        self.assertEqual(train.shape, (4096, 2))
        self.assertTrue(((train > 0.) & (train < 3.3)).all())
        np.testing.assert_array_equal(train, dense.biases("full", "train", 0))
        other = dense.biases("full", "train", 1)
        self.assertFalse(np.array_equal(train, other))
        test = dense.biases("full", "test", 0)
        self.assertEqual(len(test), 512)
        self.assertFalse(set(map(tuple, train)) & set(map(tuple, test)))

    def test_labels_match_device_and_ad(self):
        row = dense.teacher(("smoke", "train", 0))
        dev = cv.device("smoke", "train", 0)
        np.testing.assert_array_equal(row[:, :2], dense.biases("smoke", "train", 0))
        for vg, vd, i, gm, gds in row[:3]:
            def current(g, d):
                return dev.evaluate(float(g), float(d), 0., 0.).currents[1]
            h = 1.e-5
            self.assertAlmostEqual(i, current(vg, vd), delta=1.e-16)
            self.assertAlmostEqual(gds, (current(vg, vd+h)-current(vg, vd-h))/(2*h), delta=1.e-10)
            self.assertAlmostEqual(gm, (current(vg+h, vd)-current(vg-h, vd))/(2*h), delta=1.e-10)

    def test_mono_penalizes_negative_derivatives_only_and_backpropagates(self):
        class LinearLog(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.slope = torch.nn.Parameter(torch.tensor(-1., dtype=torch.double))

            def log_g(self, v, z):
                return self.slope*v[:, 1] + z[:, 0]

        ann = LinearLog()
        v = torch.tensor([[0., .1], [0., 1.]], dtype=torch.double)
        z = torch.zeros(2, 3, dtype=torch.double, requires_grad=True)
        target = torch.zeros(2, dtype=torch.double)
        args = (ann, v, z, target, target, .5, True)
        diff = gd.objective(*args, mono=25.)-gd.objective(*args)
        g = 10.**ann.slope*(1.+np.log(10)*ann.slope)
        expected = 25.*(g/.5).square()/2
        torch.testing.assert_close(diff, expected)
        torch.testing.assert_close(torch.autograd.grad(diff, ann.slope),
                                   torch.autograd.grad(expected, ann.slope))
        self.assertIsNone(z.grad)

    def test_baseline_is_identical_and_all_use_original_scale(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            raw = cv.generate(root, "smoke")
            slopes = gd.labels(root, "smoke", raw)
            random = dense.samples(root, "smoke")
            cv.fit(root, "smoke", 21, raw)
            path = gd.fit(root, "smoke", 21, raw, slopes, shifted=True)
            old = torch.load(path, weights_only=True)
            dense.train(root, "smoke", 21, raw, slopes, random["train"])
            for arm in dense.ARMS:
                ck = dense.load(root, "smoke", 21, arm)
                self.assertEqual(ck["scale_S"], old["gds_scale"]["eight"])
                self.assertEqual(ck["points"], 648+(16 if arm in ("dense", "both") else 0))
                self.assertEqual(ck["mono"], 25. if arm in ("mono", "both") else 0.)
                if arm == "base":
                    torch.testing.assert_close(ck["state"], old["models"]["eight"], rtol=0, atol=0)
                    self.assertEqual(ck["history"], [r for r in old["history"] if r["stage"] == "eight"])

    def test_metrics_separate_sign_and_size(self):
        from examples.mos_cvae.curve_dense_report import metrics, aggregate
        ref = np.ones((2, 2, 3))
        pred = ref.copy()
        pred[..., 2] = [[-2.e-6, -.5e-6], [-1.e-12, 0.]]
        result = metrics(pred, ref)
        self.assertEqual(result["negative"], 2)
        self.assertEqual(result["below_minus_1uS"], 1)
        self.assertEqual(result["count"], 4)
        self.assertAlmostEqual(result["negative_rms_uS"], np.sqrt((4.+.25+1.e-12)/4))
        self.assertAlmostEqual(result["min_uS"], -2.)
        rows = [dict(result, seed=s, arm="base", sweep="probe") for s in (1, 2, 3)]
        rows[1]["gds_uS"] *= 4
        stats = aggregate(rows)[0]
        self.assertEqual(stats["count"], 12)
        self.assertEqual(stats["negative"], 6)
        self.assertEqual(stats["gds_uS"], result["gds_uS"])
        self.assertEqual(stats["negative_rms_uS"], result["negative_rms_uS"])
        with self.assertRaises(ArithmeticError):
            metrics(pred*np.nan, ref)

    def test_training_signs_use_the_eight_lines_and_frozen_codes(self):
        from examples.mos_cvae.curve_dense_report import training_signs
        code = torch.tensor([[0., 0., 0.], [2., 0., 0.]], dtype=torch.double)

        def linear(v, z):
            return (z[..., 0]-1.)*v[..., 1]*1.e-6

        diag = training_signs(linear, code)
        self.assertEqual(diag["train8_count"], 1296)
        self.assertEqual(diag["train8_negative"], 648)
        self.assertAlmostEqual(diag["train8_negative_rms_uS"], np.sqrt(.5))
