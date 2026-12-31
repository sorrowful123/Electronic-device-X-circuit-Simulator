"""Paired loss on the drain derivative of the current, at frozen z."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")

import torch
from examples.mos_cvae import curve_gds as exp, curve_vae as cv


class GdsTest(unittest.TestCase):
    def test_teacher_order_and_units(self):
        i, g = exp.teacher_row(("smoke", "train", 0))
        self.assertEqual(g.shape, (648,))
        model = cv.device("smoke", "train", 0)
        v = np.vstack([cv.grid("obs"), cv.grid("extra")])
        for k in (0, 41, 150, 225, 622):
            vg, vd = map(float, v[k])
            def current(d):
                return model.evaluate(vg, d, 0., 0.).currents[1]
            self.assertAlmostEqual(i[k], current(vd), delta=1.e-16)
            fd = (current(vd+1.e-6)-current(vd-1.e-6))/2.e-6
            self.assertAlmostEqual(g[k], fd, delta=1.e-10)

    def test_loss_and_gradient(self):
        torch.manual_seed(53)
        net = cv.Current().double()
        v = torch.tensor([[.8, .05], [2., 3.3]], dtype=torch.float64)
        z = torch.rand(2, 3, dtype=v.dtype, requires_grad=True)
        target = net.log_g(v, z).detach()
        g = cv.response(net, v, z)[:, 2].detach()
        scale = torch.tensor(.003, dtype=v.dtype)
        label = g+scale
        loss = exp.objective(net, v, z, target, label, scale, True)
        self.assertAlmostEqual(float(loss.detach()), 25.)
        loss.backward()
        self.assertIsNone(z.grad)
        self.assertIsNone(v.grad)
        self.assertGreater(net.ann[-1].weight.grad.abs().sum(), 0.)
        with torch.no_grad():
            val = exp.objective(net, v, z, target+1., label, scale, False)
        self.assertAlmostEqual(val.item(), 26.005)
        self.assertFalse(val.requires_grad)

    def test_pair_and_scale(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = cv.generate(root, "smoke")
            path = cv.fit(root, "smoke", 21, raw)
            original = path.read_bytes()
            slopes = exp.labels(root, "smoke", raw)
            self.assertEqual(set(slopes), {"train", "val"})
            result = exp.fit(root, "smoke", 21, raw, slopes)
            self.assertNotEqual(path, result)
            self.assertEqual(path.read_bytes(), original)
            a = torch.load(path, weights_only=True)
            b = torch.load(result, weights_only=True)
            refit = exp.fit(root, "smoke", 21, raw, None)
            c = torch.load(refit, weights_only=True)
            self.assertEqual(c["gds_weight"], 0.)
            torch.testing.assert_close(a["models"], c["models"], rtol=0, atol=0)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(b["gds_weight"], 25.)
            for key in ("vae", "lo", "span", "center", "scale"):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            for arm, count in zip(cv.ARMS, (162, 648)):
                scale = np.sqrt(np.mean(slopes["train"][:, :count]**2))
                self.assertAlmostEqual(b["gds_scale"][arm], scale)
                self.assertFalse(torch.equal(a["models"][arm]["ann.0.weight"],
                                             b["models"][arm]["ann.0.weight"]))

    def test_output_initialization(self):
        torch.manual_seed(21)
        base = cv.Current().double()
        v = torch.tensor([[.8, .05], [2., 3.3]], dtype=torch.float64)
        z = torch.zeros(2, 3, dtype=v.dtype)
        net = exp.initial(21, "cpu", shifted=False)
        torch.testing.assert_close(base.state_dict(), net.state_dict(), atol=0., rtol=0.)
        small = exp.initial(21, "cpu", shifted=True)
        torch.testing.assert_close(cv.response(small, v, z), .001*cv.response(base, v, z))

    def test_negative_counts(self):
        from examples.mos_cvae.gds_report import aggregate
        rows = [dict(arm="two", sweep="probe", seed=s, gm_nrmse=0., id_nrmse=i,
                     variation_r2=.7, gds_rmse_S=.002, count=10, negative=i)
                for s, i in enumerate((1, 5, 2))]
        result = aggregate(rows, "two", "probe")
        self.assertEqual(result["id_nrmse"], 2)
        self.assertEqual(result["negative"], 8)
        self.assertEqual(result["count"], 30)

    def test_negative_rates_use_all_devices_and_seeds(self):
        from examples.mos_cvae.gds_report import negative_rates
        x = np.array([[[1., -2.], [-2., -3.]], [[0., -2.], [-1.e-12, 0.]]])
        np.testing.assert_allclose(negative_rates(x), [25., 75.])
