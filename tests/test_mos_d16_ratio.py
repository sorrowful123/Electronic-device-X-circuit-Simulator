"""Terminal order, loss semantics and paired D16 runs."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")

import numpy as np
import torch
from examples.mos_cvae import d16_ratio as exp, model, train


class RatioTest(unittest.TestCase):
    def test_near_threshold_polarity_and_counts(self):
        from examples.mos_cvae.d16_ratio_report import local_curves
        v = np.zeros((2, 12, 4))
        v[:, 3:6, 0] = [[0., 1., 2.], [0., -1., -2.]]
        v[:, 3:6, 1] = np.array([[.7], [-.7]])
        g = np.ones((2, 12, 25))*1.e-6
        a = dict(group=np.array([0, 4]), v=v, ref=g, **{m: g.copy() for m in exp.ARMS})
        a["ratio"][1, 4, 6] *= -3
        rows = list(local_curves([a, a]))
        r = next(row for row in rows if row["model"] == "ratio" and row["polarity"] == "P"
                 and row["abs_VGS"] == 1.)
        self.assertEqual((r["negative"], r["points"], r["median_uS"]), (2, 2, -3.))

    def test_all_sweeps_per_polarity(self):
        from examples.mos_cvae.d16_ratio_report import metrics
        ref = np.ones((2, 4, 25))*1.e-6
        pred = ref.copy()
        pred[0, :, 5:9] *= [2, 3, 4, 5]
        pred[1, 3, 6] = -2.e-6
        pred[0, :, 1:5] *= 1.1
        pred[1, :, 9:] *= .8
        n, p, both = metrics(np.array([1, -1]), ref, pred)
        self.assertEqual(n["polarity"], "N")
        for k, value in zip(("gm_uS", "gds_uS", "gmb_uS", "source_uS", "Q_rel"),
                            (1., 2., 3., 4., .1)):
            self.assertAlmostEqual(n[k], value)
        self.assertAlmostEqual(p["C_rel"], .2)
        self.assertEqual((n["negative"], p["negative"], both["points"]), (0, 1, 8))
        self.assertAlmostEqual(both["gds_uS"], np.sqrt(25/8))

    def test_derivative_columns_and_mixed_gradient(self):
        # Physical pin order is G, D, B, S. The requested ratio is gm:gmb:gds.
        e = torch.tensor([[[1., 2., 3., 9.]]], dtype=torch.double, requires_grad=True)
        s = torch.ones(4, dtype=torch.double)
        self.assertEqual(model.conductance_loss(e, s).item(), (1+4+9+81)/4)
        y = model.conductance_loss(e, s, exp.weights("ratio", s))
        self.assertEqual(y.item(), 8+25*4+9)
        y.backward()
        torch.testing.assert_close(e.grad, e.new_tensor([[[16., 100., 6., 0.]]]))

    def test_equal_voltage_rms(self):
        s = torch.tensor([2., 5., 3., 7.], dtype=torch.double)
        w = exp.weights("rms", s)
        torch.testing.assert_close(w, s.new_tensor([4., 25., 9.]))
        e = s.new_tensor([[[2., 5., 6., 7.]]])
        self.assertAlmostEqual(model.conductance_loss(e, s, w).item(), 4+25+36)
        with self.assertRaises(ValueError):
            exp.weights("unknown", s)

    def test_fixed_ratio_at_unit_total_weight(self):
        s = torch.ones(4, dtype=torch.double)
        unit = exp.weights("unit", s)
        torch.testing.assert_close(unit*34., exp.weights("ratio", s))
        self.assertAlmostEqual(model.conductance_loss(s[None, None], s, unit).item(), 1.)

    def test_weighted_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = exp.preset("smoke", 17)
            exp.old.batch.prepare(root, cfg, progress=lambda _: None)
            for sign in (1, -1):
                history = exp.fit_one(root, root, cfg, "ratio", sign)
                self.assertEqual(history, exp.fit_one(root, root, cfg, "ratio", sign))
                checkpoint = exp.path(root, "ratio", sign)/"final.pt"
                net, scales = train.load_model(checkpoint)
                self.assertEqual(net.decoder.polarity, sign)
                self.assertEqual(scales["g_weights"].tolist(), [8., 25., 1.])
                self.assertEqual(history[-1]["phase"], "final")
                for r in history:
                    for key in ("train_", "val_"):
                        g = 8*r[key+"gm"] + r[key+"gmb"] + 25*r[key+"gds"]
                        self.assertAlmostEqual(r[key+"conductance"], g)
            exp.load(root, cfg, "ratio")
