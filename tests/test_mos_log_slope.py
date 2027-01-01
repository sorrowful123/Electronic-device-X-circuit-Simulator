"""Round 24 compares current differentiation with changing the supervised gds."""
from importlib.util import find_spec
import math
from tempfile import TemporaryDirectory
import unittest
import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import ann_coverage as coverage, single_device as single


class LogSlopeTests(unittest.TestCase):
    def setUp(self):
        from examples.mos_cvae import ann_log_slope
        self.study = ann_log_slope

    def test_log_stencil_handles_decreasing_exponentials_and_rejects_zeros(self):
        log_center = self.study.log_center
        for k in (2., -5.):
            expected = 3*k
            self.assertAlmostEqual(log_center(3*math.exp(-k*.1), 3., 3*math.exp(k*.1), .1), expected)
        for bad in ((0., 1., 2., .1), (1., 1., -2., .1), (1., 2., 1., 0.)):
            with self.assertRaises(ValueError):
                log_center(*bad)

    def test_ratio_uses_both_currents_and_remains_differentiable(self):
        s = self.study
        i = torch.tensor([0., 3.e-12], dtype=torch.float64, requires_grad=True)
        g = torch.tensor([-2.e-12, 2.e-12], dtype=torch.float64, requires_grad=True)
        scale = {"ratio": 2., "asinh": 3.}
        target = torch.zeros_like(i)
        b = s.drain_error(i, g, target, target+1.e-12, scale, "B")
        c = s.drain_error(i, g, target, target+1.e-12, scale, "C")
        both = s.drain_error(i, g, target, target+1.e-12, scale, "BC")
        self.assertAlmostEqual(float(b[0].detach()), 2.25)
        self.assertAlmostEqual(float(b[1].detach()), ((2/math.sqrt(10)-1)/2)**2)
        self.assertAlmostEqual(float(c[0].detach()), ((math.asinh(-2e-6)-math.asinh(1e-6))/3)**2, places=20)
        torch.testing.assert_close(both, (b+c)/2)
        b.sum().backward()
        self.assertTrue(torch.isfinite(i.grad).all() and torch.isfinite(g.grad).all())
        self.assertGreater(abs(float(i.grad[1])), 0.)

    def test_only_drain_supervision_changes_and_best_checkpoint_reloads(self):
        s = self.study
        with TemporaryDirectory() as root:
            coverage.prepare(root, "smoke")
            val = coverage.read(root, "smoke", "val")
            for arm in ("A", "B", "C", "BC"):
                path = s.fit(root, "smoke", arm, 22)
                net, scales, history = single.restore(path)
                base = single.loss(net, val, scales)
                terms = s.loss(net, val, scales, arm)
                for k in ("q", "cap", "linear", "log", "mono"):
                    torch.testing.assert_close(terms[k], base[k], rtol=0, atol=0)
                if arm == "A":
                    torch.testing.assert_close(terms, base)
                else:
                    self.assertNotEqual(float(terms["g"]), float(base["g"]))
                self.assertAlmostEqual(float(sum(terms.values())), min(r["val"] for r in history))
                stamp = path.stat().st_mtime_ns
                s.fit(root, "smoke", arm, 22)
                self.assertEqual(path.stat().st_mtime_ns, stamp)

    def test_sweeps_keep_gate_fixed_for_drain_stencil_and_exclude_zero(self):
        from examples.mos_cvae import ann_log_slope_report as report
        import csv
        with TemporaryDirectory() as tmp:
            self.study.run(tmp, "smoke", [22])
            dest = report.evaluate(tmp, "smoke", [22])
            with (dest/"curves.csv").open() as f:
                rows = list(csv.DictReader(f))
            for a in self.study.ARMS:
                cuts = [r for r in rows if r["arm"] == a]
                off = next(r for r in cuts if r["sweep"] == "drain" and float(r["vd_V"]) == 0.)
                self.assertEqual(off["log_uS"], "")
                x = next(r for r in cuts if r["sweep"] == "gate" and abs(float(r["vg_V"])-1.375)<1e-8)
                y = next(r for r in cuts if r["sweep"] == "drain" and abs(float(r["vd_V"])-.7)<1e-8)
                for field in ("ref_uS", "ad_uS", "log_uS", "id_uA"):
                    self.assertAlmostEqual(float(x[field]), float(y[field]), places=6)
                net, _, _ = single.restore(self.study.checkpoint(tmp, "smoke", a, 22))
                v = torch.tensor([[[1.375, d, -.5, 0.] for d in (.69, .7, .71)]], dtype=torch.float64)
                c = coverage.read(tmp, "smoke", "val")["c"]
                i = net.decoder(v.new_zeros(1, 4), c, v, v.new_full((1, 3, 1), 300.15))[0]
                left, mid, right = i.detach().numpy().ravel()
                self.assertAlmostEqual(float(x["log_uS"]), mid*math.log(right/left)/.02*1e6, places=6)
            with (dest/"scores.csv").open() as f:
                scores = list(csv.DictReader(f))
            self.assertEqual(sum(r["split"] == "test" for r in scores), 4)
            for split, sweep, field, lo, hi in (("gate_zoom", "gate", "vg_V", 1.05, 1.65),
                                               ("drain_zoom", "drain", "vd_V", .5, 1.5)):
                self.assertIn(split, [r["split"] for r in scores])
                target = next(r for r in scores if r["split"] == split and r["arm"] == "B")
                errors = [float(r["ad_uS"])-float(r["ref_uS"]) for r in rows
                          if r["arm"] == "B" and r["sweep"] == sweep and lo-1e-9 <= float(r[field]) <= hi+1e-9]
                self.assertAlmostEqual(float(target["gds_uS"]), np.mean(np.square(errors))**.5)
            if find_spec("matplotlib"):
                from matplotlib import font_manager
                if any(f.startswith("Noto Sans CJK") for f in font_manager.get_font_names()):
                    report.plot(dest)
                    self.assertTrue((dest/"Gds.pdf").read_bytes().startswith(b"%PDF"))
