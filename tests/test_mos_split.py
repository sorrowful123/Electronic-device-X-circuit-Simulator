"""Differentiable gds penalty, separated weights and traceability of failed DC solves."""
import csv
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")

import torch

from examples.mos_cvae import data, model, train
from tests.test_compact import check_derivatives


class SplitTests(unittest.TestCase):
    def test_fixed_polarity_and_dimensions(self):
        for sign in (1, -1):
            net = model.CVAE(polarity=sign)
            self.assertEqual(net.encoder[0].in_features, 66)
            self.assertEqual(net.decoder.layers[0].in_features, 8)
            c = torch.zeros((1, 2), dtype=torch.float64)
            z = net.encode(c.new_zeros((1, 64)), c)[0]
            v = c.new_tensor([[[2, 0, -.2, 0], [2, .5, -.2, 0]]])*sign
            y, j = net.decoder.stamp(z, c, v, c.new_full((1, 2, 1), data.T0))
            self.assertGreater(y[0, 1, 1]*sign, 0)
            self.assertGreater(y[0, 1, 4]*sign, 0)
            self.assertGreater(j[0, 0, 1, 1], 0)
            idx = [list(range(12))]*3
            small = model.compact(net, idx)
            self.assertEqual(small.decoder.polarity, sign)

    def test_monotonicity_uses_physical_signed_derivative(self):
        slopes = torch.tensor([-2., 0., 3.], dtype=torch.float64, requires_grad=True)
        loss = model.monotonicity(slopes, 2.)
        self.assertAlmostEqual(float(loss.detach()), 1/3)
        loss.backward()
        np.testing.assert_allclose(slopes.grad, [-1/3, 0., 0.])

    def test_prior_and_posterior_both_backpropagate(self):
        for sign in (1, -1):
            net = model.CVAE((1,), polarity=sign)
            # Force H to decrease fast enough to make dID/dVD negative near 1 V.
            layer, last = net.decoder.layers
            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.fill_(-2.)
                layer.weight[0, -1] = 2.
                last.weight[0, 0] = -2.
            c = layer.weight.new_zeros((2, 2))
            v = c.new_tensor([[[2., 1., 0., 0.]]]).repeat(2, 1, 1)*sign
            t = c.new_full((2, 1, 1), data.T0)
            b = dict(x=c.new_zeros((2, 64)), c=c, v=v, temp=t,
                     y=c.new_zeros((2, 1, 8)), j=c.new_zeros((2, 1, 8, 4)))
            parts = model.losses(net, b, dict(i=.001, q=1e-14, g=c.new_ones(4)*.001,
                                 cap=1e-14), training=True, prior=(c, v, t))
            for key in ("mono_post", "mono_prior"):
                grad = torch.autograd.grad(parts[key], last.weight, retain_graph=True)[0]
                self.assertGreater(float(grad[0].abs().sum()), 0.)
            self.assertAlmostEqual(float((parts["mono_post"]-parts["mono_prior"]).detach()), 0.)

    def test_abc_resume_routing_and_traces(self):
        from examples.mos_cvae import study
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = replace(train.preset("smoke"), seed=20261230)
            data.generate(root, cfg.profile, cfg.seed, lambda _: None)
            out = root / "results"
            study.fit(root, out, cfg)
            before = (out/"Cn"/"dense.pt").stat().st_mtime_ns
            study.fit(root, out, cfg, prune=True)
            self.assertEqual(before, (out/"Cn"/"dense.pt").stat().st_mtime_ns)
            models = study.load(out, prune=True)
            self.assertEqual(list(models), ["A", "B", "C", "D"])
            for kind, g in (("n", 0), ("p", 7)):
                net, scales = train.load_model(out/("C"+kind)/"dense.pt")
                self.assertEqual(len(scales["mean"]), 4)
                c = torch.tensor(data.conditions(g))[None]
                x = c.new_zeros((1, 64))
                z = models["C"][0].encode(x, c)[0]
                torch.testing.assert_close(z, net.encode(x, c[:, 1:])[0])
                from examples.mos_cvae.circuit import DecoderDevice
                dev = DecoderDevice(models["C"][0].decoder, z, c)
                check_derivatives(dev, float(c[0, 0])*np.array([2., .8, -.5, 0.]))
            report = study.measure(root, out, prune=True, points=3)
            self.assertEqual(len(report), 4)
            def rows(name):
                with (out/name).open() as f:
                    return list(csv.DictReader(f))
            traces = rows("newton.csv")
            results = rows("inverter.csv")
            self.assertEqual(len(results), 15)
            for row in results:
                steps = [s for s in traces if (s["model"], s["vin"]) == (row["model"], row["vin"])]
                self.assertEqual(len(steps), int(row["iterations"])+1)
                for i, step in enumerate(steps):
                    self.assertAlmostEqual(float(step["jacobian_S"]),
                                           float(step["gn_S"])+float(step["gp_S"]))
                    if i:
                        self.assertAlmostEqual(float(step["vout"])-float(steps[i-1]["vout"]),
                                               float(steps[i-1]["applied_V"]))
            self.assertTrue(any(r["model"] == "teacher" and r["status"] == "ok" for r in results))
            self.assertEqual(len(rows("screen.csv")), 4*4*8)
            scores = rows("comparison.csv")
            self.assertEqual(len(scores), 4)
            for m in scores:
                self.assertEqual(int(m["dc_points"]), 3)
                self.assertGreaterEqual(int(m["dc_failed"]), int(m["failed_negative_J"]))
                self.assertLessEqual(float(m["neg_prior_curve"]), 1.)
            for tag in ("comparison", "transfer", "output", "newton", "learning"):
                self.assertTrue((out/f"{tag}.png").is_file())
            study.check_pairs(root, out, count=2)
            pairs = rows("pair_trials.csv")
            self.assertEqual(len(pairs), 30)
            self.assertEqual(len({p["uid_n"] for p in pairs}), 2)
            self.assertEqual(len({p["uid_p"] for p in pairs}), 2)
            self.assertEqual({p["model"] for p in pairs}, {"teacher", "A", "B", "C", "D"})
            with self.assertRaises(ValueError):
                study.check_pairs(root, out, count=3)
            with self.assertRaises(ValueError):
                study.fit(root, out, cfg, weight=1.5)
