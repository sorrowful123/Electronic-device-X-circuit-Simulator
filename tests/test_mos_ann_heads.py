"""Fixed NMOS output laws, held-out DC cuts, and paired update checks."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import ann_heads as ann
from examples.mos_cvae import single_device as old


class HeadsTest(unittest.TestCase):
    def setUp(self):
        self.v = torch.tensor([[1.5, .35, -.5, 0.], [2., 0., -.2, 0.],
                               [2., 1., -.1, .3]], dtype=torch.float64)

    def test_derivatives_and_gauge(self):
        for arm in ann.ARMS:
            net = ann.Current(arm, 21)
            i, g = ann.response(net, self.v)
            torch.testing.assert_close(i, net(self.v + .17))
            self.assertTrue(torch.all(g.sum(-1).abs() < 1e-12))
            for k, dv in enumerate(1.e-5 * torch.eye(4, dtype=self.v.dtype)):
                diff = (net(self.v+dv)-net(self.v-dv))/2.e-5
                torch.testing.assert_close(g[:, k], diff, rtol=1e-6, atol=1e-11)

    def test_zero_monotonicity_and_nontrivial_response(self):
        v = self.v[0].repeat(151, 1)
        v[:, 1] = torch.linspace(-.2, 3.3, len(v))
        for arm in "CDE":
            net = ann.Current(arm, 22)
            self.assertEqual(float(net(self.v)[1].detach()), 0.)
            i, g = ann.response(net, v)
            self.assertGreater(float(i.max()), 1.e-8)
            if arm == "C":
                torch.testing.assert_close(i, -net(v[:, [0, 3, 2, 1]]))
            else:
                self.assertTrue((i.diff() >= -1.e-15).all())
                self.assertTrue((g[:, 1] >= 0.).all())

    def test_baseline_matches_round14(self):
        net = old.build("D", "II", 23)
        c = torch.from_numpy(old.data.conditions(0)[1:])[None]
        args = (c.new_zeros(1, 4), c, self.v[None], c.new_full((1, 3, 1), old.data.T0))
        y, j = net.decoder.stamp(*args)
        i, g = ann.response(ann.Current("C", 23), self.v)
        torch.testing.assert_close(i, y[0, :, 1], rtol=1e-12, atol=1e-16)
        torch.testing.assert_close(g, j[0, :, 1, :], rtol=1e-12, atol=1e-16)

    def test_paired_budget_and_inputs(self):
        nets = [ann.Current(a, 21) for a in ann.ARMS]
        counts = [sum(p.numel() for p in n.parameters()) for n in nets]
        self.assertLess(max(counts)/min(counts), 1.05)
        for n in nets:
            self.assertTrue(torch.equal(n.layers[0].weight, nets[0].layers[0].weight))
        torch.testing.assert_close(nets[1](self.v), 1.e-12*torch.sinh(nets[0](self.v)/1.e-3),
                                   atol=1e-25, rtol=1e-12)

    def test_smoke_training_and_restore(self):
        with TemporaryDirectory() as tmp:
            for arm in ann.ARMS:
                path = ann.fit(Path(tmp), "smoke", arm, 21, True)
                net, saved = ann.restore(path)
                self.assertEqual([r["step"] for r in saved["history"]], [2, 4])
                self.assertTrue(np.isfinite(saved["history"][-1]["val"]))
                self.assertTrue(torch.isfinite(net(self.v)).all())
                self.assertNotEqual(path, ann.location(Path(tmp), "smoke", arm, 21, False))


class ReportTest(unittest.TestCase):
    def test_heldout_and_signals(self):
        from examples.mos_cvae import ann_head_report as report
        grid = report.grid()
        self.assertEqual(grid.shape, (3 * 67 * 67, 4))
        held = set(map(tuple, grid))
        for split in ("train", "val"):
            self.assertFalse(held.intersection(map(tuple, old.biases("pilot", split))))
        self.assertIn((1.5, .8, .5, 300.15), held)
        ref = np.array([[1., 2., 3., 4.], [3., 4., 5., 6.]])
        pred = ref.copy()
        pred[1, 2] = -5.
        row = report.metrics(pred, ref)
        self.assertAlmostEqual(row["gds"], 2**.5)
        self.assertEqual(row["negative"], 1)
        self.assertEqual(row["id"], 0.)

    def test_current_only_excludes_unavailable_labels(self):
        for arm in ann.ARMS:
            v = torch.ones((1, 5, 4), dtype=torch.float64)
            terms = ann.objective(ann.Current(arm, 21), {"v": v, "y": v},
                                  {"i": .001}, False, True)
            self.assertEqual(set(terms), {"linear", "log"})
            sum(terms.values()).backward()

    def test_denser_design_is_nested(self):
        from examples.mos_cvae import ann_head_report as report
        dense = ann.train_biases("dense")
        self.assertEqual(dense.shape, (4096, 4))
        np.testing.assert_array_equal(dense[:1024], old.biases("pilot", "train"))
        unique = set(map(tuple, dense))
        self.assertEqual(len(unique), 4096)
        for other in (old.biases("pilot", "val"), old.biases("pilot", "test"), report.grid()):
            self.assertFalse(unique.intersection(map(tuple, other)))

    def test_summary_aggregates_seeds_at_fixed_body(self):
        from examples.mos_cvae import ann_head_plots as plots
        rows = [dict(mode="IG", arm="E", VSB=str(b), seed=s, negative=str(s), id=str(s/100))
                for b in [0., .5, 1.5] for s in (1, 3, 9)]
        self.assertAlmostEqual(plots.score(rows, "IG", "E", "id"), .03)
        self.assertEqual(plots.score(rows, "IG", "E", "negative"), 13)
