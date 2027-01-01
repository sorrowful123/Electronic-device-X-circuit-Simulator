"""Loss endpoints, paired bias order and SELU for the W/L interpolation study."""
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import ann_geometry as geo, ann_mixed as mix, single_device as single


class ShapeTests(unittest.TestCase):
    def test_selu_respects_seed_and_changes_hidden_activations_only(self):
        net = single.build("D_selu", "M", 21)
        torch.testing.assert_close(net.state_dict(), single.build("D", "M", 21).state_dict())
        x = torch.tensor([-1., 0., 1.], dtype=torch.float64)
        for k in range(9):
            expected = x.new_tensor([-1.11133073781256, 0., 1.05070098735548])
            torch.testing.assert_close(net.decoder._activate(k, x), expected)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 134020)

    def test_hybrid_is_weighted_squared_errors_not_square_of_blend(self):
        from examples.mos_cvae import ann_shape as exp
        g = torch.tensor([0., -1.e-6], dtype=torch.float64, requires_grad=True)
        ref = torch.tensor([1.e-6, 0.], dtype=g.dtype)
        for name, a in zip(("A", "AC1", "AC2", "AC3", "C"), (1., .75, .5, .25, 0.)):
            self.assertEqual(exp.ALPHAS[name], a)
            err = exp.drain(g, ref, 2.e-6, 3., a)
            self.assertAlmostEqual(float(err.detach()), a/4+(1-a)*(.881373587019543/3)**2)
        err.backward()
        self.assertTrue((g.grad < 0).all())
        for a in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                exp.drain(g, ref, 1., 1., a)

    def test_grouped_order_complete_and_no_output_or_wrapped_differences(self):
        from examples.mos_cvae import ann_shape as exp
        order, mask = exp.grouped("pilot", 21)
        self.assertEqual(order.shape, (6144, 9, 16))
        np.testing.assert_array_equal(np.sort(order[:256].transpose(1, 0, 2).reshape(9, -1)),
                                      np.tile(np.arange(4096), (9, 1)))
        self.assertTrue(np.all(order[:, :, :12] < 3072))
        seq = order[:, :, 12:]
        self.assertTrue((seq >= 3072).all())
        self.assertTrue((seq//64 == seq[:, :, :1]//64).all())
        good = (np.diff(seq, axis=2) == 1) & (seq[:, :, 1:] < 3840)
        np.testing.assert_array_equal(mask, good)
        self.assertEqual(len(np.unique(seq[:, 0, :-1][mask[:, 0]])), 12*63)
        val = torch.tensor([[1., 2., 5., 40.], [2., 3., 50., 56.]])
        valid = torch.tensor([[True, True, False], [False, False, True]])
        self.assertAlmostEqual(float(exp.difference(val, valid, 2.)), 46/12, places=6)
        self.assertEqual(float(exp.difference(val, ~torch.ones_like(valid), 2.)), 0.)

    def test_zero_shape_weight_recovers_round28_loss_and_derivatives(self):
        from examples.mos_cvae import ann_shape as exp
        net = single.build("D", "M", 21)
        rng = torch.Generator().manual_seed(22)
        def draw(*shape):
            return torch.rand(*shape, dtype=torch.float64, generator=rng)
        b = dict(v=draw(2, 16, 4), c=draw(2, 2), temp=draw(2, 16, 1)+300,
                 y=draw(2, 16, 8)*1e-10, j=draw(2, 16, 8, 4)*1e-6)
        sc = dict(i=1e-3, g=draw(4)*1e-3, q=1e-12, cap=1e-12, asinh=4., delta=1e-5)
        orig = geo.objective(net, b, sc, 25, True)
        loss = exp.objective(net, b, sc, 1., 0., None)
        torch.testing.assert_close(orig, loss, rtol=1.e-12, atol=1.e-13)
        torch.testing.assert_close(torch.autograd.grad(orig, tuple(net.parameters())),
                                   torch.autograd.grad(loss, tuple(net.parameters())))

    def test_menu_rejects_duplicates_and_can_run_full_selu_matrix(self):
        from examples.mos_cvae import ann_shape as exp
        self.assertEqual(len(exp.jobs_for((21, 22, 23))), 30)
        self.assertEqual(exp.jobs_for([22], ["AC1", "P10"], ["selu"]),
                         [("selu", "AC1", 22), ("selu", "P10", 22)])
        for cases in ([], ["C", "C"], ["invalid"]):
            with self.assertRaises(ValueError):
                exp.jobs_for([21], cases)

    def test_new_holdouts_and_gds_jump_at_selu_zero(self):
        from examples.mos_cvae import ann_shape_report as report
        self.assertEqual(len(set(report.NEW)-set(geo.ALL+mix.FRESH)), 4)
        for w, l in report.NEW:
            self.assertNotIn(w, geo.WIDTHS)
            self.assertNotIn(l, geo.LENGTHS)
        sampled = set(map(tuple, mix.training_points("pilot")))
        for pts in report.probes("pilot").values():
            self.assertTrue(sampled.isdisjoint(map(tuple, pts)))
        net = single.build("D_selu", "M", 21)
        stats = report.crossings(net)
        self.assertGreater(stats["roots"], 0)
        self.assertGreater(stats["jump_nV_uS"], 1.e-3)
        net = single.build("D", "M", 21)
        self.assertLess(report.crossings(net)["jump_nV_uS"], 1.e-4)

    def test_training_restore_and_report_smoke(self):
        from examples.mos_cvae import ann_shape as exp
        import csv
        with TemporaryDirectory() as root:
            opts = dict(profile="smoke", seeds=[21], cases=["A", "AC1", "P1"])
            report = exp.run(root, **opts)
            path = exp.checkpoint(root, "smoke", "tanh", "AC1", 21)
            stamp = path.stat().st_mtime_ns
            exp.fit(root, "smoke", "tanh", "AC1", 21)
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            with (report/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r["model"] for r in rows}, {"A", "AC1", "P1", "SELU-A"})
            self.assertEqual({r["group"] for r in rows}, {"seen", "old16", "old4", "new4"})
            self.assertTrue((report/"Shape29.pdf").stat().st_size > 5000)
            with np.load(report/"scans.npz") as f:
                self.assertEqual(f["SELU-A_s21"].shape, (33, 201, 25))
            path.write_bytes(exp.checkpoint(root, "smoke", "selu", "A", 21).read_bytes())
            with self.assertRaises(ValueError):
                exp.fit(root, "smoke", "tanh", "AC1", 21)

    def test_subset_reports_dont_mix_figures_between_activation_runs(self):
        from examples.mos_cvae import ann_shape_report as report
        from examples.mos_cvae import ann_shape as exp
        jobs = exp.jobs_for([21], ["AC1"], ["selu"])
        subset = report.report_dir("demo", "smoke", jobs)
        other = report.report_dir("demo", "smoke", exp.jobs_for([21], ["AC1"], ["tanh"]))
        self.assertNotEqual(subset, other)
        self.assertNotEqual(subset, report.report_dir("demo", "smoke", exp.jobs_for([21])))

    def test_reference_scales_and_pair_masks_exclude_off_axis_rows(self):
        from examples.mos_cvae import ann_shape as exp
        j = torch.zeros(9, 256, 8, 4, dtype=torch.float64)
        j[:, :48, 1, 1] = 1e-6
        j[:, 192:240, 1, 1] = torch.arange(48, dtype=j.dtype)*1.e-6
        j[:, 240:, 1, 1] = 1.e6
        stats = exp.calibration(dict(j=j))
        self.assertAlmostEqual(float(stats["delta"])*1.e6, 1.)
        self.assertAlmostEqual(float(stats["asinh"]), .881373587019543)
