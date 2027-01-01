"""Round 23 must change only the nine hidden nonlinearities of round 22."""
import csv
from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import ann_coverage as exp, ann_coverage_report as assessment
from examples.mos_cvae import single_device as single


class ActivationTests(unittest.TestCase):
    def test_same_weights_silu_residual_forward_and_unchanged_output(self):
        baseline = single.build("D", "M", 22).decoder
        net = single.build(exp.DECODERS["silu"], "M", 22).decoder
        torch.testing.assert_close(net.state_dict(), baseline.state_dict(), rtol=0, atol=0)
        v = torch.tensor([[[2., .7, -.5, 0.]]], dtype=torch.float64)
        z, c = v.new_zeros(1, 4), v.new_zeros(1, 2)
        x = v.new_tensor([0.]*6+[1., 1.65, -.85, .49])

        def act(u):
            return u * u.sigmoid()

        layers = baseline.layers
        x = act(layers[0](x))
        for k in (1, 3, 5, 7):
            x = x + act(layers[k+1](act(layers[k](x))))
        h, m, p, r = layers[9](x)
        softplus = torch.nn.functional.softplus
        mobile, bulk = 1e-14*softplus(m), 1e-14*softplus(p)
        expected = (.0007*softplus(h), mobile+bulk, -(.7*r).sigmoid()*mobile, -bulk)
        actual = net(z, c, v, v.new_full((1, 1, 1), 300.15))
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got.squeeze(), want, rtol=1e-12, atol=1e-29)

    def test_silu_and_tanh_coexist_and_recover_their_own_minima(self):
        with TemporaryDirectory() as tmp:
            exp.run(tmp, "smoke", [21])
            path = exp.checkpoint(tmp, "smoke", "random", 21)
            before = path.stat().st_mtime_ns
            exp.run(tmp, "smoke", [21], activation="silu")
            other = exp.checkpoint(tmp, "smoke", "random", 21, "silu")
            self.assertNotEqual(path, other)
            self.assertEqual(path.stat().st_mtime_ns, before)
            val = exp.read(tmp, "smoke", "val")
            for p in (path, other):
                net, scales, history = single.restore(p)
                terms = single.loss(net, val, scales)
                self.assertIn("mono", terms)
                self.assertAlmostEqual(float(sum(terms.values()).detach()), min(h["val"] for h in history))
            before = other.stat().st_mtime_ns
            exp.run(tmp, "smoke", [21], activation="silu")
            self.assertEqual(other.stat().st_mtime_ns, before)
            other.write_bytes(path.read_bytes())
            with self.assertRaises(ValueError):
                exp.fit(tmp, "smoke", "random", 21, activation="silu")
            with self.assertRaises(ValueError):
                exp.fit(tmp, "smoke", "random", 21, activation="typo")

    def test_pair_report_reloads_both_decoders_and_rejects_a_swapped_file(self):
        with TemporaryDirectory() as tmp:
            for act in ("tanh", "silu"):
                exp.run(tmp, "smoke", [21], activation=act)
            dest = assessment.compare(tmp, "smoke", [21])
            with (dest/"paired.csv").open() as f:
                paired = list(csv.DictReader(f))
            self.assertEqual(len(paired), 4)
            val = exp.read(tmp, "smoke", "test")
            z = val["c"].new_zeros(1, 4)
            for act in ("tanh", "silu"):
                path = exp.checkpoint(tmp, "smoke", "grid", 21, act)
                net, _, _ = single.restore(path)
                i = net.decoder(z, val["c"], val["v"], val["temp"])[0]
                rmse = float((i-val["y"][..., 1]).detach().square().mean().sqrt()*1e6)
                row = next(r for r in paired if r["arm"] == "grid")
                self.assertAlmostEqual(float(row[act+"_id_uA"]), rmse)
            self.assertNotEqual(row["tanh_id_uA"], row["silu_id_uA"])
            path.write_bytes(exp.checkpoint(tmp, "smoke", "grid", 21).read_bytes())
            with self.assertRaises(ValueError):
                assessment.compare(tmp, "smoke", [21])

    @unittest.skipUnless(find_spec("matplotlib"), "Optional plotting dependencies")
    def test_comparison_aligns_seeds_and_keeps_activation_medians_separate(self):
        from examples.mos_cvae import ann_coverage_compare as charts
        from matplotlib import font_manager
        import numpy as np
        if not any(f.startswith("Noto Sans CJK") for f in font_manager.get_font_names()):
            self.skipTest("Optional Noto Sans CJK fonts for the PDF")
        with TemporaryDirectory() as tmp:
            for act in ("tanh", "silu"):
                exp.run(tmp, "smoke", [22], activation=act)
            dest = assessment.compare(tmp, "smoke", [22])
            charts.report(dest)
            with (dest/"summary.csv").open() as f:
                rows = [r for r in csv.DictReader(f) if r["arm"] == "grid" and r["split"] == "test"]
            self.assertEqual(len(rows), 2)
            with (dest/"paired.csv").open() as f:
                pair = next(r for r in csv.DictReader(f) if r["arm"] == "grid")
            for r in rows:
                self.assertEqual(float(r["gds_uS"]), float(pair[r["activation"]+"_gds_uS"]))
            self.assertTrue((dest/"ANN-Tanh-SiLU.pdf").read_bytes().startswith(b"%PDF"))
            path = dest.parent/"silu-report"/"signals.npz"
            with np.load(path) as data:
                shifted = dict(data)
            shifted["sweeps_v"][0, 0] += .1
            np.savez(path, **shifted)
            with self.assertRaises(ValueError):
                charts.report(dest)
