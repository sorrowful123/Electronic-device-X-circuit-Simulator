"""The paired run changes only the nine hidden activations."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import ann_heads as ann


class SiLUTest(unittest.TestCase):
    def setUp(self):
        self.v = torch.tensor([[1.5, .35, -.5, 0.], [1.5, .8, -.5, 0.],
                               [2., 0., -.2, 0.]], dtype=torch.float64)

    def test_hidden_only(self):
        for arm in "CE":
            net = ann.Current(arm, 21, "silu")
            baseline = ann.Current(arm, 21)
            torch.testing.assert_close(net.state_dict(), baseline.state_dict(), rtol=0, atol=0)
            self.assertFalse(torch.equal(net(self.v), baseline(self.v)))
            gate, d, body, _ = self.v.T
            signals = ((gate-d/2, body-d/2, d**2) if arm == "C"
                       else (gate, body, torch.zeros_like(d)))
            x = torch.cat((net.fixed.expand(3, -1), torch.stack(signals, 1)), 1)
            for j, layer in enumerate(net.layers):
                if j % 2:
                    skip = x
                y = layer(x)
                x = y*torch.sigmoid(y)
                if j and j % 2 == 0:
                    x = x+skip
            h = net.out(x)
            sp = torch.nn.functional.softplus
            if arm == "C":
                expected = d*1e-3*sp(h[:, 0])
            else:
                a, b, t = h[:, 1:].chunk(3, dim=-1)
                w = .02+sp(t)
                delta = torch.tanh((d[:, None]-b)/w)+torch.tanh(b/w)
                expected = d*2e-5*sp(h[:, 0])+1e-3*(sp(a)*delta).mean(-1)
            torch.testing.assert_close(net(self.v), expected, atol=1e-16, rtol=1e-12)

    def test_jacobian_and_sign(self):
        for arm in "CE":
            net = ann.Current(arm, 22, "silu")
            i, g = ann.response(net, self.v)
            self.assertEqual(i[-1].item(), 0.)
            for j, dv in enumerate(torch.eye(4, dtype=i.dtype)*1e-5):
                fd = (net(self.v+dv)-net(self.v-dv))/2e-5
                torch.testing.assert_close(g[:, j], fd, atol=1e-11, rtol=1e-6)
            if arm == "E":
                self.assertTrue((g[:, 1] >= 0.).all())
            else:
                torch.testing.assert_close(i, -net(self.v[:, [0, 3, 2, 1]]))

    def test_separate_checkpoints_and_legacy(self):
        with TemporaryDirectory() as tmp:
            args = (Path(tmp), "smoke", "C", 21, True)
            path = ann.fit(*args)
            old, ck = ann.restore(path)
            ck.pop("activation", None)
            torch.save(ck, path)
            loaded, _ = ann.restore(ann.fit(*args))
            torch.testing.assert_close(old(self.v), loaded(self.v))
            other = ann.fit(*args, activation="silu")
            self.assertNotEqual(other, path)
            model, saved = ann.restore(other)
            self.assertEqual(saved["activation"], "silu")
            self.assertEqual(model.activation, "silu")
            torch.save(saved, path)
            with self.assertRaises(ValueError):
                ann.fit(*args)

    def test_reject_unknown_activation(self):
        with self.assertRaises(ValueError):
            ann.Current("E", 21, "bad")

    def test_paired_evaluation_and_continuity(self):
        import csv
        import numpy as np
        from unittest.mock import patch
        from examples.mos_cvae import ann_silu as exp
        from examples.mos_cvae import ann_head_report as bench
        v = np.vstack((bench.grid(), ann.old.biases("smoke", "test")))
        v = torch.from_numpy(np.column_stack((v[:, :2], -v[:, 2], np.zeros(len(v)))))
        ref = np.ones((len(v), 4))*1.e-4
        ref[::2, 2] = 1.e-7
        ref[1::4, 2] = 1.e-5
        with TemporaryDirectory() as tmp, patch.object(bench, "reference", return_value=(v, ref)):
            root = Path(tmp)
            exp.train(root, "smoke", (21,))
            folder = exp.evaluate(root, "smoke", (21,))
            with (folder/"scores.csv").open() as f:
                scores = list(csv.DictReader(f))
            self.assertEqual(len(scores), 24)
            self.assertEqual({r["activation"] for r in scores}, {"tanh", "silu"})
            with (folder/"bands.csv").open() as f:
                bands = list(csv.DictReader(f))
            self.assertEqual(sum(int(r["count"]) for r in bands), 8*4489)
            with (folder/"continuity.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8*len(exp.STEPS))
            self.assertTrue(all(float(r["gm_gap_S"]) >= 0. for r in rows))
            self.assertEqual(len(np.load(folder/"signals.npz").files), 10)

    def test_summary_keeps_activations_separate(self):
        from examples.mos_cvae.ann_silu_plots import summary
        rows = [dict(mode=mode, arm=a, activation=act, seed=seed, VSB=str(body),
                     negative=seed, id=seed/100 if act == "silu" else .01,
                     gm=.0123, gmb=.0456, rmse_gds_S=1e-6, gds_080_S=-2e-6)
                for mode in ("I", "IG") for a in "CE" for act in ("tanh", "silu")
                for body in (.5, 1.5) for seed in (1, 2, 6)]
        table = summary(rows)
        self.assertEqual(len(table), 8)
        self.assertEqual(table[1]["negative"], 9)
        self.assertEqual(table[1]["activation"], "silu")
        self.assertAlmostEqual(table[1]["id"], .02)
