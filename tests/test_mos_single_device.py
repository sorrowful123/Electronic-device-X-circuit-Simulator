"""One fixed intrinsic MOS, then a controlled family with known or latent variation."""
import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import single_device as exp


class SingleTests(unittest.TestCase):
    def test_bias_and_card_holdout(self):
        with TemporaryDirectory() as tmp:
            for family in (False, True):
                sets = [exp.samples(Path(tmp), "smoke", s, family) for s in exp.SPLITS]
                rows = [set(map(tuple, b["v"][0].tolist())) for b in sets]
                self.assertEqual(sum(map(len, rows)), len(set.union(*rows)))
                if family:
                    cards = [set(map(tuple, b["a"].tolist())) for b in sets]
                    self.assertEqual(sum(map(len, cards)), len(set.union(*cards)))
                else:
                    for b in sets:
                        self.assertEqual(b["a"].tolist(), [[0., 0.]])
                for b in sets:
                    self.assertTrue(torch.all(b["temp"] == 300.15))
                    self.assertFalse(torch.any((b["v"][..., :3] == b["v"].new_tensor(
                        [1.5, 1.8, 0.])).all(-1)))

    def test_sigmoid_is_only_hidden(self):
        nets = {key: exp.build(key, "III", 21) for key in exp.ARMS}
        for key, size in zip("ABCDEFGH", (34948, 135428, 134020, 134020,
                                          135428, 135428, 135428, 134020)):
            self.assertEqual(sum(p.numel() for p in nets[key].parameters()), size)
        d = nets["G"].decoder
        for a, b in zip(d.parameters(), nets["B"].parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertFalse(d.residual)
        v = torch.tensor([[[2., .7, -.5, 0.]]], dtype=torch.float64)
        z, c = v.new_zeros(1, 4), v.new_zeros(1, 2)
        x = v.new_tensor([0.]*6+[1., 1.65, -.85, .49])
        for layer in d.layers[:-1]:
            x = torch.sigmoid(layer(x))
        h = d.layers[-1](x)[0]
        i = d(z, c, v, v.new_full((1, 1, 1), 300.15))[0].squeeze()
        torch.testing.assert_close(i, .0007*torch.nn.functional.softplus(h))
        self.assertIsNone(nets["G"].encoder)
        self.assertIsNotNone(exp.build("G", "V", 21).encoder)

    def test_supervision_and_blind_inputs(self):
        with TemporaryDirectory() as tmp:
            b = exp.samples(Path(tmp), "smoke", "train", True)
            sc = exp.scales(b)
            z, _ = exp.latent(exp.build("G", "V", 21), b, sc)
            zz, _ = exp.latent(exp.build("G", "V", 21), dict(b, a=b["a"]+1, y=b["y"]+1), sc)
            self.assertTrue(torch.equal(z, zz))
            exact, _ = exp.latent(exp.build("G", "IV", 21), b, sc)
            self.assertTrue(torch.equal(exact[:, :2], b["a"]))
            for task, required in (("I", {"linear", "log"}), ("II", {"linear", "log", "g"}),
                                   ("III", {"linear", "log", "g", "q", "cap"}),
                                   ("M", {"linear", "log", "g", "q", "cap", "mono"})):
                net = exp.build("G", task, 21)
                terms = exp.loss(net, b, sc, training=True)
                self.assertEqual(set(terms), required)
                sum(terms.values()).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_paired_checkpoints_and_reload(self):
        with TemporaryDirectory() as tmp:
            for task in ("I", "II", "III", "M", "IV", "V"):
                path = exp.fit(tmp, "smoke", task, "G", 21, "cpu")
                before = path.stat().st_mtime_ns
                net, stats, rows = exp.restore(path)
                self.assertEqual(len(rows), 2)
                self.assertEqual(net.task, task)
                b = exp.samples(tmp, "smoke", "val", task in ("IV", "V"))
                score = float(sum(exp.loss(net, b, stats).values()).detach())
                self.assertAlmostEqual(score, min(r["val"] for r in rows))
                exp.fit(tmp, "smoke", task, "G", 21, "cpu")
                self.assertEqual(path.stat().st_mtime_ns, before)

    def test_report_separates_cards_and_uses_teacher_peak(self):
        from examples.mos_cvae import single_report as rep
        x = np.array([[0., 2.], [0., 4.]])
        np.testing.assert_allclose(rep.nrmse(x+1, x), [.5, .25])
        with TemporaryDirectory() as tmp:
            for task in ("I", "IV", "V"):
                exp.fit(tmp, "smoke", task, "G", 21, "cpu")
            dest = rep.report(tmp, "smoke", [21], ("I", "IV", "V"), "G", plots=False)
            with (dest/"curves.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4*(1+2+2))
            self.assertEqual(rows[0]["qg"], "")
            self.assertTrue(float(rows[-1]["cgg"]) >= 0)
            with (dest/"variation.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_tanh_to_logistic_preserves_function_and_terminal_jacobian(self):
        with TemporaryDirectory() as tmp:
            b = exp.samples(tmp, "smoke", "test", False)
            net = exp.build("B", "III", 22)
            # Nonzero biases matter for all hidden transformations and the output.
            with torch.no_grad():
                for i, layer in enumerate(net.decoder.layers):
                    layer.bias.fill_(.12*(i+1))
            z = b["c"].new_ones(1, 4)
            args = z, b["c"], b["v"], b["temp"]
            before = net.decoder.stamp(*args)
            converted = exp.equivalent_sigmoid(net)
            self.assertIsInstance(converted.decoder, exp._Sigmoid)
            for ref, out, original in zip(before, converted.decoder.stamp(*args),
                                          net.decoder.stamp(*args)):
                self.assertTrue(torch.equal(ref, original))
                torch.testing.assert_close(ref[:, :, :4], out[:, :, :4], atol=1e-15, rtol=1e-11)
                torch.testing.assert_close(ref[:, :, 4:], out[:, :, 4:], atol=1e-26, rtol=1e-11)
            with self.assertRaises(ValueError):
                exp.equivalent_sigmoid(exp.build("D", "III", 22))

    def test_same_function_start_is_not_a_trained_conversion(self):
        a = exp.build("B", "I", 21)
        b = exp.build("J", "I", 21)
        c = exp.build("G", "I", 21)
        self.assertIsInstance(b.decoder, exp._Sigmoid)
        self.assertFalse(torch.equal(b.decoder.layers[0].weight, c.decoder.layers[0].weight))
        self.assertTrue(b.training)
        for p, q in zip(exp.equivalent_sigmoid(a).parameters(), b.parameters()):
            self.assertTrue(torch.equal(p, q))

    def test_same_anchor_does_not_identify_two_process_coordinates(self):
        from examples.mos_cvae import single_report as rep
        rows = rep.matched_devices("smoke")
        self.assertLess(abs(rows[0]["plus_A"]-rows[0]["minus_A"]), 1e-16)
        self.assertEqual(len(rows), 1+7*4)
        self.assertNotEqual(rows[0]["plus_mu"], rows[0]["minus_mu"])
        self.assertGreater(max(abs(r["plus_A"]-r["minus_A"]) for r in rows[1:]), 1e-6)
        self.assertGreater(max(abs(r["plus_gm_S"]-r["minus_gm_S"]) for r in rows[1:]), 1e-6)
