"""CPU checks for the optional PyTorch study, independent of the production solver."""
import csv
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Install PyTorch to test the optional MOS CVAE")

import torch

from examples.mos_cvae import circuit, data, evaluate, model, train
from tests.test_compact import check_derivatives


class MosCvaeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.cfg = train.preset("smoke")
        cls.cache = data.generate(cls.root, "smoke", progress=lambda _: None)
        cls.raw = {s: data.read(cls.root, "smoke", 137, s) for s in data.SPLITS}
        cls.batch = train.inputs(cls.raw["train"], "cpu")
        cls.scales = model.fit_scales(cls.batch)
        cls.batch["x"] = model.observations(cls.batch, cls.scales)

    def setUp(self):
        torch.manual_seed(101)
        self.net = model.CVAE()

    def test_identity_cache_and_teacher(self):
        ids = np.concatenate([r["uid"] for r in self.raw.values()])
        self.assertEqual(len(set(ids)), len(ids))
        cards = np.concatenate([r["card"] for r in self.raw.values()])
        self.assertEqual(len(np.unique(cards, axis=0)), len(ids))
        path = self.cache / "test-0-0000.npz"
        first = path.stat().st_mtime_ns
        data.generate(self.root, "smoke", progress=lambda _: None)
        self.assertEqual(path.stat().st_mtime_ns, first)
        raw = self.raw["test"]
        for i in (0, -1):
            r = data.card(raw["group"][i], *raw["card"][i]).evaluate(*raw["v"][i, 0])
            np.testing.assert_allclose(raw["y"][i, 0], [*r.currents, *r.charges], rtol=1e-10)
            self.assertGreater(raw["j"][i, 0, 1, 1], 0.)
            self.assertFalse(set(map(tuple, raw["v"][i, :16])) &
                             set(map(tuple, raw["curve_v"][i])))

    def test_encoder_never_reads_cards_or_queries(self):
        raw = self.raw["val"]
        b = train.inputs(raw, "cpu", self.scales)
        self.assertEqual(b["x"].shape[1], 64)
        self.assertFalse({"uid", "card"} & b.keys())
        y = raw["y"].copy()
        y[:, data.N_OBS:] = 0.
        changed = dict(raw, y=y, card=np.zeros_like(raw["card"]))
        torch.testing.assert_close(b["x"], train.inputs(changed, "cpu", self.scales)["x"])
        for g in range(8):
            self.assertLess(self.batch["x"][self.batch["group"] == g].mean(0).abs().max(), 1e-9)

    def test_torch_and_both_dual_modes_against_five_points(self):
        for group in (0, 7):
            c = torch.tensor(data.conditions(group))
            dev = circuit.DecoderDevice(self.net.decoder, c.new_tensor([.6, -.4]), c)
            for d in (0., 1e-6, 1.3):
                check_derivatives(dev, float(c[0])*np.array([2., d, -.4, 0.]))

    def test_symmetry_and_fixed_latent(self):
        b = self.batch
        z = self.net.encode(b["x"], b["c"])[0]
        def decode(v):
            return self.net.decoder.stamp(z, b["c"], v, b["temp"])
        y, j = decode(b["v"])
        self.assertEqual(y.dtype, torch.float64)
        swap, rows = [0, 3, 2, 1], [0, 3, 2, 1, 4, 7, 6, 5]
        y2, j2 = decode(b["v"][..., swap] + .31)
        for a, expected in ((y2, y[..., rows]), (j2, j[..., rows, :][..., swap])):
            torch.testing.assert_close(a, expected, atol=1e-25, rtol=1e-8)
        zero = b["v"][..., 1] == b["v"][..., 3]
        self.assertTrue(zero.any())
        self.assertTrue((y[..., 1][zero] == 0).all())
        self.assertTrue((j[..., 1, 1][zero] > 0).all())

    def test_pruned_matrices_match_masked_values_and_jacobian(self):
        b = self.batch
        gradients = model.taylor_scores(self.net, [(b, self.scales)], 1., 1.)
        self.assertTrue(all(s.max() > 0 for s in gradients))
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))
        keep = model.keep_indices(gradients, .2)
        self.assertEqual(sum(map(len, keep)), 154)
        self.assertGreaterEqual(min(map(len, keep)), 8)
        gates = [torch.zeros_like(s) for s in gradients]
        for mask, idx in zip(gates, keep):
            mask[idx] = 1.
        small = model.compact(self.net, keep)
        args = (self.net.encode(b["x"], b["c"])[0], b["c"], b["v"], b["temp"])
        masked = self.net.decoder.stamp(*args, gates=gates)
        for a, expected in zip(small.decoder.stamp(*args), masked):
            torch.testing.assert_close(a, expected, rtol=1e-9, atol=1e-25)

    def test_derivative_loss_reaches_gate(self):
        gates = [torch.ones(64, dtype=torch.float64, requires_grad=True) for _ in range(3)]
        def loss():
            p = model.losses(self.net, self.batch, self.scales, gates=gates, training=True)
            return p["conductance"] + p["capacitance"]
        grad = torch.autograd.grad(loss(), gates[0])[0]
        unit = int(grad.abs().argmax())
        self.assertGreater(float(grad[unit].abs()), 0.)
        def shifted(h):
            with torch.no_grad():
                gates[0][unit] = 1. + h
            return float(loss().detach())
        fd = (shifted(1e-5) - shifted(-1e-5)) / 2e-5
        np.testing.assert_allclose(fd, float(grad[unit]), rtol=2e-5)

    def test_paired_run_and_resume(self):
        out = self.root / "run"
        rows = train.compare(self.root, out, self.cfg)
        self.assertEqual([r["phase"] for r in rows], ["base"]*3 + ["dense", "taylor"])
        self.assertEqual(rows, train.compare(self.root, out, self.cfg))
        with self.assertRaises(ValueError):
            train.compare(self.root, out, replace(self.cfg, seed=99))
        with (out / "pruning.json").open() as f:
            widths = list(map(len, json.load(f)["keep"]))
        metrics = evaluate.evaluate(self.root, out)
        self.assertEqual(metrics[1]["widths"], widths)
        self.assertLess(metrics[1]["parameters"], metrics[0]["parameters"])
        with (out / "negative.csv").open() as f:
            flagged = list(csv.DictReader(f))
        self.assertEqual(len(flagged), sum(m["negative_count"] for m in metrics))
        with (out / "prior.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 3*8*3*2)
        self.assertTrue((out / "predictions.npz").is_file())
