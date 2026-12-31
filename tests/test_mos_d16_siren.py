"""D16 with matched tanh and sinusoidal hidden layers."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import d16_encoder as enc, train


class SirenTests(unittest.TestCase):
    def test_long_mono_pairs_samples(self):
        from examples.mos_cvae import d16_siren as exp
        for width in enc.ARMS:
            cfg = enc.preset("pilot", 18)
            old, long, sine = [exp.spec(cfg, width, a, -1) for a in exp.ARMS]
            self.assertEqual(old, enc.batch.spec(cfg, enc.ARMS[width], -1))
            self.assertEqual(long["config"], sine["config"])
            for spec in (old, long, sine):
                self.assertEqual((spec["mono"], spec["config"]["wg"], spec["extension"]), (25., 1., 60))
                self.assertNotIn("l2", spec["config"])
            params = train.TuneConfig(**long["config"])
            self.assertEqual((params.epochs, params.tune, params.extra_tune), (120, 60, 40))
            actual = [train._epoch_seed(params, p, k)
                      for p, n in zip(("base", "tune", "final"), (120, 60, 60)) for k in range(n)]
            order = list(range(140))+list(range(200, 240))+list(range(140, 200))
            self.assertEqual(actual, [params.train_seed+i for i in order])
            shared = enc.batch._training_plan(enc.batch.depth._config(cfg, -1), enc.ARMS[width], 96, 48)
            rows = exp.plan(cfg, width, -1, params, 96, 48)
            np.testing.assert_array_equal(rows[:1200], shared)
            self.assertEqual(len(rows), 1440)

    def test_sine_is_hidden_only_and_persists(self):
        from examples.mos_cvae import d16_siren as exp
        cfg = enc.preset("pilot", 17)
        a, b = [exp.initial(exp.spec(cfg, "E2", arm, 1)) for arm in ("long", "siren")]
        for x, y in zip(a.encoder.parameters(), b.encoder.parameters()):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))
        for x, y in zip(a.decoder.layers[-1].parameters(), b.decoder.layers[-1].parameters()):
            self.assertTrue(torch.equal(x, y))
        omega = b.decoder.siren_omega
        self.assertIsNone(a.decoder.siren_omega)
        self.assertEqual(omega.tolist(), [3.] + [1.]*8)
        for k, layer in enumerate(b.decoder.layers[:-1]):
            n = layer.in_features
            limit = 1/n if k == 0 else np.sqrt(6/n)/float(omega[k])
            self.assertLessEqual(float(layer.weight.detach().abs().max()), limit)
        z, c = torch.randn(2, 4).double(), torch.randn(2, 2).double()
        v = torch.randn(2, 3, 4).double()
        t = torch.full_like(v[..., :1], 300.15)
        vg, vd, vb, vs = v.unbind(-1)
        mid = (vd+vs)/2
        x = torch.cat((torch.cat((z, c), 1)[:, None].expand(-1, 3, -1), t/300.15,
                       torch.stack((vg-mid, vb-mid, (vd-vs)**2), -1)), -1)
        for k, layer in enumerate(b.decoder.layers[:-1]):
            if k % 2:
                skip = x
            x = torch.sin(omega[k]*layer(x))
            if k and not k % 2:
                x = x+skip
        h = b.decoder.layers[-1](x)[..., 0]
        y, j = b.decoder.stamp(z, c, v, t)
        torch.testing.assert_close(y[..., 1], (vd-vs)*1e-3*torch.nn.functional.softplus(h))
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"model.pt"
            train.save(file, dict(state=b.state_dict(), widths=b.decoder.widths, polarity=1,
                                  residual=True, protocol="E", scales={}))
            reload, _ = train.load_model(file)
            for x, y in zip((y, j), reload.decoder.stamp(z, c, v, t)):
                self.assertTrue(torch.equal(x, y))

    def test_mono_training_resume_and_reports(self):
        from examples.mos_cvae import d16_siren as exp, report
        cfg = enc.preset("smoke")
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp)/"data", Path(tmp)/"s17"
            exp.prepare(root, cfg, progress=lambda _: None)
            exp.fit(root, out, cfg, widths=("E2",))
            for sign in (1, -1):
                histories = []
                for arm in exp.ARMS:
                    path = exp.folder(out, "E2", arm, sign)
                    before = (path/"final.pt").stat().st_mtime_ns
                    h = exp.fit_one(root, out, cfg, "E2", arm, sign)
                    self.assertEqual((path/"final.pt").stat().st_mtime_ns, before)
                    histories.append(h)
                    self.assertEqual(sum(r["phase"] == "tune" for r in h), 2 if arm == "mono" else 6)
                    for r in h:
                        for key, beta in (("train_", r["beta"]), ("val_", cfg.beta)):
                            self.assertNotIn(key+"l2", r)
                            expected = sum(r[key+k]*a for k, a in [
                                ("linear", 1), ("log", 1), ("charge", 1), ("conductance", 1),
                                ("capacitance", cfg.wc), ("kl", beta), ("mono_post", 12.5),
                                ("mono_prior", 12.5)])
                            self.assertAlmostEqual(r[key+"loss"], expected)
                self.assertEqual(histories[0][:28], histories[1][:28])
                self.assertNotEqual(histories[1][0]["val_loss"], histories[2][0]["val_loss"])
            exp.measure(root, out, cfg, "E2")
            dest = Path(tmp)/"results"
            exp.export([out], dest, widths=("E2",))
            self.assertEqual(len(report.read_rows(dest, "summary.csv")), 3*3*5)
            self.assertEqual(len(report.read_rows(dest, "stages.csv")), 2*3*3)
            self.assertTrue((dest/"report.pdf").is_file())
            trials = exp.dc(root, out, cfg, "fresh", 0, widths=("E2",))
            self.assertEqual(len(trials), 4*33)
            # An accidentally substituted tanh network must not be evaluated as SIREN.
            short = exp.folder(out, "E2", "mono", 1)
            sine = exp.folder(out, "E2", "siren", 1)
            (sine/"final.pt").write_bytes((short/"final.pt").read_bytes())
            with self.assertRaises(ValueError):
                exp.load(out, cfg, "E2", "siren")
