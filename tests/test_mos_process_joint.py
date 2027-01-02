"""Direct electrical training with the same samples and ANN as round 33."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import process_joint as pj, process_study as ps, small_ann as ann


class ProcessJointTest(unittest.TestCase):
    def test_no_curve_decoder_and_identical_draw_stream(self):
        net = pj.model(21)
        self.assertEqual(sum(t.numel() for t in net.parameters()), 83270 + 3991)
        self.assertEqual(net.decoder.ann[-1].out_features, 1)
        def indices():
            return [torch.randint(n, (256,)) for _ in range(2) for n in (160, 648)]
        rows = indices()
        baseline = ann.initial("device", "30x5", 21, "cpu")
        torch.testing.assert_close(rows, indices(), atol=0., rtol=0.)
        torch.testing.assert_close(net.decoder.state_dict(), baseline.state_dict(), atol=0., rtol=0.)

    def test_train_and_resume_without_curve_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = (root, "smoke", "P7", 21)
            ps._prepare((ps.folder(root, "P7"), "smoke", "P7"))
            raw = ps.read(ps.folder(root, "P7"), "smoke", "P7")
            raw = {k: v for k, v in raw.items() if k.startswith(("train_", "val_")) and "card" not in k}
            path = pj.fit(*args, raw)
            net, ck = pj.restore(*args)
            self.assertFalse((ps.folder(root, "P7")/"curves01").exists())
            self.assertEqual(ck["points"], 648)
            self.assertEqual(ck["history"][-1]["step"], 4)
            np.testing.assert_allclose(ck["center"], np.log10(raw["train_obs"]).mean(0))
            self.assertAlmostEqual(ck["scale_S"], np.sqrt(np.mean(raw["train_gds"]**2)))
            original = pj.model(21)
            for sl in (slice(0, 3), slice(3, 6)):
                self.assertFalse(torch.equal(net.encoder[-1].weight[sl], original.encoder[-1].weight[sl]))
            self.assertFalse(torch.equal(net.decoder.ann[0].weight, original.decoder.ann[0].weight))
            stamp = path.stat().st_mtime_ns
            pj.fit(*args, raw)
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            torch.save(dict(ck, group="P2"), path)
            with self.assertRaises(ValueError):
                pj.restore(*args)

    def test_paired_report_fixed_codes_and_held_out_metrics(self):
        import csv
        from examples.mos_cvae import process_joint_report as report
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ps.run(root, "smoke", (21,), ("P4",), 1)
            pj._run((root, "smoke", "P4", 21, "cpu"))
            out = root/"results"
            report.evaluate(root, out, "smoke", (21,), ("P4",))
            with (out/"scores.csv").open() as f:
                scores = {(r["method"], r["sweep"]): int(r["count"]) for r in csv.DictReader(f)}
            for mode in ("two", "joint"):
                self.assertEqual(scores[mode, "probe"], 536)
                self.assertEqual(scores[mode, "random"], 32)
                self.assertEqual(scores[mode, "high"], 2*17)
            with np.load(out/"signals.npz") as result:
                for mode in ("two", "joint"):
                    self.assertEqual(result[f"P4_{mode}_21"].shape, (2, 268, 3))
                    np.testing.assert_array_equal(result[f"P4_{mode}_21"][:, 134, 0], 0.)
                net, ck = pj.restore(root, "smoke", "P4", 21)
                raw = ps.read(ps.folder(root, "P4"), "smoke", "P4")
                obs = torch.from_numpy(raw["test_obs"][..., 0])
                z = net.codes((obs.log10()-ck["center"])/ck["std"])
                point = torch.from_numpy(result["bias"][120:121])
                with torch.no_grad():
                    current = net.decoder(point, z[:1]).item()
                self.assertAlmostEqual(result["P4_joint_21"][0, 120, 0], current, places=13)
            with (out/"posterior.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            for mode in ("two", "joint"):
                subset = [r for r in rows if r["method"] == mode]
                self.assertEqual(sorted(int(r["rank"]) for r in subset), [1, 2, 3])
                for r in subset:
                    self.assertGreaterEqual(float(r["delta_gds_uS"]), 0.)
                    self.assertTrue(np.isfinite(float(r["clamped_gds_r2"])))

    def test_common_and_device_error_partition(self):
        from examples.mos_cvae.process_joint_report import decompose
        err = np.array([[1., 5.], [3., 3.]])*1.e-6
        result = decompose(err)
        self.assertAlmostEqual(result["bias_rms_uS"], np.sqrt(10.))
        self.assertAlmostEqual(result["device_rms_uS"], 1.)
        self.assertAlmostEqual(result["bias_fraction"], 10./11.)
        self.assertEqual(decompose(err*0.)["bias_fraction"], 0.)

    def test_viewer_embeds_the_full_sweeps_in_si(self):
        from examples.mos_cvae.process_joint_plots import viewer
        import json
        with TemporaryDirectory() as temp:
            p = Path(temp)
            sample = np.arange(268*3).reshape(1, 268, 3)/100.
            np.savez(p/"signals.npz", P7_joint_21=sample)
            viewer(p)
            text = (p/"Direct35.html").read_text(encoding="utf-8")
            payload = text.split('<script type="application/json" id="signals">')[1].split("</script>")[0]
            np.testing.assert_allclose(json.loads(payload)["P7_joint_21"], sample, rtol=1.e-6)
            self.assertNotIn("script src=", text)

    def test_plot_averages_devices_before_combining_seeds(self):
        from examples.mos_cvae.process_joint_plots import curves
        data = {"P2_ref": np.full((2, 1, 3), 4.)}
        for mode in ("two", "joint"):
            for k, values in enumerate(((0., 0.), (0., 20.), (6., 6.))):
                data[f"P2_{mode}_{k}"] = np.tile(np.array(values)[:, None, None], (1, 1, 3))
        ref, two, joint = curves(data, "P2", (0, 1, 2))
        np.testing.assert_array_equal(ref, np.full((1, 3), 4.))
        np.testing.assert_array_equal(two[:, 0, 0], (0., 10., 6.))
        np.testing.assert_array_equal(joint, two)
