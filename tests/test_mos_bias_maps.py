"""V1.1 minus reconstruction, with independent calibration and evaluation devices."""
from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch

from examples.mos_cvae import bias_maps as maps, single_device as exp


class MapTests(unittest.TestCase):
    def test_grid_axes_and_two_distinct_body_biases(self):
        grid = maps.biases()
        plane = grid[:67**2].reshape(67, 67, 4)
        np.testing.assert_allclose(plane[2, 24], [1.2, .1, .5, exp.data.T0])
        np.testing.assert_allclose(plane[50, 56], [2.8, 2.5, .5, exp.data.T0])
        np.testing.assert_allclose(grid[67**2], [1.2, .1, 0., exp.data.T0])
        self.assertTrue(np.all(grid[-67:, 1] == 1.525))
        self.assertEqual(len(np.unique(grid, axis=0)), len(grid))

    def test_statistics_keep_sign_and_device_spread_separate(self):
        delta = np.zeros((2, 4, 5, 3))
        delta[0] = [1., 2., -1.]
        delta[1] = [3., 2., -1.]
        stats = maps.statistics(delta)
        np.testing.assert_allclose(stats[0, 0], [2., 2., -1., np.sqrt(2)])
        self.assertEqual(stats.shape, (4, 5, 4))
        self.assertAlmostEqual(maps.bias_share(delta[..., 0]), .8)
        self.assertEqual(maps.bias_share(delta[..., 1]), 1.)
        self.assertEqual(maps.bias_share(np.zeros((2, 5))), 0.)

    def test_seed_pooling_does_not_count_seed_offsets_as_device_spread(self):
        runs = np.array([[10., 1., -1., 3.], [-10., 1., -1., 4.]])
        np.testing.assert_allclose(maps.aggregate(runs), [0., 1., -1., np.sqrt(12.5)])

    def test_reference_map_excludes_calibration_and_non_grid_points(self):
        refs = np.ones((10, len(maps.biases()), 3))
        refs[:8] = 123.
        refs[:, 67**2:] = -5.
        refs[9, 67+2, 2] = 11.
        ref = maps.reference_mean(refs)
        self.assertEqual(ref.shape, (67, 67, 3))
        self.assertEqual(ref[1, 2, 2], 6.)
        self.assertEqual(ref[2, 1, 2], 1.)

    def test_local_fit_uses_only_calibration_current_and_drain_axis(self):
        g, d = np.meshgrid(maps.AXIS, maps.AXIS)
        current = 3*g + (1+g)*d - 2*d**2
        cal = np.stack([current+1., current-1.])
        slope, probe = maps.local_fit(cal)
        np.testing.assert_allclose(slope, (1+g-4*d)[2:-2], atol=1e-11)
        np.testing.assert_allclose(probe, 1+maps.AXIS-4*1.525, atol=1e-11)

    def test_fixed_latent_derivatives_match_finite_differences(self):
        net = exp.build("D", "Vgm", 21).eval()
        z = torch.ones((2, 4), dtype=torch.float64)
        c = torch.tensor([[0., -.6], [0., -.5]], dtype=z.dtype)
        pts = maps.biases()[[0, 14, 120, -1]]
        y = maps.predict(net, z, c, pts, chunk=2)
        self.assertEqual(y.shape, (2, 4, 3))
        np.testing.assert_allclose(y[:, :2, 0], 0.)
        for axis in (0, 1):
            dv = np.eye(4)[axis]*1.e-5
            pos = maps.predict(net, z, c, pts+dv)
            neg = maps.predict(net, z, c, pts-dv)
            np.testing.assert_allclose((pos-neg)[:, :, 0]/2.e-5, y[:, :, axis+1],
                                       atol=1.e-11, rtol=1.e-6)

    def test_evaluation_never_calibrates_on_test_devices(self):
        # With a common calibration slope of -2 uS and raw gds = 1 uS,
        # the correction would introduce negative gds even at unseen voltages.
        grid = maps.biases()
        target = np.zeros((4, len(grid), 3))
        target[:, :, 2] = 2e-6
        outputs = target.copy()
        outputs[:2, :, 0] = 2e-6*grid[:, 1]
        outputs[2:, :, 0] = 7e-6*grid[:, 1]
        outputs[2:, :, 2] = 1e-6
        fields, _, rows = maps.measure({}, target, outputs, ncal=2)
        np.testing.assert_allclose(fields[..., 2], 1e-6)
        self.assertEqual([r["points"] for r in rows], [2*63*67, 2*67])
        for r in rows:
            self.assertAlmostEqual(r["corrected_S"], 3e-6, delta=1e-16)
            self.assertEqual(r["raw_negative"], 0)
            self.assertEqual(r["corrected_negative"], r["points"])
