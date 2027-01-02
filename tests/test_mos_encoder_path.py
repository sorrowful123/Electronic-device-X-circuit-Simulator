"""A single fixed process draw across the entire geometry sweep."""
from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import encoder_path as path, curve_vae as cv, process_dc as dc


class EncoderPathTests(unittest.TestCase):
    def test_routes_and_common_endpoints(self):
        routes = path.designs()
        for name in ("direct", "width_first", "length_first"):
            self.assertEqual(routes[name].shape, (201, 2))
            np.testing.assert_allclose(routes[name][[0, -1]], [[10., .55], [20., 1.]])
        np.testing.assert_allclose(routes["width_first"][100], [20., .55])
        np.testing.assert_allclose(routes["length_first"][100], [10., 1.])
        np.testing.assert_allclose(routes["direct"][100], [15., .775])
        np.testing.assert_allclose(routes["local"][:, 0]/routes["local"][:, 1], 10/.55)

    def test_process_is_fixed_and_width_scales_the_entire_curve(self):
        d = dc.draw("full", "test", 0, "P7")
        old = d.copy()
        y = path.currents(d, np.array([[10., .55], [20., .55], [10., .55]]))
        np.testing.assert_array_equal(d, old)
        np.testing.assert_allclose(y[0], dc.labels(d, cv.grid("obs"))[:, 0], rtol=1e-12)
        np.testing.assert_allclose(y[1], 2*y[0], rtol=1e-12)
        np.testing.assert_array_equal(y[0], y[2])
        with self.assertRaises(ValueError):
            path.currents(d, np.array([[0., 1.]]))

    def test_posterior_is_raw_and_deterministic(self):
        model = cv.VAE().double().eval()
        with torch.no_grad():
            model.encoder[-1].weight.zero_()
            model.encoder[-1].bias.copy_(torch.tensor([2., 3., -4., 0., -2., 4.]))
        ck = dict(vae=model.state_dict(), center=torch.zeros(162), scale=torch.ones(162))
        z = path.posterior(ck, np.ones((4, 162)))
        np.testing.assert_allclose(z, np.tile([2., 3., -4., 1., np.exp(-1), np.exp(2)], (4, 1)))
        with self.assertRaises(ValueError):
            path.posterior(ck, np.zeros((2, 162)))

    def test_path_length_counts_backtracking(self):
        self.assertEqual(path.arc(np.array([[0., 0.], [3., 4.], [0., 0.]])).tolist(),
                         [0., 5., 10.])
