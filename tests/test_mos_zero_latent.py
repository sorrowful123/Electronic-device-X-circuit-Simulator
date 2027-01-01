"""Round 32. Distinguish physical, latent and ANN origins."""
from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch experiment")
import torch
from examples.mos_cvae import curve_vae as cv, small_ann as ann, zero_latent as exp


class ZeroLatentTests(unittest.TestCase):
    def test_origins_use_the_saved_training_range_without_clipping(self):
        ck = dict(lo=torch.tensor([-1., -3., 1.]), span=torch.tensor([4., 4., 2.]),
                  prior_mu=torch.tensor([1., -2., 1.5]))
        codes = exp.origins(ck, torch.tensor([2., -1., 2.5]))
        torch.testing.assert_close(codes["raw_zero"], torch.tensor([.25, .75, -.5]))
        torch.testing.assert_close(codes["ann_zero"], torch.zeros(3))
        torch.testing.assert_close(codes["noise_zero"], torch.tensor([.5, .25, .25]))
        torch.testing.assert_close(codes["encoded"], torch.tensor([.75, .5, .75]))
        ck["span"][1] = 0.
        with self.assertRaises(ValueError):
            exp.origins(ck, torch.ones(3))

    def test_nominal_is_group_zero_with_both_process_draws_zero(self):
        pts = np.array([[1., 1.8], [2.9, 1.8], [3.2, 1.8], [3.3, 1.8]])
        ref = exp.nominal(pts)
        np.testing.assert_allclose(ref, ann._size_row(((10., .55), pts))[:, 4:], rtol=1e-12)
        self.assertAlmostEqual((ref[1, 2]-ref[2, 2])*1e6, 39.31445, places=4)
        self.assertGreater(ref[3, 2], ref[2, 2])

    def test_one_nominal_code_per_seed_independent_of_query_bias(self):
        net = cv.VAE().double()
        currents = torch.linspace(1e-11, 1e-3, 162, dtype=torch.float64)
        ck = dict(vae=net.state_dict(), center=torch.full_like(currents, -7.),
                  scale=torch.full_like(currents, 2.))
        mu = exp.encode(ck, currents.numpy())
        torch.testing.assert_close(mu, net.encode((currents.log10()+7.)/2.)[0])
        self.assertFalse(mu.requires_grad)
        self.assertEqual(tuple(mu.shape), (3,))
        with self.assertRaises(ValueError):
            exp.encode(ck, np.zeros(162))
