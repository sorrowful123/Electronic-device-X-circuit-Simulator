"""Contact crowding on the 4 × 1 µm silicon strip. Run python3 -m tests.pn2d_convergence."""

import unittest

import numpy as np

from device.dd2d import Silicon2D
from device.plane import Segment, solve
from device.pn import MU_N, MU_P, NI, Q
from examples.pn2d import junction


def vertical_metrics(device, current):
    """Peak |Jy|, fixed-window mean |Jy| and signed flux at the tip, in SI."""
    (x, y), (u, v) = np.asarray(device.mesh.points)[device.edges].transpose(1, 2, 0)
    vertical = x == u
    # Both example meshes number each column from bottom to top. On
    # staggered columns the end intervals are shorter than the pitch.
    assert np.all(v[vertical] > y[vertical])
    pitch = np.min(x[vertical & (x > 0)])
    side, bottom = 200e-9, 500e-9
    width = np.maximum(0., np.minimum(x+pitch/2, side) - np.maximum(x-pitch/2, 0.))
    height = np.maximum(0., np.minimum(v, bottom+side) - np.maximum(y, bottom))
    area = (width*height)[vertical]
    np.testing.assert_allclose(area.sum(), side**2, rtol=1e-12, atol=0.)
    jy = abs(current[vertical])
    tip, = np.flatnonzero(vertical & (device.edges[:, 0] == device.anode[-1]))
    return jy.max(), (jy @ area)/side**2, current[tip]*device.faces[tip]


class ContactStudy(unittest.TestCase):
    def test_fixed_window_excludes_slopes_and_clips_end_columns(self):
        for triangles in (False, True):
            d = junction(40, 10, partial=True, triangles=triangles)
            (x, y), (u, v) = np.rint(np.array(d.mesh.points)[d.edges]*1e9).transpose(1, 2, 0)
            # A 200 nm square. Outer columns own 50 nm each. The middle
            # column contributes 100 nm × 200 nm, even when staggered in y.
            density = np.where(x == u, 0., 1000.)
            density[(x == u) & (x == 0) & (y == 500)] = 8.
            density[(x == u) & (x == 200) & (v == 700)] = -4.
            density[(x == u) & (x == 100) & (y >= 400) & (y < 800)] = -2.
            density[(x == u) & (x == 300)] = 6.
            peak, mean, tip = vertical_metrics(d, density)
            self.assertEqual(peak, 8.)
            self.assertAlmostEqual(mean, 2.5)
            self.assertAlmostEqual(tip*1e9, 300. if triangles else 400.)

    def test_uniform_doping_reduces_to_laplace_with_the_same_contacts(self):
        # Constant neutral carrier densities make the SG current ohmic.
        # Independent continuum shape factor of this half-contact strip:
        # see SDR-0002 for its derivation from a conformal map.
        exact = 0.2369311389888171
        holes = 5e20 + np.hypot(5e20, NI)
        sigma = Q*(MU_P*holes + MU_N*NI**2/holes)
        last_error = float("inf")
        for ny in (10, 20, 40, 80):
            d = junction(4*ny, ny, partial=True)
            contacts = [Segment("a", "potential", 1., tuple(d.anode)),
                        Segment("b", "potential", 0., tuple(d.cathode))]
            ref = solve(d.mesh, {"P": 1., "N": 1.}, contacts)
            error = abs(ref.capacitance/exact - 1)
            self.assertLess(error, last_error)
            last_error = error
            if ny <= 20:
                slab = Silicon2D(d.mesh, {"P": -1e21, "N": -1e21},
                                 d.anode, d.cathode, srh=True)
                eq = op = slab.equilibrium()
                for k in range(1, 9):
                    op = slab.solve_bias(op, k/20)
                np.testing.assert_allclose((op.psi-eq.psi)/.4, ref.phi, atol=1e-10, rtol=0.)
                self.assertAlmostEqual(op.currents[0]/(.4*sigma), ref.capacitance, delta=1e-10)
            print(f"Laplace  ny={ny:2d}   factor={ref.capacitance:.10f}   error={error:.4%}",
                  flush=True)
        self.assertLess(last_error, .002)

    def test_rectangular_contact(self):
        self._check_contact(triangles=False)

    def test_staggered_contact(self):
        self._check_contact(triangles=True)

    def _check_contact(self, *, triangles):
        results = []
        for ny in (10, 20, 40, 80):
            d = junction(4*ny, ny, partial=True, triangles=triangles)
            p = d.equilibrium()
            i, j = d.edges.T
            left = (np.asarray(d.mesh.points)[:, 0] < 2e-6).astype(int)
            for k in range(1, 9):
                p = d.solve_bias(p, k/20)
                cut = (left[i]-left[j]) @ (d.faces*(p.jn+p.jp))
                self.assertGreater(p.currents[0], 0.)
                self.assertAlmostEqual(cut, p.currents[0], delta=1e-14)
                self.assertAlmostEqual(sum(p.currents), 0., delta=1e-14)
            peak, mean, tip = vertical_metrics(d, p.jn+p.jp)
            self.assertGreater(tip, 0.)
            self.assertGreater(peak, mean)
            results.append((p.currents[0], mean, peak, tip))
            print(f"{'tri' if triangles else 'rect'}  ny={ny:2d}   I={p.currents[0]*1e6:.4f} µA/m"
                  f"   mean={mean:.3f}   peak={peak:.3f} A/m²   tip={tip*1e6:.4f} µA/m", flush=True)
        # Study-specific checks. An integrated quantity can settle even
        # as the largest sample approaches a mixed-boundary singularity.
        current, means, peaks, tips = np.array(results).T
        self.assertLess(abs(current[-1]/current[-2]-1), .005)
        self.assertLess(abs(means[-1]/means[-2]-1), .02)
        self.assertTrue(np.all(np.diff(peaks) > 0))
        self.assertTrue(np.all(np.diff(tips) < 0))
        self.assertAlmostEqual(peaks[-1]/peaks[-2], np.sqrt(2), delta=.10)


if __name__ == "__main__":
    unittest.main()
