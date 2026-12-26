"""Finite-gate study. Run separately with python3 -B -m tests.mos2d_convergence."""

import unittest

import numpy as np

from device.mos import EPS_OX
from device.plane import Mesh2D
from device.pn import Q
from examples.mos2d import stack, _device


class EdgeStudy(unittest.TestCase):
    def test_charge_response_inside_and_outside_projection(self):
        s = 12
        x, y, line, mesh = stack(s)
        edges = np.r_[x[0], (x[1:]+x[:-1])/2, x[-1]]
        # Reconstruct rectangular silicon control volumes from grid lines,
        # independently of the solver's material-area accumulator.
        dy = np.diff(y[line.oxide_cells:])
        heights = (np.r_[dy, 0.] + np.r_[0., dy])/2
        for margin in (0, s, 3*s):
            device = _device(mesh, len(x), margin)
            length = device.gate_length
            inside = np.diff(np.clip(edges, -length/2, length/2))
            outside = np.diff(edges)-inside
            self.assertAlmostEqual(inside.sum()/length, 1., places=14)
            for bias in (.675, .9):
                p = device.solve(bias)
                # Independently sum the gate control-surface flux, including
                # the two lateral half-faces picked up by the endpoint nodes.
                top, below = p.psi.reshape(-1, len(x))[:2]
                hox = y[1]-y[0]
                normal = ((top-below)*np.diff(edges))[device.gate].sum()/hox
                lateral = 0.
                if margin:
                    lo, hi = device.gate[[0, -1]]
                    lateral = (hox/2)*((top[lo]-top[lo-1])/(x[lo]-x[lo-1])
                                       + (top[hi]-top[hi+1])/(x[hi+1]-x[hi]))
                    self.assertGreater(lateral, 0.)
                self.assertAlmostEqual(EPS_OX*(normal+lateral)/p.charge, 1., delta=1e-11)
                h = 1e-5
                a = device.solve(bias+h, p)
                b = device.solve(bias-h, p)
                # The fixed acceptor term cancels in the difference.
                response = Q*((a.n-b.n)-(a.p-b.p))/(2*h)
                columns = heights @ response.reshape(-1, len(x))
                under, beyond = (columns @ width/length for width in (inside, outside))
                back = (b.back_charge-a.back_charge)/(2*h*length)
                cap = p.capacitance/length
                self.assertLess(abs((under+beyond+back)/cap-1), 1e-6)
                self.assertLess(abs((a.charge-b.charge)/(2*h*p.capacitance)-1), 1e-6)
                ref = line.solve(bias).capacitance
                if margin:
                    self.assertGreater(beyond, 0.)
                    self.assertLess(under, ref)
                    if bias == .675:
                        self.assertGreater(cap, ref)
                    else:
                        self.assertLess(cap, ref)
                else:
                    self.assertEqual(beyond, 0.)
                    self.assertAlmostEqual(under/ref, 1., delta=1e-6)
                print(f"{length*1e6:g} um {bias:g} V: under {under:.9g}, outside {beyond:.9g}, "
                      f"back {back:.3g}, sum {under+beyond+back:.9g}, 1D {ref:.9g} F/m²")

    def test_wider_insulating_domain(self):
        # Keep every existing node. Add one micron per side outside the gates.
        s = 12
        x, y, line, mesh = stack(s)
        extended = np.r_[np.linspace(-2e-6, x[0], s+1)[:-1], x, np.linspace(x[-1], 2e-6, s+1)[1:]]
        wide = Mesh2D.rectangles(extended, y, [[r]*(len(extended)-1) for r in line.mesh.regions])
        for margin in (s, 3*s):
            a = _device(mesh, len(x), margin)
            b = _device(wide, len(extended), margin+s)
            self.assertEqual(a.gate_length, b.gate_length)
            for bias in (.675, .9):
                difference = abs(b.solve(bias).capacitance/a.solve(bias).capacitance - 1.)
                self.assertLess(difference, 1e-6)
                print(f"{a.gate_length*1e6:g} um {bias:g} V: relative C change {difference:.3g}")


if __name__ == "__main__":
    unittest.main()
