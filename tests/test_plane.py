"""Cross-topology checks use different numbers of unknowns and one set of contacts."""

import unittest

import numpy as np
from scipy.constants import epsilon_0

from device.plane import Mesh2D, Segment, solve


def triangulate(grid):
    points, cells, regions = list(grid.points), [], []
    for nodes, region in zip(grid.cells, grid.regions):
        centre = len(points)
        points.append(np.mean([points[i] for i in nodes], axis=0))
        for a, b in zip(nodes, nodes[1:] + nodes[:1]):
            cells.append((a, b, centre))
            regions.append(region)
    return Mesh2D(points, cells, regions)


def plates(n, half=False):
    m = 3*n
    x, y = np.arange(m+1)*1e-6/n, np.arange(-n, n+1)*1e-6/n
    mesh = Mesh2D.rectangles(x, y, [[k]*m for k in ('L', 'H') for _ in range(n)])
    offset = 2*n*(m+1)
    i = m//4 if half else 0
    return mesh, [Segment('bottom', 'potential', 0., tuple(range(m+1))),
                  Segment('top', 'potential', 1., tuple(range(offset+i, offset+m+1-i)))]


EPS = {'L': 3.9*epsilon_0, 'H': 7.5*epsilon_0}


class PlaneTests(unittest.TestCase):
    def test_edge_chain_allows_only_unambiguous_roundoff(self):
        x = np.linspace(0, 3, 25)*1e-6
        mesh = Mesh2D.rectangles(x, [0., 1.e-6], [['A']*24])
        self.assertEqual(mesh.edge_chain((2.5e-6, 0.), (3.e-6, 0.)), tuple(range(20, 25)))
        with self.assertRaises(ValueError):
            mesh.edge_chain((2.500000001e-6, 0.), (3.e-6, 0.))
        tiny = Mesh2D.rectangles([1., 1.+4e-16, 2.], [0., 1.], [['A']*2])
        with self.assertRaises(ValueError):
            tiny.edge_chain((1.+2e-16, 0.), (2., 0.))

    def test_marked_interface_on_transition_template(self):
        # Two fine rectangles on the left, ABW, BCW and CDW on the right.
        points = [(0, 0), (0, .5), (0, 1), (.5, 0), (.5, .5), (.5, 1),
                  (1, 0), (1, .5), (1, 1), (2, 0), (2, 1)]
        cells = [(0, 3, 4, 1), (1, 4, 5, 2), (3, 6, 7, 4), (4, 7, 8, 5),
                 (6, 9, 7), (9, 10, 7), (10, 8, 7)]
        mixed = Mesh2D(points, cells, ['A']*4+['B']*3)
        regular = Mesh2D.rectangles([0, 1, 2], [0, 1], [['A', 'B']])
        for mesh in (regular, mixed):
            chain = mesh.edge_chain((1, 1), (1, 0), interface=('A', 'B'))
            self.assertEqual(len(chain), 3 if mesh is mixed else 2)
            solution = solve(mesh, {'A': 1, 'B': 2}, [
                Segment('low', 'potential', 0, mesh.edge_chain((0, 0), (0, 1))),
                Segment('high', 'potential', 1, mesh.edge_chain((2, 0), (2, 1))),
                Segment('join', 'surfaceCharge', .25, chain)])
            # (1+2) V_interface = 2 + sigma
            np.testing.assert_allclose(solution.phi, np.interp(np.array(mesh.points)[:, 0],
                                       [0, 1, 2], [0, .75, 1]), atol=1e-13, rtol=0)
            self.assertAlmostEqual(solution.sheet, .25)
            self.assertAlmostEqual(solution.balance, 0.)
            with self.assertRaises(ValueError):
                mesh.edge_chain((0, 0), (0, 1), interface=('A', 'B'))
            with self.assertRaises(ValueError):
                mesh.edge_chain((1, .001), (1, 1))
        with self.assertRaises(ValueError):
            mixed.edge_chain((.5, 0), (2, 1))

    def test_one_sheet_two_sides_one_potential(self):
        grid, bc = plates(4)
        for mesh in (grid, triangulate(grid)):
            self.assertEqual(len(mesh.interfaces), 12)
            shared = set(mesh.region_vertices['L']).intersection(mesh.region_vertices['H'])
            self.assertEqual(shared, set(range(52, 65)))
            self.assertAlmostEqual(sum(mesh.areas), 6e-12, delta=1e-24)
            for sigma in (-2e-5, 0., 2e-5):
                sheet = Segment('join', 'surfaceCharge', sigma, tuple(range(64, 51, -1)))
                result = solve(mesh, EPS, bc + [sheet])
                a, b = (1e-6/e for e in EPS.values())
                d = (-1 - sigma*b)/(a+b)
                y = np.array(mesh.points)[:, 1]
                np.testing.assert_allclose(result.phi, np.interp(y, [-1e-6, 0, 1e-6], [0, -d*a, 1]),
                                           rtol=0, atol=1e-12)
                np.testing.assert_allclose([e.charge for e in result.electrodes],
                                           [3e-6*d, -3e-6*(d+sigma)], rtol=0, atol=1e-21)
                self.assertAlmostEqual(result.sheet, sigma*3e-6, delta=1e-24)
                self.assertLess(abs(result.balance), 1e-21)
                self.assertEqual(result.capacitance is None, sigma != 0)

    def test_partial_plate(self):
        values = []
        for n in (16, 32, 64):
            mesh, bc = plates(n, half=True)
            result = solve(mesh, EPS, bc)
            phi = result.phi.reshape(2*n+1, 3*n+1)
            np.testing.assert_allclose(phi, phi[:, ::-1], atol=1e-9, rtol=0)
            self.assertLess(abs(result.balance), 2e-8*result.capacitance)
            field = np.array(np.gradient(-phi, 1e-6/n))[:, 3*n//2]
            self.assertGreater(abs(field[1, n//2]), 1)
            self.assertAlmostEqual(field[1, n//2], -field[1, 5*n//2], delta=1e-5)
            values.append((result.capacitance, field[:, n//2]))
            if n == 16:
                other = solve(triangulate(mesh), EPS, bc)
                self.assertAlmostEqual(other.capacitance/result.capacitance, 1, delta=.03)
        (q, e), (fine_q, fine_e) = values[-2:]
        self.assertLess(abs(q/fine_q-1), .03)
        self.assertLess(np.linalg.norm(e-fine_e)/np.linalg.norm(fine_e), .03)

    def test_manufactured_poisson_and_mixed_boundaries(self):
        errors = []
        for n in (8, 16, 32):
            t = np.arange(n+1)/n
            mesh = Mesh2D.rectangles(t, t, [['A']*n]*n)
            ids = np.arange((n+1)**2).reshape(n+1, n+1)
            sides = [tuple(v) for v in (ids[:, 0], ids[:, -1], ids[0], ids[-1])]
            linear = solve(mesh, {'A': 1}, [Segment(str(i), 'potential', i, v)
                                            for i, v in enumerate(sides[:2])])
            np.testing.assert_allclose(linear.phi, np.tile(t, n+1), rtol=0, atol=1e-10)
            zero = [Segment(str(i), 'potential', 0, v) for i, v in enumerate(sides)]
            s = np.sin(np.pi*t)
            exact = np.outer(s, s).ravel()
            integral = -np.diff(np.cos(np.pi*np.r_[0, (t[:-1]+t[1:])/2, 1]))
            result = solve(mesh, {'A': 1}, zero, 2*np.outer(integral, integral).ravel())
            self.assertEqual(len(result.electrodes), 1)
            self.assertAlmostEqual(result.electrodes[0].charge, -8.)
            # Exact square-cell integration cancels the stencil error for this mode.
            np.testing.assert_allclose(result.phi, exact, atol=1e-12, rtol=0)
            # Independently check order with lumped nodal quadrature.
            result = solve(mesh, {'A': 1}, zero, 2*np.pi**2*exact*mesh.areas)
            errors.append(np.sqrt(np.dot(mesh.areas, (result.phi-exact)**2)))
        self.assertGreater(np.log2(errors[-2]/errors[-1]), 1.8)

    def test_electrode_touches_and_invalid_edges(self):
        mesh = Mesh2D.rectangles(range(3), range(3), [['A']*2]*2)
        bottom = Segment('b', 'potential', 0, (0, 1, 2))
        mid = Segment('m', 'potential', 1, (3, 4, 5))
        top = Segment('t', 'potential', 0, (6, 7, 8))
        result = solve(mesh, {'A': 1}, [bottom, mid, top])
        self.assertAlmostEqual(result.electrodes[1].charge, 4)
        self.assertIsNone(result.capacitance)
        for conditions in ([], [bottom, bottom],
                           [bottom, Segment('x', 'potential', 1, (0, 3))],
                           [bottom, Segment('x', 'surfaceCharge', 1, (3, 5))],
                           [bottom, Segment('x', 'surfaceCharge', 1, (6, 7))],
                           [bottom, mid, Segment('x', 'surfaceCharge', 1, (5, 4))],
                           [bottom, Segment('x', 'potential', 0, (3, 4, 7))]):
            with self.subTest(conditions=conditions), self.assertRaises(ValueError):
                solve(mesh, {'A': 1}, conditions)
        with self.assertRaises(ValueError):
            Mesh2D([(0, 0), (3, 0), (1, .1)], [(0, 1, 2)], ['A'])
