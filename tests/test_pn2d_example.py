"""The 2D demonstration keeps unresolved targets and independent cut checks."""

import json
import unittest

import numpy as np

from examples.pn2d import junction, scan


class ExampleTests(unittest.TestCase):
    def test_tiny_bias_still_solves_the_coupled_equations(self):
        d = junction(12, 4)
        eq = d.equilibrium()
        normal = d.solve_bias(eq, 1e-8)
        tiny = d.solve_bias(eq, 1e-10)
        self.assertGreater(tiny.iterations, 0)
        self.assertGreater(tiny.currents[0], 0.)
        self.assertAlmostEqual(tiny.currents[0]*100/normal.currents[0], 1., places=5)

    def test_oblique_mesh_and_midplane_current(self):
        d = junction(12, 4, partial=True, triangles=True)
        i, j = d.edges.T
        xy = np.asarray(d.mesh.points)
        self.assertTrue(np.any(np.all(xy[i] != xy[j], axis=1)))
        rows = scan(d, (-.05, .05))
        self.assertEqual([r['bias_V'] for r in rows], [0., -.05, .05])
        self.assertEqual([r['status'] for r in rows], ['ok']*3)
        for row in rows:
            self.assertAlmostEqual(row['anode_A_m'], row['cut_A_m'], delta=1e-14)
            self.assertAlmostEqual(row['cathode_A_m'], -row['cut_A_m'], delta=1e-14)
        self.assertLess(rows[1]['anode_A_m'], 0.)
        self.assertGreater(rows[2]['anode_A_m'], 0.)
        json.dumps(rows, allow_nan=False)

    def test_reject_unusable_geometry_and_report_failure(self):
        for nx, ny in [(7, 4), (8, 3), (0, 2), (40, 2)]:
            with self.assertRaises(ValueError):
                junction(nx, ny, triangles=True)
        d = junction(8, 2)
        rows = scan(d, (-.05, .05, .1), max_iterations=0)
        self.assertEqual([r['status'] for r in rows], ['ok', 'failed', 'failed', 'skipped'])
        self.assertIn('reason', rows[1])
        self.assertNotIn('anode_A_m', rows[-1])
