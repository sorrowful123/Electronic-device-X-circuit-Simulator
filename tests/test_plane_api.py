"""Device Lab mesh contract and independent integral checks."""

import json
import math
import unittest

import numpy as np
from scipy.integrate import quad

from examples.parallel_plate import DEFAULT_MESH, read_plate, solve
from gui.plane import solve_plane


def plate():
    return json.loads(DEFAULT_MESH.read_text(encoding='utf-8'))


class PlaneApiTests(unittest.TestCase):
    def test_original_benchmark_both_orientations(self):
        for sigma in (-2e-5, 0, 2e-5):
            data = plate()
            data['boundaries'][2]['value'] = sigma
            original = solve(read_plate(data))
            for vertical in (False, True):
                if vertical:
                    data['x'], data['y'] = data['y'], data['x']
                    data['cells'] = np.transpose(data['cells']).tolist()
                    for edge in data['boundaries']:
                        edge['grid']['axis'] = 'x'
                        edge['points'] = [p[::-1] for p in reversed(edge['points'])]
                result = solve_plane(data)
                np.testing.assert_allclose(result['phi'], original.phi.T if vertical else original.phi,
                                           rtol=0, atol=1e-11)
                field = result['ex' if vertical else 'ey']
                np.testing.assert_allclose(field, original.field.T if vertical else original.field,
                                           rtol=0, atol=1e-6)
                np.testing.assert_allclose([e['charge'] for e in result['electrodes']],
                                           original.charges, rtol=0, atol=1e-21)
                self.assertLess(abs(result['balance']), 1e-21)
                self.assertLess(result['residual'], 1e-21)

    def test_thin_layer_and_sheet(self):
        for n in (5, 10):
            d = plate()
            m = 4 if n == 5 else 8
            d['x'] = np.linspace(0, 2, m+1).tolist()
            d['y'] = [4., *np.linspace(4.003, 4.008, n+1).tolist(), 5.]
            d['cells'] = [[r]*m for r in [3]+[4]*n+[3]]
            for e, j in zip(d['boundaries'], (0, n+2, 1)):
                e['grid'].update(index=j, last=m)
                e['points'] = [[x, d['y'][j]] for x in (0, 2)]
            result = solve_plane(d)
            self.assertAlmostEqual(result['sheet'], 4e-11, delta=1e-24)
            self.assertAlmostEqual(result['lengths']['0/直線'], 2e-6)
            self.assertEqual(result['interfaceEdges'], 2*m)
            self.assertAlmostEqual(result['phi'][n+1][0]-result['phi'][1][0],
                                   -sum(row[0] for row in result['ey'][1:n+1])*5e-9/n)

    def test_disjoint_equal_material_regions_and_clipped_gaussian(self):
        def integral(lo, hi, centre):
            return quad(lambda t: math.exp(-.5*((t-centre)/.5)**2), lo, hi)[0]
        for m in (3, 12):
            d = plate()
            d['regions']['1'].update(material='SiO₂', rho=-2)
            d['regions']['2'].update(material='SiO₂')
            d['source'].update(cx=1., cy=.2, amp=3., scale=7., xmin=.43)
            d['x'] = np.linspace(0, 3, m+1).tolist()
            d['cells'] = [[1]*(m//3)+[4]*(m//3)+[2]*(m//3)]*16
            for edge in d['boundaries']:
                edge['grid']['last'] = m
            result = solve_plane(d)
            expected = (-4+21*integral(.43, 1, 1)*integral(-1, 1, .2))*1e-12
            self.assertAlmostEqual(result['body'], expected, delta=1e-24)
            self.assertIsNone(result['capacitance'])
            d['source']['xmin'] = 2.
            self.assertIn('空', solve_plane(d)['warning'])
            d['cells'] = [[2]*m]*16
            with self.assertRaisesRegex(ValueError, '區域 A'):
                solve_plane(d)

    def test_reject_ambiguous_geometry_or_units(self):
        for change in (lambda d: d.update(unit='m'), lambda d: d.update(order='xy'),
                       lambda d: d.update(sampled=True), lambda d: d.update(curved=True),
                       lambda d: d['cells'][0].pop(), lambda d: d['cells'][0].__setitem__(0, 0),
                       lambda d: d['regions']['3'].update(material='Si'),
                       lambda d: d['regions']['3'].update(material='Cu'),
                       lambda d: d['regions']['3'].update(epsr=-1),
                       lambda d: d['boundaries'][0]['grid'].update(first=1),
                       lambda d: d['boundaries'][0]['grid'].update(first=False),
                       lambda d: d['boundaries'][0].update(unit='mV'),
                       lambda d: d['boundaries'][0].update(points=[[0,-1],[2.99,-1]]),
                       lambda d: d['boundaries'].append(d['boundaries'][1]),
                       lambda d: d['source'].update(amp=1),
                       lambda d: d['source'].update(sigma=0),
                       lambda d: d['x'].__setitem__(1, 0)):
            d = plate()
            change(d)
            with self.subTest(change=change), self.assertRaises(ValueError):
                solve_plane(d)
        d = plate()
        d['regions']['3'].update(material='Si', fixed=True)
        self.assertTrue(np.isfinite(solve_plane(d)['phi']).all())
