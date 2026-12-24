"""Validation and payload of the PN lab API."""
import unittest

from gui.pn import solve_pn

CASE = dict(segments=50, na=1e21, nd=1e21, srh=True)


class PNApiTests(unittest.TestCase):
    def test_si_data(self):
        doc = solve_pn(CASE)
        self.assertEqual(doc['units']['current'], 'A/m^2')
        self.assertEqual(len(doc['mid']), 50)
        self.assertEqual(len(doc['x']), 51)
        self.assertEqual(doc['parameters']['na'], 1e21)
        self.assertTrue(doc['parameters']['srh'])
        targets = [p for p in doc['points'] if p['kind'] == 'target']
        self.assertEqual(len(targets), 13)
        self.assertAlmostEqual(targets[0]['current'], -.000255, delta=1e-5)
        self.assertEqual(targets[4]['current'], 0.)
        self.assertGreater(targets[-1]['current'], 200.)
        self.assertTrue(all(len(p["jn"])==50 and len(p["psi"])==51 for p in targets))

    def test_invalid(self):
        for data in [[], {}, dict(CASE, srh=1), dict(CASE, segments=True), dict(CASE, unknown=0),
                     dict(CASE, na=1e19), dict(CASE, nd=1e23), dict(CASE, nd="NaN"),
                     dict(CASE, na=False), dict(CASE, segments=801), dict(CASE, segments=50.)]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                solve_pn(data)
