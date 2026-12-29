"""DC nMOS refinement must preserve geometry, transport and voltage references."""
import unittest
import numpy as np

from device.nmos import NMOS, ND, DEPTH
from device.mos import NA
from device.pn import NI
from device.pn_solver import ConvergenceError


class AdaptiveTests(unittest.TestCase):
    def make(self, **kw):
        from device.nmos_adaptive import AdaptiveNMOS
        return AdaptiveNMOS(**kw)

    def geometry(self, d):
        si = np.asarray(d.mesh.points)
        stack = np.asarray(d.stack.points)
        np.testing.assert_array_equal(stack[d.offset:], si)
        np.testing.assert_allclose(stack[d.gate[[0, -1]]]*1e9, [[-250, -5], [250, -5]], atol=1e-10)
        for side, nodes in [(-500, d.source), (500, d.drain)]:
            np.testing.assert_allclose(si[nodes, 0]*1e9, side)
            np.testing.assert_allclose(si[nodes[[0, -1]], 1]*1e9, [0, 40])
        np.testing.assert_allclose(si[d.body, 1], 2e-6, atol=1e-18)
        self.assertEqual(si[d.center].tolist(), [0., 0.])
        self.assertAlmostEqual(d.mesh.areas.sum()/2e-12, 1., places=12)
        integral = ND*(500e-9*DEPTH)-NA*(2e-12-500e-9*DEPTH)
        self.assertAlmostEqual((d.doping@d.mesh.areas)/integral, 1., places=11)
        self.assertTrue((d.faces>0).all())

    def test_geometry_and_stale_states(self):
        a = self.make()
        d = a.device
        self.assertIsInstance(d, NMOS)
        self.geometry(d)
        p = d.equilibrium(.9)
        np.testing.assert_allclose(p.n*p.p, NI**2, rtol=3e-14)
        trial = a.refine(p, a.mark(p))
        self.geometry(trial.device)
        self.assertGreater(len(trial.initial), len(p.state))
        with self.assertRaises(ValueError):
            a.mark(p)
        self.geometry(d)
        q = trial.solve()
        np.testing.assert_array_equal(q.currents, [0.]*4)
        np.testing.assert_allclose(q.psi, trial.device.equilibrium(.9).psi, atol=1e-9)

    def test_biased_restart_and_direct_solution(self):
        a = self.make(mode='center')
        d = a.device
        point = d.solve(d.equilibrium(.9), .9, .05)
        saved = point.state.copy()
        trial = a.refine(point, a.mark(point))
        self.geometry(trial.device)
        with self.assertRaises(ConvergenceError):
            trial.solve(max_iterations=0)
        warm = trial.solve()
        d2 = trial.device
        cold = d2.solve(d2.equilibrium(.9), .9, .05)
        np.testing.assert_allclose(warm.psi, cold.psi, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(warm.currents, cold.currents, atol=1e-12, rtol=1e-7)
        np.testing.assert_array_equal(point.state, saved)
        self.assertLess(abs(sum(warm.currents)), 1e-10)
        self.assertGreater(warm.currents[0], 0.)
        self.assertLess(warm.residual, 1e-10)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.make(mode='other')
        with self.assertRaises(ValueError):
            self.make(length_um=True)

    def test_indicator_and_benchmark(self):
        from examples.nmos_adaptive import run_case
        a = self.make()
        p = a.device.equilibrium(.9)
        base = set(a.mark(p, depth_nm=0))
        self.assertTrue(base < set(a.mark(p, depth_nm=20)))
        with self.assertRaises(ValueError):
            a.mark(p, depth_nm=-1)
        rows = run_case(.9, 'layer', rounds=1)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]['marked'], rows[0]['remaining'])
        self.assertGreater(rows[1]['vertices'], rows[0]['vertices'])
        self.assertLess(abs(rows[1]['cut_error']), 1e-10)
        self.assertEqual(rows[1]['equilibrium_iterations'], 0)
        self.assertAlmostEqual(run_case(.9, 'L1')[0]['Id'], 2.580582, places=5)

    def test_independent_whole_mesh_assembly(self):
        from device.dd2d import _SiliconBox
        from device.plane import Mesh2D
        from device.pn import EPS

        a = self.make()
        p = a.device.equilibrium(.9)
        d = a.refine(p, a.mark(p)).device
        cells = [tri for patch in a.box.patches.values() for tri in patch.cells]
        xy = d.mesh.points[np.asarray(cells)].mean(axis=1)
        labels = ['n+' if abs(x) > 250e-9 and y < DEPTH else 'p' for x, y in xy]
        mesh = Mesh2D(d.mesh.points, cells, labels)
        complete = _SiliconBox(mesh, {'n+': ND, 'p': -NA}, d.contacts)
        np.testing.assert_allclose(mesh.areas, d.mesh.areas, rtol=1e-11)
        np.testing.assert_allclose(complete.doping, d.doping, rtol=1e-11)
        ox = [tuple(d.stack.oxide_ids[list(c)]) for c in d.stack.oxide.cells]
        shifted = [tuple(d.offset+i for i in c) for c in cells]
        stack = Mesh2D(d.stack.points, ox+shifted, ['oxide']*len(ox)+labels)
        matrix = stack.stiffness({'oxide': d.parameters.oxide_permittivity*d.vt,
                                  'n+': EPS*d.vt, 'p': EPS*d.vt})
        self.assertLess(np.max(abs((matrix[d.pot]-d._K).data), initial=0.), 1e-22)

    def test_both_quasi_fermi_references_at_nonzero_contacts(self):
        a = self.make()
        d = a.device
        # Ramp the nonzero body bias on the original mesh before testing transfer.
        p = d.equilibrium(.9)
        for j in range(1, 6):
            f = j/5
            p = d.solve(p, .9+.01*f, .08*f, source=.03*f, body=.01*f)
        old = d._fields(p.state, .91, .08, source=.03, body=.01)
        trial = a.refine(p, a.mark(p))
        new = trial.device
        target = new._fields(trial.initial, .91, .08, source=.03, body=.01)
        for before, after in ((old[1]-old[3], target[1]-target[3]), (old[2], target[2]),
                              (old[0][d.offset:], target[0][new.offset:])):
            pred = trial.change.prolong(before, 'bilinear')
            np.testing.assert_allclose(after[new.free], pred[new.free], atol=1e-13, rtol=0.)
        q = trial.solve()
        self.assertEqual((q.gate, q.drain, q.source, q.body), (.91, .08, .03, .01))
        self.assertLess(abs(sum(q.currents)), 1e-10)

    def test_report_uses_median_of_complete_runs(self):
        from examples.nmos_adaptive_report import summarize
        def run(s, rep):
            row = dict(total_s=s, solve_s=s/2, Id=1., psi_s=.4, n_s=1., vertices=100,
                       unknowns=200, remaining=2, iterations=5, equilibrium_iterations=0)
            return dict(gate=.9, method='L3', repeat=rep, stages=[row], total_s=s, solve_s=s/2)
        data = dict(gates=[.9], methods=['L3'], repeats=3,
                    runs=[run(4., 1), run(1., 2), run(2., 3)])
        result = summarize(data)[0]
        self.assertEqual(result['total_s'], 2.)
        self.assertEqual(result['solve_s'], 1.)
        self.assertEqual(result['Id_pct'], 0.)
        data['runs'].pop()
        with self.assertRaises(ValueError):
            summarize(data)

    def test_diagonal_comparison(self):
        from examples.nmos_diagonals import compare
        row = compare(.9, 'layer', rounds=1)
        self.assertEqual(len(row['checks']), 2)
        for check in row['checks']:
            self.assertTrue(check['same_leaves'] and check['same_seams'])
            self.assertGreater(check['flipped'], 0)
            self.assertEqual(check['max_dK'], 0.)
            self.assertEqual(check['max_dface'], 0.)
            self.assertLess(check['rel_Id'], 1e-9)
            self.assertLess(check['max_dpsi_V'], 1e-10)

    def test_snapshot_keeps_diagonal_policy(self):
        from examples.nmos_adaptive import snapshot
        grid = self.make(diagonal='checkerboard')
        point = grid.device.equilibrium(.9)
        self.assertEqual(snapshot(point, grid, 0)['diagonal'], 'checkerboard')
