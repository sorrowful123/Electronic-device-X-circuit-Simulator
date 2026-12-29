"""Geometry and Box physics at adaptive quadtree seams."""
import itertools
import unittest

import numpy as np

from device import plane


class Stitching(unittest.TestCase):
    def setUp(self):
        from device.stitching import Leaf, QuadTree
        self.leaf = Leaf
        self.tree = QuadTree([['Si']*3]*3)
        self.mid = Leaf(0, 1, 1)

    def test_all_three_by_three_root_patterns(self):
        from device.stitching import QuadTree
        from examples.poisson_stitch import stiffness
        roots = QuadTree([['a']*3]*3, 4.)
        for bits in range(512):
            tree = roots.refine(k for i,k in enumerate(sorted(roots.leaves)) if bits & (1<<i))
            for mode in ('boundary','center'):
                m = tree.stitch(mode).mesh
                self.assertAlmostEqual(m.areas.sum(),144.)
                self.assertGreater(m.areas.min(),0.)
                self.assertGreaterEqual(np.min(m.weights),0.)
                xy = np.array(m.points)
                free = ((xy>0) & (xy<12)).all(axis=1)
                residual = (stiffness(m) @ xy)[free]
                self.assertLess(np.linalg.norm(residual, axis=1).max(),1e-12)

    def test_local_contact_does_not_grow_when_rebuilt(self):
        tree = self.tree
        for step in range(4):
            for mode in ('boundary','center'):
                m = tree.stitch(mode).mesh
                top = m.edge_chain((1,3),(2,3))
                bottom = m.edge_chain((3,0),(0,0))
                self.assertEqual(len(top),2+step)
                result = plane.solve(m, {'Si':1.}, [
                    plane.Segment('gate','potential',1.,top),
                    plane.Segment('substrate','potential',0.,bottom)])
                self.assertEqual(result.lengths['gate'],1.)
                self.assertAlmostEqual(result.balance,0.,places=12)
                np.testing.assert_allclose(result.phi[list(top)],1.)
            tree = tree.refine([self.leaf(step,2**step,3*2**step-1)])

    def test_all_masks_both_templates(self):
        # Explicit independent order. The bits are north, east, south, west.
        near = [self.leaf(0, *xy) for xy in [(0,1), (1,0), (2,1), (1,2)]]
        for bits in range(16):
            tree = self.tree.refine(k for i,k in enumerate(near) if bits & (1 << i))
            for mode in ('boundary', 'center'):
                with self.subTest(bits=bits, mode=mode):
                    s = tree.stitch(mode)
                    self.assertEqual(s.masks[self.mid], bits)
                    ids = s.triangles[self.mid]
                    n = 4 if bits and mode == 'center' else 2
                    self.assertEqual(len(ids), n + bits.bit_count())
                    self.assertTrue(all(s.owner[i] == self.mid for i in ids))
                    mesh = s.mesh
                    self.assertGreater(mesh.areas.min(), 0.)
                    self.assertAlmostEqual(mesh.areas.sum(), 9.)
                    self.assertGreaterEqual(np.min(mesh.weights), 0.)
                    xy = np.array(mesh.points)
                    interior = ((xy>0) & (xy<3)).all(axis=1)
                    k = mesh.stiffness({'Si': 1.})
                    np.testing.assert_allclose((k @ xy)[interior], 0., atol=2e-14)
                    np.testing.assert_allclose(k @ np.ones(len(xy)), 0., atol=2e-14)

    def test_documented_single_seam_and_charged_interface(self):
        from device.stitching import QuadTree
        old = QuadTree([['L','R']])
        tree = old.refine([self.leaf(0,0,0)])
        self.assertEqual(len(old.leaves), 2)
        for mode in ('boundary', 'center'):
            current = tree
            for step in range(4):
                s = current.stitch(mode)
                if step == 0:
                    self.assertEqual(s.masks[self.leaf(0,1,0)], 1)
                    self.assertEqual(len(s.mesh.cells), 11 if mode == 'boundary' else 13)
                mesh = s.mesh
                bc = [plane.Segment(str(x), 'potential', x/2, mesh.edge_chain((x,0),(x,1)))
                      for x in (0,2)]
                sheet = mesh.edge_chain((1,0),(1,1),interface=('L','R'))
                bc.append(plane.Segment('sheet','surfaceCharge',.25,sheet))
                sol = plane.solve(mesh, {'L':1., 'R':2.}, bc)
                x = np.array(mesh.points)[:,0]
                np.testing.assert_allclose(sol.phi, np.where(x<=1, .75*x, .5+.25*x), atol=2e-12,rtol=0)
                self.assertAlmostEqual(sol.sheet,.25)
                self.assertAlmostEqual(sol.balance,0.,places=12)
                self.assertEqual(len(mesh.interfaces),len(sheet)-1)
                for (a,b) in mesh.interfaces:
                    self.assertEqual(mesh.points[a][0],1.)
                    self.assertEqual(mesh.points[b][0],1.)
                current = current.refine([self.leaf(step+1,2**(step+1)-1,0)])

    def test_balance_cascades_and_leaf_map_has_no_crossings(self):
        tree = self.tree
        for level in range(6):
            square = self.leaf(level,2**level,2**level)
            tree = tree.refine([square])
            if level >= 2:
                self.assertGreater(len(tree.leaves), 9+3*(level+1))
            s = tree.stitch()
            self.assertEqual(set(s.triangles),tree.leaves)
            self.assertEqual(set(itertools.chain.from_iterable(s.triangles.values())),
                             set(range(len(s.mesh.cells))))
            for leaf, ids in s.triangles.items():
                scale = 2**leaf.level
                for k in ids:
                    for j in s.mesh.cells[k]:
                        x,y = s.mesh.points[j]
                        self.assertTrue(leaf.x <= x*scale <= leaf.x+1)
                        self.assertTrue(leaf.y <= y*scale <= leaf.y+1)
            for a,b in s.mesh.sides.values():
                if a is not None and b is not None:
                    self.assertLessEqual(abs(s.owner[a].level - s.owner[b].level),1)
        with self.assertRaises(ValueError):
            tree.refine([self.mid])
        with self.assertRaises(ValueError):
            tree.stitch('unknown')

    def test_midpoints_use_old_triangle_not_bilinear_interpolation(self):
        from device.stitching import QuadTree
        old = QuadTree([['a']]).stitch()
        new = old.tree.refine(old.tree.leaves).stitch()
        values = [x*y for x,y in old.mesh.points]
        out = dict(zip(new.mesh.points,new.interpolate(old,values)))
        self.assertEqual(out[(.5,.5)],.5)
        self.assertEqual(out[(.5,1.)],.5)
        with self.assertRaises(ValueError):
            old.interpolate(new, list(out.values()))

    def test_deterministic_and_invalid(self):
        from device.stitching import QuadTree
        for rows in ([], [[]], [['s'],['s','t']], [['']]):
            with self.assertRaises(ValueError):
                QuadTree(rows)
        for pitch in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                QuadTree([['s']], pitch)
        plan = [self.leaf(0,0,1), self.mid]
        a = self.tree.refine(plan).stitch()
        b = self.tree.refine(reversed(plan)).stitch()
        self.assertEqual(a.mesh.points,b.mesh.points)
        self.assertEqual(a.mesh.cells,b.mesh.cells)

    def test_prolongation_preserves_old_vertices_and_affine_fields(self):
        for mode in ('boundary', 'center'):
            a = self.tree.refine([self.mid]).stitch(mode)
            b = a.tree.refine([self.mid.children()[0]]).stitch(mode)
            def ramp(s):
                x,y = np.array(s.mesh.points).T
                return 2*x - 3*y + 7
            np.testing.assert_allclose(b.interpolate(a,ramp(a)),ramp(b),atol=1e-14,rtol=0)
            v = np.random.default_rng(12).random(len(a.mesh.points))
            out = dict(zip(b.mesh.points,b.interpolate(a,v)))
            for p,z in zip(a.mesh.points,v):
                self.assertEqual(z,out[p])
            with self.assertRaises(ValueError):
                b.interpolate(a,v[:-1])


class AdaptivePoisson(unittest.TestCase):
    def test_reference_operator_and_manufactured_source(self):
        from device.stitching import QuadTree, Leaf
        from examples.poisson_stitch import field, stiffness
        for mode in ('boundary', 'center'):
            m = QuadTree([['a','a']]).refine([Leaf(0,0,0)]).stitch(mode).mesh
            np.testing.assert_allclose(stiffness(m).toarray(), m.stiffness({'a':1.}).toarray())
        x, y, h = np.array([.87,1.1,1.2]), np.array([.4,.3,.1]), 1e-5
        phi, rho = field(x,y)
        lap = sum(field(x+i*h,y+j*h)[0] - phi for i,j in ((1,0),(-1,0),(0,1),(0,-1)))/h**2
        np.testing.assert_allclose(lap, -rho, atol=1e-5)

    def test_frozen_tree_replay_with_cpu_only(self):
        from examples.poisson_stitch import experiment
        import json
        report = experiment(base=8, rounds=3, repeats=1, gpu='off')
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['gpu']['status'],'off')
        steps = report['steps']
        sums = report['totals']['boundary']
        self.assertAlmostEqual(sums['cpu_s'], sum(s['boundary']['cpu']['total_s'] for s in steps))
        self.assertGreater(sums['ideal_limit'], 1.)
        self.assertNotIn('speedup', sums)
        self.assertEqual(len(steps),4)
        for i, s in enumerate(steps):
            c, o = s['boundary'], s['center']
            self.assertEqual(o['nodes']-c['nodes'], s['seams'])
            self.assertEqual(o['triangles']-c['triangles'], 2*s['seams'])
            if i > 0:
                prev = steps[i-1]
                self.assertGreater(s['seams'], 0)
                self.assertEqual(s['leaves'], prev['leaves']+3*(prev['marked']+prev['balance']))
            for row in (c,o):
                self.assertNotIn('speedup', row)
                self.assertLess(row['cpu']['residual'], 2e-10)
                self.assertLess(abs(row['cpu']['charge_C_m']), 1e-7)
                self.assertGreaterEqual(row['cpu']['total_s'],row['cpu']['solve_s'])
        for mode in ('boundary','center'):
            self.assertLess(steps[-1][mode]['rms_V'], steps[0][mode]['rms_V']/4)

    def test_gpu_failure_is_not_a_speedup(self):
        from examples.poisson_stitch import experiment
        from unittest.mock import patch
        with patch('examples.poisson_stitch._cuda', side_effect=RuntimeError('no GPU')):
            report = experiment(base=4, rounds=1, repeats=1)
        self.assertEqual(report['gpu']['status'],'unavailable')
        self.assertNotIn('speedup',report['steps'][1]['center'])

    def test_integrated_source_matches_dual_volumes_and_first_moments(self):
        from device.stitching import QuadTree, Leaf
        from examples.poisson_stitch import volume
        for mode in ('boundary','center'):
            m = QuadTree([['a','a']]).refine([Leaf(0,0,0)]).stitch(mode).mesh
            np.testing.assert_allclose(volume(m, lambda x,y: np.ones_like(x)), m.areas)
            self.assertAlmostEqual(volume(m, lambda x,y: x*y+y*y).sum(), 1+2/3)

    def test_lumped_counterexample_and_fixed_tree_cross_check(self):
        from examples.poisson_stitch import experiment
        r = experiment(8,3,1,'off', fraction=.5, load='vertex', audit=True)
        steps = r['steps']
        self.assertGreater(steps[-1]['boundary']['rms_V'],steps[0]['boundary']['rms_V'])
        for mode in ('center','boundary'):
            self.assertLess(steps[-1][mode]['alternate_rms_V'],steps[-1][mode]['rms_V']/4)

    def test_failed_gpu_trial_keeps_cpu_data(self):
        from examples.poisson_stitch import experiment, _benchmark
        from unittest.mock import patch

        def bad_gpu(*args):
            v, stats = _benchmark(*args[:-1])
            return (v if args[-1] is None else v+1.), stats

        with patch('examples.poisson_stitch._cuda', return_value=(None,None,{})), \
                patch('examples.poisson_stitch._benchmark', side_effect=bad_gpu):
            result = experiment(4,1,1)
        self.assertEqual(result['gpu']['status'],'failed')
        self.assertEqual(len(result['steps']),2)
        self.assertTrue(all('speedup' not in step[mode] for step in result['steps']
                            for mode in ('boundary','center')))

    def test_render_preserves_measured_connectivity(self):
        from examples.stitch_report import frame
        from device.stitching import QuadTree, Leaf
        for mode in ('boundary','center'):
            mesh = QuadTree([['a','a']]).refine([Leaf(0,0,0)]).stitch(mode)
            phi = np.array(mesh.mesh.points)[:,0]/2
            f = frame(mesh,phi)
            self.assertEqual(f['cells'], mesh.mesh.cells)
            self.assertEqual(len(f['leaves']),5)
            self.assertEqual(len(f['points']),len(mesh.mesh.points))
            for x,y,h,mask,start,stop in f['leaves']:
                for k in range(start,stop):
                    for i in f['cells'][k]:
                        px,py = f['points'][i][:2]
                        self.assertTrue(x<=px<=x+h and y<=py<=y+h)
