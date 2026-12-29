"""Independent full reconstruction checks for the incremental Box path."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from device import plane
from device.stitching import Leaf, QuadTree
from examples.poisson_stitch import volume


def rho(x, y):
    return np.sin(3*x+y) + x*y


class LocalUpdates(TestCase):
    def make(self, tree, mode='boundary', **kwargs):
        from device.local_stitch import LocalBox
        return LocalBox(tree, mode, **kwargs)

    def check(self, box, tree, mode, epsilon):
        ref = tree.stitch(mode)
        m = ref.mesh
        self.assertEqual(set(box.patches), tree.leaves)
        self.assertEqual(len(box.points), len(m.points))
        self.assertEqual(len(set(box.points)), len(m.points))
        idx = {p:i for i,p in enumerate(box.points)}
        order = np.array([idx[p] for p in m.points])
        for leaf, ids in ref.triangles.items():
            cell = box.patches[leaf]
            self.assertEqual(cell.mask, ref.masks[leaf])
            self.assertEqual(cell.region, m.regions[ids.start])
            self.assertEqual(cell.cells, tuple(tuple(order[j] for j in m.cells[t]) for t in ids))
        self.assertEqual(len(box.sides),len(m.sides))
        self.assertEqual(len(box.interfaces),len(m.interfaces))
        for (i,j), sides in m.sides.items():
            u,v = order[i],order[j]
            pair = tuple(sorted((u,v)))
            mapped = box.sides[pair][::1 if u<v else -1]
            for owner,t in zip(mapped,sides):
                if t is None:
                    self.assertIsNone(owner)
                else:
                    k = ref.owner[t]
                    self.assertEqual(owner[:2],(k,t-ref.triangles[k].start))
            if (i,j) in m.interfaces:
                self.assertEqual(box.interfaces[pair], m.interfaces[i,j][::1 if u<v else -1])
        np.testing.assert_allclose(np.asarray(box.areas)[order],m.areas,rtol=5e-14)
        a = box.stiffness(epsilon)[order][:,order]
        b = m.stiffness(epsilon)
        self.assertLess(np.max(abs((a-b).data),initial=0),5e-14)
        np.testing.assert_allclose(np.asarray(box.body)[order], volume(m,rho),rtol=2e-13,atol=1e-23)
        return ref,order

    def test_only_split_and_adjacent_changed(self):
        tree = QuadTree([['a']*9]*9)
        eps = {'a':1.}
        for mode in ('boundary','center'):
            box = self.make(tree,mode,epsilon=eps,density=rho)
            old = dict(box.patches)
            rows = list(box.rows)
            points = list(box.points)
            k = Leaf(0,4,4)
            with patch.object(QuadTree,'stitch',side_effect=AssertionError('full stitch')), \
                    patch.object(plane.Mesh2D,'__init__',side_effect=AssertionError('full mesh')):
                change = box.refine([k,k])
            self.assertEqual(change.split,{k})
            self.assertEqual(change.restitch,{Leaf(0,4,3),Leaf(0,4,5),Leaf(0,3,4),Leaf(0,5,4)})
            self.assertEqual(len(change.added),8)
            self.assertEqual(len(change.new_nodes),5 if mode=='boundary' else 9)
            self.assertEqual(box.points[:len(points)],points)
            for leaf in tree.leaves-change.split-change.restitch:
                self.assertIs(old[leaf],box.patches[leaf])
            for i,row in enumerate(rows):
                if i not in change.touched:
                    self.assertIs(row,box.rows[i])
            self.check(box,tree.refine([k]),mode,eps)

    def test_random_multilevel_and_prolongation(self):
        eps = {'a':1.,'b':3.9}
        for mode in ('boundary','center'):
            tree = QuadTree([['a','a','b','b']]*3,.125)
            box = self.make(tree,mode,epsilon=eps,density=rho)
            ref,order = self.check(box,tree,mode,eps)
            rng = np.random.default_rng(42)
            extra = 0
            for step in range(7):
                keys = [sorted(tree.leaves)[i] for i in rng.choice(len(tree.leaves),3,replace=False)]
                v = rng.normal(size=len(box.points))
                old = list(box.points)
                tree = tree.refine(keys)
                change = box.refine(keys)
                extra += len(change.split)-len(keys)
                self.assertEqual(box.points[:len(old)],old)
                last,values = ref,v[order]
                ref,order = self.check(box,tree,mode,eps)
                out = change.prolong(v)
                np.testing.assert_array_equal(out[:len(v)],v)
                np.testing.assert_allclose(out[order],ref.interpolate(last,values),atol=1e-13)
            self.assertGreater(extra,0)

    def test_unchanged_when_invalid_or_empty(self):
        tree = QuadTree([['a','a']])
        box = self.make(tree,density=rho)
        points = list(box.points)
        self.assertFalse(box.refine([]).touched)
        with self.assertRaises(ValueError):
            box.refine([Leaf(1,1,1)])
        self.assertEqual(points,box.points)
        self.check(box,tree,'boundary',{'a':1.})

    def test_material_pair_and_sheet_survive_refinement(self):
        eps = {'L':1.,'R':2.}
        tree = QuadTree([['L','R']])
        for mode in ('boundary','center'):
            box = self.make(tree,mode,epsilon=eps)
            for level in range(5):
                box.refine([Leaf(level,2**level-1,0)])
                bc = [plane.Segment(str(x),'potential',x/2,box.edge_chain((x,0),(x,1)))
                      for x in (0,2)]
                sheet = box.edge_chain((1,0),(1,1),interface=('L','R'))
                bc.append(plane.Segment('sheet','surfaceCharge',.25,sheet))
                sol = plane.solve(box,eps,bc,box.body)
                x = np.asarray(box.points)[:,0]
                np.testing.assert_allclose(sol.phi,np.where(x<=1,.75*x,.5+.25*x),atol=1e-12)
                self.assertAlmostEqual(sol.sheet,.25)
                self.assertAlmostEqual(sol.balance,0.,places=12)

    def test_transfer_choices(self):
        tree = QuadTree([['a']])
        box = self.make(tree)
        v = np.array([x*y for x,y in box.points])
        change = box.refine(tree.leaves)
        i = box.points.index((.5,.5))
        self.assertEqual(change.prolong(v)[i],.5)
        self.assertEqual(change.prolong(v,'bilinear')[i],.25)
        with self.assertRaises(ValueError):
            change.prolong(v[:-1])
        with self.assertRaises(ValueError):
            change.prolong(v,'auto')

    def test_load_failure_is_atomic_and_not_global(self):
        tree = QuadTree([['a']*8]*8)
        calls = []
        broken = False

        def density(x,y):
            calls.append(len(x))
            if broken:
                return np.nan
            return rho(x,y)

        box = self.make(tree, density=density)
        full = sum(calls)
        cached = box.stiffness()
        calls.clear()
        broken = True
        with self.assertRaises(ValueError):
            box.refine([Leaf(0,3,3)])
        self.assertIs(box.stiffness(),cached)
        self.check(box,tree,'boundary',{'a':1.})
        broken = False
        calls.clear()
        box.refine([Leaf(0,3,3)])
        self.assertLess(sum(calls),full/5)
        self.assertIsNot(box.stiffness(),cached)
        with self.assertRaises(ValueError):
            box.stiffness({'a':2.})

    def test_all_masks_with_simultaneous_splits(self):
        tree = QuadTree([['a']*3]*3)
        neighbors = [Leaf(0,*p) for p in ((0,1),(1,0),(2,1),(1,2))]
        for mode in ('boundary','center'):
            for mask in range(16):
                keys = [k for i,k in enumerate(neighbors) if mask & (1<<i)]
                box = self.make(tree,mode,density=rho)
                box.refine(keys)
                self.assertEqual(box.patches[Leaf(0,1,1)].mask,mask)
                self.check(box,tree.refine(keys),mode,{'a':1.})

    def test_checkerboard_diagonals_and_transfer(self):
        tree = QuadTree([['a']*4]*4)
        for mode in ('boundary', 'center'):
            uniform = self.make(tree, mode)
            alt = self.make(tree, mode, diagonal='checkerboard')
            for k, patch in alt.patches.items():
                x, y = k.x, k.y
                q = (x+y) % 2
                shared = set(patch.cells[0]).intersection(patch.cells[1])
                self.assertEqual({alt.points[i] for i in shared}, {(x+q,y), (x+1-q,y+1)})
            keys = [Leaf(0,1,0), Leaf(0,2,2)]
            values = [x*y for x,y in uniform.points]
            ca, cb = uniform.refine(keys), alt.refine(keys)
            center = uniform.points.index((1.5,.5))
            self.assertEqual(ca.prolong(values)[center], 1.)
            self.assertEqual(cb.prolong(values)[center], .5)
            np.testing.assert_array_equal(ca.prolong(values, 'bilinear'),
                                          cb.prolong(values, 'bilinear'))
            self.assertEqual(cb.prolong(values, 'bilinear')[center], .75)
            self.assertEqual(alt.points, uniform.points)
            self.assertEqual(alt.areas, uniform.areas)
            self.assertEqual((alt.stiffness()-uniform.stiffness()).nnz, 0)
            ref = tree.refine(keys).stitch(mode, diagonal='checkerboard')
            for k, patch in alt.patches.items():
                if patch.mask:
                    self.assertEqual(patch.cells, uniform.patches[k].cells)
                expected = [tuple(ref.mesh.points[j] for j in ref.mesh.cells[t])
                            for t in ref.triangles[k]]
                self.assertEqual([tuple(alt.points[j] for j in t) for t in patch.cells], expected)

    def test_invalid_diagonal(self):
        tree = QuadTree([['a']])
        with self.assertRaises(ValueError):
            self.make(tree, diagonal='mystery')
        with self.assertRaises(ValueError):
            tree.stitch(diagonal='mystery')


class AdaptiveRun(TestCase):
    def test_full_audit_and_unchecked_modes(self):
        from examples.poisson_local import experiment
        import json
        for mode in ('boundary','center'):
            for transfer in ('p1','bilinear'):
                r = experiment(8,2,mode=mode,transfer=transfer)
                json.dumps(r,allow_nan=False)
                self.assertEqual(len(r['steps']),3)
                for i,step in enumerate(r['steps']):
                    self.assertLess(step['audit']['potential_V'],1e-7)
                    self.assertLess(step['residual'],2e-10)
                    self.assertLess(abs(step['charge_C_m']),1e-7)
                    if i:
                        self.assertEqual(step['leaves'],r['steps'][i-1]['leaves']+3*step['split'])
                        self.assertEqual(step['rebuilt'],step['split']*4+step['restitch'])
                self.assertLess(r['steps'][-1]['rms_V'],r['steps'][0]['rms_V'])
        with patch.object(QuadTree,'stitch',side_effect=AssertionError('full reconstruction')):
            r = experiment(8,2,check=False,share=.05)
        self.assertNotIn('audit',r['steps'][-1])
        self.assertLess(r['steps'][-1]['touched'],r['steps'][-1]['nodes'])

    def test_study_keeps_both_timing_samples_and_confirms_equal_marking(self):
        from examples.local_study import study
        report = study(base=4, repeats=2, shares=(.05,.5))
        for row in report['rows']:
            self.assertEqual(len(row['runs']),2)
            self.assertGreater(row['full_s'],0.)
            self.assertGreater(row['local_s'],0.)
            self.assertEqual(row['runs'][0]['marked'],row['runs'][1]['marked'])
            self.assertAlmostEqual(row['ratio'],row['full_s']/row['local_s'])
        self.assertEqual(len(report['rows']),4)
