"""CPU refinement-only Box mesh with stable vertex IDs and local Poisson updates."""

from dataclasses import dataclass
from math import dist, fsum, isfinite, ldexp

import numpy as np
from scipy.sparse import csr_matrix

from .plane import EdgeChains, _edge, _number, _weights
from .stitching import Leaf, _triangulation, balanced_splits, p1_stencil


@dataclass(frozen=True)
class Patch:
    """Triangle IDs are (leaf, local ordinal), valid for the lifetime of this patch."""
    mask: int
    region: str
    cells: tuple
    loads: dict


@dataclass(frozen=True)
class Change:
    split: frozenset
    restitch: frozenset
    added: frozenset
    touched: frozenset
    new_nodes: range
    _stencils: tuple
    _centers: dict

    def prolong(self, phi, method='p1'):
        """Copy existing DOFs. Bilinear only replaces P1 at ordinary square centers."""
        if method not in ('p1', 'bilinear'):
            raise ValueError('未知的電位插值方法')
        old = np.asarray(phi, dtype=float)
        if old.shape != (self.new_nodes.start,) or not np.isfinite(old).all():
            raise ValueError('需要上一輪所有頂點的有限電位')
        out = np.empty(self.new_nodes.stop)
        out[:len(old)] = old
        for i, stencil in zip(self.new_nodes, self._stencils):
            if method == 'bilinear' and i in self._centers:
                out[i] = sum(old[j] for j in self._centers[i])/4
            else:
                out[i] = sum(w*old[j] for j,w in stencil)
        return out


# Twice the coordinate offset in a leaf. The integer lattice is local to its level.
_OFFSETS = dict(A=(0,0), B=(2,0), C=(2,2), D=(0,2),
                W=(0,1), S=(1,0), E=(2,1), N=(1,2), O=(1,1))


def _mask(k, present):
    # In a balanced tree, finding the first of the two finer face neighbors suffices.
    l, x, y = k.level+1, 2*k.x, 2*k.y
    first = ((x-1,y), (x,y-1), (x+2,y), (x,y+2))
    return sum(1 << bit for bit,(i,j) in enumerate(first) if present(Leaf(l,i,j)))


def _integrate(patches, weights, points, density):
    """Integrate a fixed spatial density only over newly generated triangles."""
    # Gather only local coordinates, even when vertex IDs are large.
    cells = [tri for patch in patches.values() for tri in patch.cells]
    xy = np.asarray([[points(j) for j in tri] for tri in cells])
    w = np.asarray(weights)
    loads = np.zeros(w.shape)
    for i in range(3):
        j = (i+1)%3
        edge = xy[:,j]-xy[:,i]
        mid = (xy[:,i]+xy[:,j])/2
        center = mid+w[:,i,None]*np.stack((-edge[:,1],edge[:,0]), axis=1)
        area = w[:,i]*np.sum(edge**2, axis=1)/4
        for side in (i,j):
            p = xy[:,side]
            shift = (p+mid+center)/6
            for vertex in (p,mid,center):
                loads[:,side] += density(*(shift+.5*vertex).T)*area/3
    if not np.isfinite(loads).all():
        raise ValueError('體電荷積分須為有限值')
    it = iter(loads)
    for patch in patches.values():
        for cell in patch.cells:
            for node,q in zip(cell,next(it)):
                patch.loads[node] = patch.loads.get(node,0.) + float(q)


class LocalBox(EdgeChains):
    """Mutable square leaf mesh. Materials and spatial charge law are fixed per run.

    refine() stages new patches before replacing any old geometry. Only old split
    parents, retained neighbors with new hanging midpoints and children are visited.
    No coarsening: all old corners, midpoints and seam centers remain vertices.
    """

    def __init__(self, tree, mode='boundary', *, epsilon=None, density=None,
                 diagonal='uniform'):
        self._templates = _triangulation(mode, diagonal)
        self._regions = tree.rows
        self._pitch = tree.pitch
        regions = {r for row in tree.rows for r in row}
        self._eps = {r: 1. if epsilon is None else _number(epsilon.get(r)) for r in regions}
        if min(self._eps.values()) <= 0:
            raise ValueError('介電常數須為正')
        self._density = density
        self.points, self._index = [], {}
        self.patches, self.interfaces, self.sides = {}, {}, {}
        self._neighbors, self.areas, self.body, self.rows = [], [], [], []
        self._csr = None
        self._update(set(), set(), tree.leaves)

    def refine(self, keys):
        split = balanced_splits(self.patches.keys(), keys)
        restitch = set()
        for l,x,y in split:
            for i,j in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                n = Leaf(l,i,j)
                if n in self.patches and n not in split:
                    restitch.add(n)
        children = {c for k in split for c in k.children()}
        return self._update(split, restitch, children | restitch)

    def _update(self, split, restitch, added):
        first = len(self.points)
        if not added:
            return Change(frozenset(), frozenset(), frozenset(), frozenset(),
                          range(first, first), (), {})
        new, centers, stencils = {}, {}, []
        patches, edits, factors = {}, {}, []
        touched = set()

        def present(k):
            return k in added or (k in self.patches and k not in split)

        def edit(a,b):
            pair = _edge(a,b)
            if pair not in edits:
                edits[pair] = list(self.sides.get(pair,(None,None)))
            return edits[pair]

        for k in split | restitch:
            for tri in self.patches[k].cells:
                touched.update(tri)
                for a,b in zip(tri,tri[1:]+tri[:1]):
                    edit(a,b)[int(a>b)] = None

        # Appended coordinates are private until all checks and quadrature succeed.
        pending = []
        def position(i):
            return self.points[i] if i < first else pending[i-first]

        for k in sorted(added):
            mask = _mask(k,present)
            words = self._templates[(k.x+k.y) % 2][mask]
            unit = ldexp(self._pitch,-k.level-1)
            verts = {}
            # Allocate IDs in the same order for both diagonals.
            for v in dict.fromkeys(''.join(self._templates[0][mask])):
                dx,dy = _OFFSETS[v]
                p = ((2*k.x+dx)*unit, (2*k.y+dy)*unit)
                i = self._index.get(p, new.get(p))
                if i is None:
                    i = first+len(new)
                    new[p] = i
                    pending.append(p)
                    if first:
                        source = k if k in restitch else k.parent()
                        old = self.patches[source]
                        stencils.append(p1_stencil(self.points, old.cells, p))
                        if not old.mask:
                            # Both ABC/ACD and ABD/BCD start with AB and end with CD.
                            a,b,_ = old.cells[0]
                            _,c,d = old.cells[1]
                            lo, hi = self.points[a], self.points[c]
                            if lo[0] < p[0] < hi[0] and lo[1] < p[1] < hi[1]:
                                centers[i] = a,b,c,d
                verts[v] = i
            region = self._regions[k.y >> k.level][k.x >> k.level]
            cells = tuple(tuple(verts[v] for v in word) for word in words)
            patches[k] = Patch(mask,region,cells,{})
            touched.update(verts.values())
            for t,tri in enumerate(cells):
                coeff = _weights([position(i) for i in tri])
                factors.append(coeff)
                for a,b,w in zip(tri,tri[1:]+tri[:1],coeff):
                    side = edit(a,b)
                    if side[int(a>b)] is not None:
                        raise ValueError('局部三角形重疊')
                    side[int(a>b)] = (k,t,w)

        if self._density is not None:
            _integrate(patches, factors, position, self._density)

        # Stage the new one-ring of each touched vertex. Re-sum its incident
        # contributions to avoid cancellation from many subtract/add cycles.
        neighbors = {i: self._neighbors[i].copy() if i<first else set() for i in touched}
        interfaces = {}
        xmax = len(self._regions[0])*self._pitch
        ymax = len(self._regions)*self._pitch

        def patch(k):
            return patches[k] if k in patches else self.patches[k]

        for (a,b),(left,right) in edits.items():
            if left is right is None:
                neighbors[a].discard(b)
                neighbors[b].discard(a)
                continue
            neighbors[a].add(b)
            neighbors[b].add(a)
            if left is None or right is None:
                x,y = position(a)
                u,v = position(b)
                if not (x == u and x in (0.,xmax) or y == v and y in (0.,ymax)):
                    raise ValueError('局部更新留下未接合內邊')
            else:
                r,s = patch(left[0]).region,patch(right[0]).region
                if r != s:
                    interfaces[a,b] = r,s

        rows = {}
        for i, adjacent in neighbors.items():
            area, owners, row = [], set(), {}
            for j in sorted(adjacent):
                edge = _edge(i,j)
                sides = edits[edge] if edge in edits else self.sides[edge]
                weight = g = 0.
                for side in sides:
                    if side is not None:
                        k,_,w = side
                        owners.add(k)
                        weight += w
                        g += w*self._eps[patch(k).region]
                area.append(weight*dist(position(i),position(j))**2/4)
                if g:
                    row[j] = -g
            row[i] = -fsum(row.values())
            size = fsum(area)
            if not (0 < size and isfinite(size) and 0 < row[i] and isfinite(row[i])):
                raise ValueError('無效控制面積或係數')
            body = fsum(patch(k).loads.get(i,0.) for k in owners)
            rows[i] = size,body,row

        self.points.extend(pending)
        self._index.update(new)
        for k in split:
            del self.patches[k]
        self.patches.update(patches)
        for edge,sides in edits.items():
            self.interfaces.pop(edge,None)
            if sides == [None,None]:
                del self.sides[edge]
            else:
                self.sides[edge] = tuple(sides)
        self.interfaces.update(interfaces)
        for data in (self._neighbors,self.areas,self.body,self.rows):
            data.extend([None]*len(new))
        for i,(size,body,row) in rows.items():
            self._neighbors[i] = neighbors[i]
            self.areas[i],self.body[i],self.rows[i] = size,body,row
        self._csr = None
        return Change(frozenset(split), frozenset(restitch), frozenset(added),
                      frozenset(touched), range(first,len(self.points)), tuple(stencils), centers)

    def stiffness(self, epsilon=None):
        """Pack cached rows once per revision. CSR storage itself remains global."""
        if epsilon is not None and any(epsilon.get(r) != e for r,e in self._eps.items()):
            raise ValueError('本輪材料係數已固定')
        if self._csr is None:
            cols, values, starts = [], [], [0]
            for row in self.rows:
                cols.extend(row.keys())
                values.extend(row.values())
                starts.append(len(cols))
            n = len(self.rows)
            self._csr = csr_matrix((values,cols,starts),shape=(n,n))
            self._csr.sort_indices()
        return self._csr
