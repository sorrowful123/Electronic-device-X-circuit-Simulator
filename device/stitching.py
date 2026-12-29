"""Face-balanced square quadtrees and conforming triangular Box meshes."""

from copy import copy
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import numpy as np

from .mesh import is_real_scalar
from .plane import Mesh2D


class Leaf(NamedTuple):
    level: int
    x: int
    y: int

    def children(self):
        return tuple(Leaf(self.level+1, 2*self.x+i, 2*self.y+j)
                     for j in range(2) for i in range(2))

    def parent(self):
        return Leaf(self.level-1, self.x//2, self.y//2)


def _templates():
    # SDR-0001. Rotate the mask and vertices together. First match breaks ties.
    result = {}
    rotate = str.maketrans('ABCDWSEN', 'BCDASENW')
    for mask, words in (
        (0, 'ABC ACD'), (1, 'ABW BCW CDW'), (3, 'ASW SBC SCW CDW'),
        (5, 'ABW BEW EDW ECD'), (7, 'ASW SBE SEW EDW ECD'),
        (15, 'ASW SBE ECN NDW SEN SNW'),
    ):
        for _ in range(4):
            result.setdefault(mask, words.split())
            words = words.translate(rotate)
            mask = ((mask << 1) & 15) | (mask >> 3)
    center = {0: result[0]}
    for mask in range(1, 16):
        ring = [v for v in 'ASBECNDW' if v in 'ABCD' or mask & (1 << 'WSEN'.index(v))]
        center[mask] = [a+b+'O' for a, b in zip(ring, ring[1:]+ring[:1])]
    return {'boundary': result, 'center': center}


_TEMPLATES = _templates()


def _triangulation(mode, diagonal):
    """Keep one seam policy. Alternate ordinary squares by same-level lattice parity."""
    if mode not in _TEMPLATES:
        raise ValueError('未知的接縫模板')
    if diagonal not in ('uniform', 'checkerboard'):
        raise ValueError('未知的方格對角線模式')
    regular = _TEMPLATES[mode]
    if diagonal == 'uniform':
        return regular, regular
    return regular, {**regular, 0: ('ABD', 'BCD')}


def balanced_splits(leaves, keys):
    marked = set(keys)
    if not all(isinstance(k, Leaf) for k in marked) or not marked <= leaves:
        raise ValueError('只能細分當前葉格')
    queue = list(marked)
    while queue:
        level, x, y = queue.pop()
        if level == 0:
            continue
        for i, j in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
            coarse = Leaf(level-1, i//2, j//2)
            if coarse in leaves and coarse not in marked:
                marked.add(coarse)
                queue.append(coarse)
    return marked


class QuadTree:
    """One square root per region entry, rows bottom to top from (0, 0)."""

    def __init__(self, rows, pitch=1.):
        rows = tuple(map(tuple, rows))
        if (not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows)
                or any(not isinstance(v, str) or not v for row in rows for v in row)):
            raise ValueError('根格需要矩形區域表')
        if not is_real_scalar(pitch) or not isfinite(pitch) or pitch <= 0:
            raise ValueError('根格邊長須為正且有限')
        self.rows = rows
        self.pitch = float(pitch)
        self.leaves = frozenset(Leaf(0, i, j) for j, row in enumerate(rows)
                                for i in range(len(row)))

    def refine(self, keys):
        """Split once per marked leaf, closing coarser face neighbors recursively."""
        marked = balanced_splits(self.leaves, keys)
        result = copy(self)
        result.leaves = (self.leaves - marked).union(c for k in marked for c in k.children())
        return result

    def stitch(self, mode='boundary', *, diagonal='uniform'):
        """Triangulate each leaf independently, with a global integer vertex key."""
        templates = _triangulation(mode, diagonal)
        depth = max(k.level for k in self.leaves) + 1
        leaves = sorted(self.leaves)
        corners = set()

        def square(k):
            h = 1 << (depth-k.level)
            x, y = k.x*h, k.y*h
            return (x,y), (x+h,y), (x+h,y+h), (x,y+h)

        for k in leaves:
            corners.update(square(k))
        indices, masks, triangles = {}, {}, {}
        cells, owner, regions = [], [], []
        for k in leaves:
            a, b, c, d = square(k)
            x, y = (a[0]+c[0])//2, (a[1]+c[1])//2
            mid = ((a[0],y), (x,a[1]), (b[0],y), (x,c[1]))
            mask = sum(1 << i for i, p in enumerate(mid) if p in corners)
            masks[k] = mask
            points = dict(zip('ABCDWSENO', (a, b, c, d, *mid, (x,y))))
            vertices = {v: indices.setdefault(p, len(indices)) for v, p in points.items()
                        if p in corners or (v == 'O' and mask and mode == 'center')}
            start = len(cells)
            for word in templates[(k.x+k.y) % 2][mask]:
                cells.append(tuple(vertices[v] for v in word))
                owner.append(k)
                regions.append(self.rows[k.y >> k.level][k.x >> k.level])
            triangles[k] = range(start, len(cells))
        unit = self.pitch / (1 << depth)
        mesh = Mesh2D(((i*unit, j*unit) for i, j in indices), cells, regions)
        return Stitched(self, mesh, masks, tuple(owner), triangles)


@dataclass(frozen=True)
class Stitched:
    tree: QuadTree
    mesh: Mesh2D
    masks: dict[Leaf, int]
    owner: tuple[Leaf, ...]
    triangles: dict[Leaf, range]

    def interpolate(self, previous, values):
        """P1 potential warm start after one refine(). No density/history transfer."""
        v = np.asarray(values, dtype=float)
        old = previous.mesh
        if v.shape != (len(old.points),) or not np.isfinite(v).all():
            raise ValueError('每個舊頂點需要一個有限電位')
        if self.tree.pitch != previous.tree.pitch or self.tree.rows != previous.tree.rows:
            raise ValueError('根格不一致')
        index = {p: i for i, p in enumerate(old.points)}
        out = np.empty(len(self.mesh.points))
        seen = bytearray(len(out))
        for k, ids in self.triangles.items():
            source = k if k in previous.triangles else k.parent()
            if source not in previous.triangles:
                raise ValueError('只支援相鄰兩次細分')
            for t in ids:
                for i in self.mesh.cells[t]:
                    if seen[i]:
                        continue
                    seen[i] = 1
                    p = self.mesh.points[i]
                    if p in index:
                        out[i] = v[index[p]]
                    else:
                        out[i] = previous._sample(source, p, v)
        return out

    def _sample(self, k, p, v):
        cells = (self.mesh.cells[t] for t in self.triangles[k])
        return sum(w*v[i] for i,w in p1_stencil(self.mesh.points, cells, p))


def p1_stencil(points, cells, p):
    """Interpolation weights within one old leaf, including points on its edges."""
    for a, b, c in cells:
        x, y = points[a]
        u, w = points[b]
        r, s = points[c]
        det = (u-x)*(s-y) - (w-y)*(r-x)
        beta = ((p[0]-x)*(s-y) - (p[1]-y)*(r-x))/det
        gamma = ((u-x)*(p[1]-y) - (w-y)*(p[0]-x))/det
        alpha = 1-beta-gamma
        if min(alpha, beta, gamma) >= -1e-12:
            return ((a,alpha), (b,beta), (c,gamma))
    raise ValueError('找不到涵蓋新頂點的舊三角形')
