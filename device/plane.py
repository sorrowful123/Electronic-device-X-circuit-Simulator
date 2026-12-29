"""Fixed, conforming 2-D Box meshes. SI, one metre of out-of-plane depth."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import dist, fsum, isfinite, ulp
from numbers import Integral

import numpy as np

from assembly import Assembly, LinearSolveError, LinearSolver, solve_linear, solver_trial
from .mesh import is_real_scalar


def _number(x):
    if not is_real_scalar(x) or not isfinite(x):
        raise ValueError("需要有限實數")
    return float(x)


def _indices(items, n):
    nodes = tuple(items)
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < n for i in nodes):
        raise ValueError("頂點索引超出範圍")
    return tuple(map(int, nodes))


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _weights(p):
    """Dual face length / edge length in CCW order, before applying epsilon."""
    if len(p) == 4:
        (x, y), (u, b), (c, v), (d, e) = p
        if not (x < u and y < v and (b, c, d, e) == (y, u, x, v)):
            raise ValueError("矩形須從左下角逆時針排列")
        w, h = u-x, v-y
        return (h/(2*w), w/(2*h))*2
    if len(p) != 3:
        raise ValueError("只支援矩形與非鈍角三角形")
    result = []
    for i in range(3):
        x, y = p[i-1]
        a, b = p[i][0]-x, p[i][1]-y
        c, d = p[(i+1)%3][0]-x, p[(i+1)%3][1]-y
        cross, dot = a*d-b*c, a*c+b*d
        if cross <= 0 or dot < -1e-12*cross:
            raise ValueError("需要逆時針排列的非鈍角三角形")
        result.append(max(0., dot/(2*cross)))  # half cotangent opposite this edge
    return tuple(result)


class EdgeChains:
    """Physical segment lookup for meshes with points, sides and interfaces."""

    def _endpoint(self, point):
        # Converting a CAD coordinate to metres may round differently from linspace.
        # Never use a fraction of the local mesh pitch as a physical snap tolerance.
        x, y = map(_number, point)
        if (x, y) in self.points:
            return x, y
        matches = [(u, v) for u, v in self.points
                   if abs(x-u) <= 4*ulp(x) and abs(y-v) <= 4*ulp(y)]
        if len(matches) != 1:
            raise ValueError(f"端點 {(x, y)} 無法唯一對應到頂點")
        return matches[0]

    def edge_chain(self, start, end, *, interface=None):
        """Locate a physical segment on a new mesh, preserving direction and both ends.

        For an interface, require the specified pair of regions along its entire length.
        The rectangular CAD adapter can use verified grid indices for a faster lookup.
        """
        p, q = self._endpoint(start), self._endpoint(end)
        if p == q:
            raise ValueError("兩個相異端點均須是實際頂點")
        pair = None if interface is None else set(interface)
        if pair is not None and len(pair) != 2:
            raise ValueError("材料界面需要兩個區域 ID")
        dx, dy = q[0]-p[0], q[1]-p[1]
        scale = dx*dx+dy*dy
        hits = []
        for i, (x, y) in enumerate(self.points):
            u, v = x-p[0], y-p[1]
            t = u*dx+v*dy
            if 0 <= t <= scale and abs(u*dy-v*dx) <= 1e-12*scale:
                hits.append((t, i))
        chain = tuple(i for _, i in sorted(hits))
        for a, b in pairwise(chain):
            edge = _edge(a, b)
            if edge not in self.sides:
                raise ValueError(f"線段在 {edge} 缺少真實格邊")
            if pair is not None and pair != set(self.interfaces.get(edge, ())):
                raise ValueError(f"格邊 {edge} 的兩側區域不符")
        return chain


class Mesh2D(EdgeChains):
    """Rectangular domain tiled by CCW cells. Shared vertices retain region-local slots."""

    def __init__(self, points, cells, regions):
        self.points = tuple((_number(x), _number(y)) for x, y in points)
        n = len(self.points)
        self.cells = tuple(_indices(c, n) for c in cells)
        self.regions = tuple(regions)
        if (not self.cells or len(self.cells) != len(self.regions) or len(set(self.points)) != n
                or any(not isinstance(r, str) or not r for r in self.regions)):
            raise ValueError("每個單元須有區域 ID，同座標須共用頂點")
        xs, ys = zip(*self.points)
        xb, yb = (min(xs), max(xs)), (min(ys), max(ys))
        slots = defaultdict(set)
        areas = np.zeros(n)
        sides, weights = {}, []
        for k, (nodes, region) in enumerate(zip(self.cells, self.regions)):
            slots[region].update(nodes)
            factors = _weights([self.points[i] for i in nodes])
            weights.append(factors)
            for a, b, w in zip(nodes, nodes[1:]+nodes[:1], factors):
                pair = sides.setdefault(_edge(a, b), [None, None])
                side = int(a > b)
                if pair[side] is not None:
                    raise ValueError("單元重疊或邊方向不符")
                pair[side] = k
                # Each endpoint owns one right triangle of this dual face.
                area = w * dist(self.points[a], self.points[b])**2 / 4
                areas[a] += area
                areas[b] += area
        interfaces = {}
        for edge, (left, right) in sides.items():
            if left is None or right is None:
                (x, y), (u, v) = (self.points[j] for j in edge)
                if not (x == u and x in xb or y == v and y in yb):
                    raise ValueError(f"內部邊 {edge} 未接合，請檢查懸掛節點")
            elif self.regions[left] != self.regions[right]:
                interfaces[edge] = self.regions[left], self.regions[right]
        if (not np.isfinite(areas).all() or (areas <= 0).any()
                or not np.isclose(areas.sum(), (xb[1]-xb[0])*(yb[1]-yb[0]), rtol=1e-10, atol=0)):
            raise ValueError("單元須完整覆蓋矩形域")
        self.areas = areas
        self.weights = tuple(weights)
        self.sides = {edge: tuple(pair) for edge, pair in sides.items()}
        self.interfaces = interfaces
        self.region_vertices = {r: tuple(sorted(ids)) for r, ids in slots.items()}

    @classmethod
    def rectangles(cls, x, y, rows):
        n = len(x)
        if len(rows) != len(y)-1 or any(len(row) != n-1 for row in rows):
            raise ValueError("區域和格線數目不符")
        points = ((a, b) for b in y for a in x)
        cells = ((k, k+1, k+1+n, k+n) for j in range(len(y)-1) for k in range(j*n, j*n+n-1))
        return cls(points, cells, (r for row in rows for r in row))

    def stiffness(self, epsilon):
        """One global potential DOF per vertex, independent permittivity per region."""
        eps = {r: _number(epsilon.get(r)) for r in self.region_vertices}
        if min(eps.values()) <= 0:
            raise ValueError("介電常數須為正")
        assembly = Assembly(len(self.points))
        for nodes, r, factors in zip(self.cells, self.regions, self.weights):
            n = len(nodes)
            block = [[0.]*n for _ in nodes]
            for i, w in enumerate(factors):
                j = (i+1) % n
                g = eps[r]*w
                block[i][i] += g
                block[j][j] += g
                block[i][j] = block[j][i] = -g
            assembly.add_block(nodes, nodes, (0.,)*n, block)
        return assembly.finish()[1]


@dataclass(frozen=True)
class Segment:
    key: str
    kind: str
    value: float
    nodes: tuple[int, ...]  # directed chain on this mesh


@dataclass(frozen=True)
class Electrode:
    keys: tuple[str, ...]
    voltage: float
    charge: float


@dataclass
class Solution:
    phi: np.ndarray
    relative: np.ndarray  # for field differences at large common bias
    electrodes: list[Electrode]
    lengths: dict[str, float]
    body: float
    sheet: float
    balance: float
    residual: float
    capacitance: float | None


def _conditions(mesh, segments):
    n = len(mesh.points)
    sheet = np.zeros(n)
    lengths, potential = {}, {}
    used, links, labels = set(), defaultdict(set), defaultdict(list)
    charged = False
    for s in segments:
        if (not isinstance(s.key, str) or not s.key or s.key in lengths
                or s.kind not in ('potential', 'surfaceCharge')):
            raise ValueError(f"未知或重複的條件 {s.key}")
        v = _number(s.value)
        nodes = _indices(s.nodes, n)
        if len(nodes) < 2:
            raise ValueError(f"{s.key} 需要兩端點")
        fixed = s.kind == 'potential'
        lengths[s.key] = 0.
        p, q = mesh.points[nodes[0]], mesh.points[nodes[-1]]
        dx, dy = q[0]-p[0], q[1]-p[1]
        for a, b in pairwise(nodes):
            edge = _edge(a, b)
            if edge not in mesh.sides or edge in used:
                raise ValueError(f"{s.key} 有缺口或重複格邊 {edge}")
            used.add(edge)
            u, w = mesh.points[a], mesh.points[b]
            length = dist(u, w)
            if ((w[0]-u[0])*dx + (w[1]-u[1])*dy <= 0 or
                    abs((w[0]-u[0])*dy - (w[1]-u[1])*dx) > 1e-12*length*dist(p, q)):
                raise ValueError(f"{s.key} 需要連續同向的直線格邊")
            lengths[s.key] += length
            if fixed:
                for i, j in ((a, b), (b, a)):
                    if potential.setdefault(i, v) != v:
                        raise ValueError(f"{s.key} 在頂點 {i} 發生電位衝突")
                    links[i].add(j)
            else:
                if None in mesh.sides[edge]:
                    raise ValueError(f"{s.key} 面電荷須在內部")
                sheet[a] += v*length/2
                sheet[b] += v*length/2
                charged |= v != 0
        if fixed:
            labels[nodes[0]].append(s.key)
    if not potential:
        raise ValueError("至少指定一段電位")
    # Group only via constrained edges. Adjacent isolated electrodes stay distinct.
    groups = []
    for i in potential:
        if i not in links:
            continue
        todo, nodes, names = [i], [], []
        while todo:
            j = todo.pop()
            if j in links:
                todo.extend(links.pop(j))
                nodes.append(j)
                names.extend(labels[j])
        groups.append((tuple(names), potential[i], nodes))
    return groups, lengths, sheet, charged


def solve(mesh, epsilon, segments, charge=None, *, linear_solver: LinearSolver | None = None):
    """Absolute epsilon [F/m], potentials [V], sheets [C/m²], integrated body load [C/m]."""
    groups, lengths, sheet, charged = _conditions(mesh, segments)
    body = np.zeros_like(sheet) if charge is None else np.array([_number(q) for q in charge])
    if body.shape != sheet.shape:
        raise ValueError("每個頂點須提供一個體電荷積分值")
    matrix = mesh.stiffness(epsilon)
    rhs = body + sheet
    free = np.ones(len(rhs), dtype=bool)
    ref = groups[0][1]
    phi = np.zeros_like(rhs)
    for _, v, nodes in groups:
        free[nodes] = False
        phi[nodes] = v-ref
    with solver_trial(linear_solver), np.errstate(over='raise', invalid='raise', divide='raise'):
        if free.any():
            try:
                phi[free] = solve_linear(matrix[free][:, free], (rhs - matrix @ phi)[free],
                                         solver=linear_solver)
            except LinearSolveError as exc:
                raise ValueError(f"線性求解失敗，請檢查網格與電極（{exc}）") from exc
        residual = matrix @ phi - rhs
        if not np.isfinite(residual).all() or not np.isfinite(phi).all():
            raise ValueError("電位或殘差超出數值範圍")
        electrodes = [Electrode(names, v, fsum(residual[nodes])) for names, v, nodes in groups]
        cap = None
        if len(groups) == 2 and groups[0][1] != groups[1][1] and not charged and not body.any():
            lo, hi = sorted(electrodes, key=lambda e: e.voltage)
            cap = hi.charge/(hi.voltage-lo.voltage)
        balance = fsum(e.charge for e in electrodes) + fsum(sheet) + fsum(body)
        return Solution(phi+ref, phi, electrodes, lengths, fsum(body), fsum(sheet), balance,
                        float(np.max(abs(residual[free]), initial=0.)), cap)
