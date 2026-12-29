"""Steady-state nMOS on locally refined silicon with an explicit conforming oxide."""

from dataclasses import dataclass
from math import asinh, isfinite

import numpy as np
from scipy.sparse import block_diag, coo_matrix, csr_matrix

from .dd2d import _check_limit
from .local_stitch import Change, LocalBox
from .mesh import is_real_scalar
from .nmos import DEPTH, ND, NMOS, NMOSParameters, TransistorPoint
from .plane import Mesh2D
from .pn import EPS, NI
from .stitching import QuadTree


@dataclass(frozen=True)
class _Silicon:
    points: np.ndarray
    areas: np.ndarray


@dataclass(frozen=True)
class _Stack:
    points: np.ndarray
    oxide: Mesh2D
    oxide_ids: np.ndarray


class _StitchedNMOS(NMOS):
    """One DC revision. Silicon node IDs remain stable, oxide IDs may change."""

    def __init__(self, grid):
        box = grid.box
        self.length_um = grid.length_um
        self.parameters = parameters = grid.parameters
        self._bulk = -asinh(parameters.acceptors/(2*NI))
        # The tree uses dyadic coordinates in nm for exact contact and gate tests.
        xy = np.asarray(box.points)
        x, y = xy.T
        width = grid.width
        self.source = np.array(box.edge_chain((0, 0), (0, 40)))
        self.drain = np.array(box.edge_chain((width, 0), (width, 40)))
        self.body = np.array(box.edge_chain((0, 2000), (width, 2000)))
        self.contacts = self.drain, self.source, self.body
        self.surface = np.array(box.edge_chain((0, 0), (width, 0)))
        self.center = int(self.surface[np.flatnonzero(x[self.surface] == width/2).item()])
        self.gate = np.flatnonzero((x[self.surface] >= 250) & (x[self.surface] <= width-250))
        points = np.column_stack((x-width/2, y))*1e-9
        si = _Silicon(points, np.asarray(box.areas)*1e-18)
        doping = np.asarray(box.body)/np.asarray(box.areas)
        weights = {(i, j): -g for i, row in enumerate(box.rows) for j, g in row.items() if i < j}
        self._init_transport(si, doping, weights, self.contacts,
                             parameters.thermal_voltage, parameters.electron_mobility)

        # Match every silicon surface vertex to exactly one oxide boundary vertex.
        self.x = points[self.surface, 0]
        m = grid.oxide_layers
        self.offset = len(self.x)*m
        oxide_y = np.linspace(-parameters.oxide_thickness, 0., m+1)
        ox = Mesh2D.rectangles(self.x, oxide_y, [['oxide']*(len(self.x)-1)]*m)
        ox_ids = np.r_[np.arange(self.offset), self.offset+self.surface]
        stack_points = np.vstack((ox.points[:self.offset], points))
        self.stack = _Stack(stack_points, ox, ox_ids)
        kox = ox.stiffness({'oxide':parameters.oxide_permittivity*self.vt}).tocoo()
        silicon = box.stiffness()*(EPS*self.vt)
        zero = csr_matrix((self.offset, self.offset))
        matrix = block_diag((zero, silicon), format='csr')
        matrix += coo_matrix((kox.data, (ox_ids[kox.row], ox_ids[kox.col])), shape=matrix.shape)
        self._init_poisson(matrix)


@dataclass(frozen=True)
class Restart:
    """Transferred Newton predictor. Only solve() produces an accepted operating point."""
    device: NMOS
    initial: np.ndarray
    change: Change
    bias: tuple

    def solve(self, *, max_iterations=60, linear_solver=None):
        _check_limit(max_iterations)
        return self.device._solve_initial(self.initial, *self.bias, max_iterations,
                                          linear_solver, True)


class AdaptiveNMOS:
    """Refine a converged DC solution. One mutable grid owns immutable device revisions."""

    def __init__(self, length_um=.5, *, mode='boundary', diagonal='uniform', oxide_layers=4,
                 parameters=NMOSParameters()):
        if (not is_real_scalar(length_um) or length_um not in (.5, 1.)
                or not isinstance(parameters, NMOSParameters)):
            raise ValueError('expected a 0.5 or 1 um nMOS and NMOSParameters')
        if type(oxide_layers) is not int or oxide_layers < 1:
            raise ValueError('expected a positive oxide layer count')
        self.length_um = length_um
        self.width = width = int(length_um*1000)+500
        self.oxide_layers = oxide_layers
        self.diagonal = diagonal
        self.parameters = parameters
        self.pitch = pitch = 40 if width % 40 == 0 else 20
        depth = DEPTH*1e9
        tree = QuadTree([['Si']*(width//pitch)]*(2000//pitch), pitch)
        # Every n+/p edge and both contact ends must be geometrical edges/vertices.
        while pitch > 10:
            tree = tree.refine(k for k in tree.leaves if k.y*self._h(tree, k) < 100)
            pitch //= 2

        def seed(k):
            h = self._h(tree, k)
            x, y = (k.x+.5)*h, (k.y+.5)*h
            side = min(x, width-x)
            return (y < 10 or (abs(side-250) < 10 and y < depth+10)
                    or (side < 250 and abs(y-depth) < 10))

        tree = tree.refine(filter(seed, tree.leaves))

        def doping(x, y):
            # Integral samples are inside a single material, including at a junction.
            return np.where((y < depth) & ((x < 250) | (x > width-250)), ND, -parameters.acceptors)

        self.box = LocalBox(tree, mode, density=doping, diagonal=diagonal)
        self.device = _StitchedNMOS(self)

    @staticmethod
    def _h(tree, k):
        return tree.pitch/(1 << k.level)

    def _check(self, point):
        if not isinstance(point, TransistorPoint) or point.device is not self.device:
            raise ValueError('need a converged point on the current mesh revision')

    def mark(self, point, *, depth_nm=20.):
        """Apply a tighter drop limit at the surface and down to depth_nm (cell centers)."""
        self._check(point)
        if not is_real_scalar(depth_nm) or not isfinite(depth_nm) or depth_nm < 0:
            raise ValueError("expected nonnegative finite depth in nm")
        v = point.psi[self.device.offset:]
        marked = []
        for k, patch in self.box.patches.items():
            values = [v[i] for tri in patch.cells for i in tri]
            y = (k.y+.5)*self.pitch/(1 << k.level)
            limit = .25 if k.y == 0 or y < depth_nm else 2.
            if max(values)-min(values) > limit*self.device.vt:
                marked.append(k)
        return marked

    def refine(self, point, keys, *, transfer='bilinear'):
        """Refine once, interpolate u and physical quasi-Fermi variables, then reapply BCs."""
        self._check(point)
        if transfer not in ('p1', 'bilinear'):
            raise ValueError('unknown potential transfer')
        old = self.device
        bias = point.gate, point.drain, point.source, point.body
        u, a, b, shift, *_ = old._fields(point.state, point.gate, point.drain,
                                     source=point.source, body=point.body)
        change = self.box.refine(keys)
        new = _StitchedNMOS(self)
        oxide = u[:old.offset].reshape(self.oxide_layers, -1)
        uox = np.concatenate([np.interp(new.x, old.x, line) for line in oxide])
        v = np.r_[uox, change.prolong(u[old.offset:], transfer)]
        # a contains a discontinuous reference offset at x=0. Transfer the
        # difference from that reference, retaining small drops on existing edges.
        next_shift = np.where(new._right, point.drain-point.body,
                              point.source-point.body)/new.vt
        a = change.prolong(a, transfer)+(next_shift-change.prolong(shift, transfer))
        b = change.prolong(b, transfer)
        initial = np.r_[v[new.pot], a[new.free], b[new.free]]
        self.device = new
        return Restart(new, initial, change, bias)
