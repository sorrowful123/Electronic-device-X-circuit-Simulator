"""Validated CAD export → fixed Box problem. Coordinates in μm only at the JSON boundary."""

from dataclasses import asdict
from math import isfinite

import numpy as np
from scipy.constants import epsilon_0
from scipy.special import ndtr

from device.mesh import is_real_scalar
from device.plane import Mesh2D, Segment, solve

RELATIVE = {"SiO₂": 3.9, "Si₃N₄": 7.5, "Air": 1., "Si": 11.7}


def _number(v, label):
    if not is_real_scalar(v) or not isfinite(v):
        raise ValueError(f"{label} 須為有限實數")
    return float(v)


def _axis(values, name):
    if not isinstance(values, list) or not 2 <= len(values) <= 120001:
        raise ValueError(f"請檢查 {name} 格線數")
    coords = np.array([_number(v, name) for v in values])
    if (np.diff(coords) <= 0).any():
        raise ValueError(f"{name} 格線須嚴格遞增")
    return coords


def _chains(records, x, y):
    if not isinstance(records, list):
        raise ValueError("缺少邊界條件")
    result = []
    remaining = 2*len(x)*len(y)
    for record in records:
        grid = record.get('grid') if isinstance(record, dict) else None
        if not isinstance(grid, dict) or grid.get('axis') not in ('x', 'y'):
            raise ValueError("請將條件設在水平或垂直格邊")
        key = record.get('key')
        vertical = grid['axis'] == 'x'
        depth, span = (x, y) if vertical else (y, x)
        i, a, b = (grid.get(k) for k in ('index', 'first', 'last'))
        if (any(type(v) is not int for v in (i, a, b))
                or not 0 <= i < len(depth) or not 0 <= a < b < len(span)):
            raise ValueError(f"{key} 格邊索引錯誤")
        remaining -= b-a
        if remaining < 0:
            raise ValueError("條件總長超過可用格邊")
        ends = record.get('points')
        if (not isinstance(ends, list) or len(ends) != 2 or
                any(not isinstance(p, list) or len(p) != 2 for p in ends)):
            raise ValueError(f"{key} 需要兩端點")
        ends = [[_number(v, key) for v in p] for p in ends]
        points = [[depth[i], span[j]] if vertical else [span[j], depth[i]] for j in (a, b)]
        if ends not in (points, points[::-1]):
            raise ValueError(f"{key} 實體端點與網格不符，請重新建網")
        indices = range(a, b+1) if ends == points else range(b, a-1, -1)
        nodes = tuple(j*len(x)+i if vertical else i*len(x)+j for j in indices)
        kind = record.get('kind')
        if (kind, record.get('unit')) not in (('potential', 'V'), ('surfaceCharge', 'C/m²')):
            raise ValueError(f"{key} 只支援電位 (V) 與內部面電荷 (C/m²)")
        result.append(Segment(key, kind, _number(record.get('value'), key), nodes))
    return result


def _materials(cells, table):
    if not isinstance(table, dict):
        raise ValueError("缺少材料表")
    epsilon, rho = {}, np.zeros(cells.shape)
    for k in np.unique(cells):
        region = table.get(str(k))
        label = ' ABCDEF'[k]
        if not isinstance(region, dict) or region.get('id') != label:
            raise ValueError(f"缺少區域 {label} 或編號不符")
        mat = region.get('material')
        if not isinstance(mat, str) or mat not in RELATIVE:
            raise ValueError(f"區域 {label} 需要已知介質，金屬請用指定電位線段")
        if mat == 'Si' and region.get('fixed') is not True:
            raise ValueError(f"區域 {label} 請確認矽視為固定介質")
        epsr = _number(region.get('epsr', RELATIVE[mat]), f"{label} 相對介電常數")
        if epsr <= 0:
            raise ValueError(f"{label} 相對介電常數須大於 0")
        epsilon[label] = epsr*epsilon_0
        rho[cells == k] = _number(region.get('rho', 0), f"{label} 體電荷")
    return epsilon, rho


def _gauss(axis, centre, sigma, lower=None):
    """Integral over each half interval, subtracting survival functions on the right."""
    mid = axis[:-1] + np.diff(axis)/2
    limits = np.vstack((axis[:-1], mid, axis[1:]))
    if lower is not None:
        limits = np.maximum(limits, lower)
    z = (limits-centre)/sigma
    a, b = z[:-1], z[1:]
    return sigma*np.sqrt(2*np.pi)*np.where(a > 0, ndtr(-a)-ndtr(-b), ndtr(b)-ndtr(a))


def _load(x, y, cells, rho, source):
    if not isinstance(source, dict) or source.get('kind') != 'gaussian':
        raise ValueError("缺少高斯源項設定")
    cx, cy, sigma, amp = (_number(source.get(k), k) for k in ('cx', 'cy', 'sigma', 'amp'))
    scope = source.get('scope')
    if sigma <= 0 or scope not in ('all', *'ABCDEF'):
        raise ValueError("請檢查源項區域與標準差")
    scale = _number(source.get('scale', 0 if amp == 0 else None), "高斯倍率 (C/m³)")
    peak = _number(amp*scale, "高斯振幅")
    lower = source.get('xmin')
    if lower is not None:
        lower = _number(lower, "x 下限")
    mask = np.ones_like(cells, dtype=bool) if scope == 'all' else cells == ' ABCDEF'.index(scope)
    warning = ''
    if peak and not mask.any():
        raise ValueError(f"源項引用的區域 {scope} 已消失，請復原、改選或關閉源項")
    if peak and lower is not None and not (mask & (x[1:] > lower)).any():
        warning = "高斯作用域為空，請檢查 x 下限"
    gx, gy = _gauss(x, cx, sigma, lower), _gauss(y, cy, sigma)
    base = rho * np.outer(np.diff(y), np.diff(x))/4
    charge = np.zeros((len(y), len(x)))
    for j in range(2):
        for i in range(2):
            part = base + (mask*peak)*np.outer(gy[j], gx[i])
            charge[j:j+len(y)-1, i:i+len(x)-1] += part
    # μm² × C/m³ → C/m. Keep the fixed-source flag even on cancellation.
    return charge.ravel()*1e-12, warning, bool(rho.any() or (peak and not warning))


def solve_plane(data):
    if (not isinstance(data, dict) or data.get('unit') != 'μm'
            or data.get('order') != 'cells[y][x], bottom to top, left to right'
            or data.get('sampled') is not False or data.get('curved') is not False):
        raise ValueError("請使用 μm 水平垂直 CAD 網格，曲邊、斜邊與取樣手繪尚未支援")
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        x, y = (_axis(data.get(k), k) for k in ('x', 'y'))
        rows = data.get('cells')
        nx, ny = len(x)-1, len(y)-1
        if (nx*ny > 120000 or not isinstance(rows, list) or len(rows) != ny
                or any(not isinstance(row, list) or len(row) != nx for row in rows)):
            raise ValueError("單元數與網格不符或超過 120000 格")
        for j, row in enumerate(rows):
            for i, k in enumerate(row):
                if type(k) is not int or not 1 <= k <= 6:
                    raise ValueError(f"({x[i]}, {y[j]}) μm 右上方單元空白或無效，請填入介質或空氣")
        cells = np.array(rows)
        eps, rho = _materials(cells, data.get('regions'))
        conditions = _chains(data.get('boundaries'), x, y)
        charge, warning, active = _load(x, y, cells, rho, data.get('source'))
        mesh = Mesh2D.rectangles(x*1e-6, y*1e-6, np.array(list(' ABCDEF'))[cells])
        result = solve(mesh, eps, conditions, charge)
        v = result.relative.reshape(ny+1, nx+1)
        ex = -np.diff(v, axis=1)/(np.diff(x)*1e-6)
        ey = -np.diff(v, axis=0)/(np.diff(y)*1e-6)[:, None]
        return dict(phi=result.phi.reshape(v.shape).tolist(), ex=ex.tolist(), ey=ey.tolist(),
                    electrodes=[asdict(e) for e in result.electrodes], lengths=result.lengths,
                    body=result.body, sheet=result.sheet, balance=result.balance,
                    residual=result.residual, capacitance=None if active else result.capacitance,
                    interfaceEdges=len(mesh.interfaces), warning=warning)
