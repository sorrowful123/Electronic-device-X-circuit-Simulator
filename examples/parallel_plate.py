"""CPU Box-method check for a two-layer capacitor exported from Device Lab.

Run python3 -m examples.parallel_plate [device-mesh.json] from the repo root.
The electrode normal points along the increasing x or y coordinate. All
internal lengths are in m and charges are per metre of out-of-plane depth.
"""

import argparse
from dataclasses import dataclass, replace
import json
from math import isfinite
from pathlib import Path
import warnings

import numpy as np
from scipy.constants import epsilon_0
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from assembly import Assembly
from device import Mesh1D
from device.mesh import is_real_scalar


DEFAULT_MESH = Path(__file__).with_suffix(".json")
# Illustrative static relative permittivities, not a process material library.
RELATIVE = {"SiO₂": 3.9, "Si₃N₄": 7.5}


@dataclass(frozen=True)
class Plate:
    axis: str
    normal: Mesh1D
    tangent: Mesh1D
    interface: int
    materials: tuple[str, str]
    voltages: tuple[float, float]
    sigma: float

    @property
    def epsilon(self):
        return epsilon_0 * np.array([RELATIVE[name] for name in self.materials])


def _number(value):
    if not is_real_scalar(value) or not isfinite(value):
        raise ValueError("需要有限實數")
    return float(value)


def _conditions(edges, axis, depth, span, interface):
    """Check the endpoints against the grid too, regardless of drawing order."""
    if not isinstance(edges, list):
        raise ValueError("缺少邊界條件")
    values = {}
    for edge in edges:
        grid = edge.get("grid") if isinstance(edge, dict) else None
        if not isinstance(grid, dict):
            raise ValueError("邊界必須對齊格線")
        i = grid.get("index")
        if (any(type(grid.get(k)) is not int for k in ("index", "first", "last"))
                or i not in (0, interface, len(depth)-1) or i in values
                or grid["first"] != 0 or grid["last"] != len(span)-1 or grid.get("axis") != axis):
            raise ValueError("只接受完整且不重複的電極或介面格線")
        points = [[s, depth[i]] if axis == "y" else [depth[i], s] for s in (span[0], span[-1])]
        ends = edge.get("points")
        if (ends not in (points, points[::-1])
                or any(not is_real_scalar(v) for p in ends for v in p)):
            raise ValueError("邊界端點與格線不符")
        kind, unit = ("surfaceCharge", "C/m²") if i == interface else ("potential", "V")
        if edge.get("kind") != kind or edge.get("unit") != unit:
            raise ValueError(f"格線 {i} 須指定 {kind} ({unit})")
        values[i] = _number(edge.get("value"))
    if 0 not in values or len(depth)-1 not in values:
        raise ValueError("兩側電極均須指定電位")
    return (values[0], values[len(depth)-1]), values.get(interface, 0.0)


def read_plate(data: dict) -> Plate:
    """Require two uniform layers and no unmodelled geometry or volume charge."""
    if (not isinstance(data, dict) or data.get("unit") != "μm"
            or data.get("order") != "cells[y][x], bottom to top, left to right"
            or data.get("sampled") is not False or data.get("curved") is not False):
        raise ValueError("請匯入以 μm 計的直邊幾何網格")
    source = data.get("source")
    if (not isinstance(source, dict) or source.get("kind") != "gaussian"
            or _number(source.get("amp")) != 0):
        raise ValueError("平板案例要求體電荷為零，請把高斯源項振幅設為 0")
    x, y, cells = (data.get(k) for k in ("x", "y", "cells"))
    if not all(isinstance(v, list) and v for v in (x, y, cells)):
        raise ValueError("缺少 x、y 或 cells")
    nx, ny = len(x)-1, len(y)-1
    if (nx < 1 or ny < 1 or nx*ny > 120_000 or len(cells) != ny
            or any(not isinstance(row, list) or len(row) != nx for row in cells)
            or any(type(v) is not int or not 1 <= v <= 6 for row in cells for v in row)):
        raise ValueError("須使用完整填色且符合格線數的矩形網格，最多 120000 格")

    # Canonical order is always [normal, tangent], from low to high coordinates.
    ids = np.asarray(cells)
    axis, depth, span = "y", y, x
    if not np.all(ids == ids[:, :1]):
        axis, depth, span, ids = "x", x, y, ids.T
    changes = np.flatnonzero(np.diff(ids[:, 0])) + 1
    if len(changes) != 1 or not np.all(ids == ids[:, :1]):
        raise ValueError("需要兩個區域，以單一水平或垂直介面分隔")
    interface = int(changes[0])
    regions = data.get("regions")
    names = []
    for i in (ids[0, 0], ids[-1, 0]):
        region = regions.get(str(i)) if isinstance(regions, dict) else None
        name = region.get("material") if isinstance(region, dict) else None
        if not isinstance(name, str) or name not in RELATIVE:
            raise ValueError("此驗證範例只提供 SiO₂ 和 Si₃N₄ 的示範介電常數")
        names.append(name)
    voltage, sigma = _conditions(data.get("boundaries"), axis, depth, span, interface)

    def mesh(coords):
        return Mesh1D(tuple(_number(v)*1e-6 for v in coords))

    return Plate(axis, mesh(depth), mesh(span), interface, tuple(names), voltage, sigma)


def assemble(plate: Plate):
    """Return stiffness and free charge per unit depth before fixing electrodes."""
    n, t = plate.normal, plate.tangent
    width = t.n_vertices
    eps = plate.epsilon
    assembly = Assembly(width*n.n_vertices)
    for j, h in enumerate(n.edge_lengths):
        e = eps[int(j >= plate.interface)]
        for i, w in enumerate(t.edge_lengths):
            k = j*width + i
            nodes = (k, k+1, k+1+width, k+width)
            # Each rectangular cell supplies half a dual face to each edge.
            a, b = e*h/(2*w), e*w/(2*h)
            c = a+b
            assembly.add_block(nodes, nodes, (0, 0, 0, 0), (
                ( c, -a,  0, -b), (-a,  c, -b,  0),
                ( 0, -b,  c, -a), (-b,  0, -a,  c),
            ))
    rhs, matrix = assembly.finish()
    row = plate.interface * width
    rhs[row:row+width] = plate.sigma * np.asarray(t.control_lengths)
    return matrix, rhs


@dataclass
class Result:
    phi: np.ndarray              # vertex potential [V], indexed [normal, tangent]
    field: np.ndarray            # normal edge field [V/m]
    displacement: np.ndarray     # normal edge displacement [C/m²]
    charges: tuple[float, float] # signed electrode charges [C/m]
    exact: np.ndarray            # reference potential at each depth [V]
    errors: dict[str, float]


def _reference(plate):
    """Series capacitors with a charged common node, independent of the mesh solve."""
    z = np.asarray(plate.normal.x)
    mid = z[plate.interface]
    lengths = np.array([mid-z[0], z[-1]-mid])
    g = plate.epsilon / lengths
    bias = plate.voltages[1] - plate.voltages[0]
    vm = (g[1]*bias + plate.sigma) / g.sum()
    phi = np.interp(z, (z[0], mid, z[-1]), (0., vm, bias))
    field = np.array([-vm, vm-bias]) / lengths
    return phi, field


def solve(plate: Plate) -> Result:
    """Solve all interior vertices, including the two insulating lateral edges."""
    matrix, rhs = assemble(plate)
    rows, cols = plate.normal.n_vertices, plate.tangent.n_vertices
    phi = np.zeros((rows, cols))
    # Work relative to the first electrode to avoid subtracting a large
    # common bias across nanometre intervals when computing the field.
    reference = plate.voltages[0]
    phi[-1] = plate.voltages[1] - reference
    interior = slice(cols, -cols)
    with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            free = matrix[interior, interior]
            load = (rhs - matrix @ phi.ravel())[interior]
            phi[1:-1] = spsolve(free, load).reshape(rows-2, cols)
        except MatrixRankWarning as exc:
            raise ValueError("平板矩陣奇異，請檢查格線與邊界") from exc
        if not np.isfinite(phi).all():
            raise ValueError("電位解包含非有限值")
        # Original electrode rows measure the reaction charges, not voltage errors.
        residual = (matrix @ phi.ravel() - rhs).reshape(phi.shape)
        q0, q1 = float(residual[0].sum()), float(residual[-1].sum())
        width = plate.tangent.x[-1] - plate.tangent.x[0]
        k = plate.interface
        layer = (np.arange(rows-1) >= k).astype(int)
        field = -np.diff(phi, axis=0) / np.asarray(plate.normal.edge_lengths)[:, None]
        disp = plate.epsilon[layer, None] * field
        lateral = -np.diff(phi, axis=1) / np.asarray(plate.tangent.edge_lengths)
        exact, e_ref = _reference(plate)

        def peak(array):
            return float(np.max(np.abs(array)))

        errors = {
            "potential": peak(phi - exact[:, None]),
            "field": peak(field - e_ref[layer, None]),
            "tangent": peak(lateral),
            "jump": peak(disp[k] - disp[k-1] - plate.sigma),
            "balance": abs(q0 + q1 + plate.sigma*width),
            "residual": peak(residual[1:-1]),
        }
        # These are benchmark tolerances, not stopping rules for arbitrary devices.
        e_scale = peak(e_ref)
        d_scale = peak(plate.epsilon*e_ref)
        limits = {
            "potential": 1e-10 * max(1., peak(exact)),
            "field": 1e-5 + 1e-8*e_scale,
            "tangent": 1e-5 + 1e-8*e_scale,
            "jump": 1e-14 + 1e-8*d_scale,
            "balance": 1e-21 + 1e-8*d_scale*width,
            "residual": 1e-21 + 1e-10*d_scale*width,
        }
        for key, value in errors.items():
            if not isfinite(value) or not isfinite(limits[key]) or value > limits[key]:
                raise ValueError(f"{key} 未通過驗證，誤差 {value:.4g}，上限 {limits[key]:.4g}")
        phi += reference
        exact += reference
    return Result(phi, field, disp, (q0, q1), exact, errors)


def report(plate: Plate, original: Result) -> str:
    """Embed the selected cross-section and two comparison solves, no external files."""
    magnitude = abs(plate.sigma) or 20e-6
    k = plate.interface
    z = plate.normal.x
    # Use the grid line nearest the mid-span, retaining the interface and endpoints.
    span = plate.tangent.x
    column = int(np.argmin(np.abs(np.asarray(span) - (span[0]+span[-1])/2)))
    indices = sorted(set(np.linspace(0, len(z)-1, min(41, len(z)), dtype=int).tolist() + [k]))
    cases = []
    for sigma in (-magnitude, 0., magnitude):
        r = original if sigma == plate.sigma else solve(replace(plate, sigma=sigma))
        cases.append(dict(
            sigma=sigma, phi=r.phi[indices, column].tolist(), exact=r.exact[indices].tolist(),
            field=r.field[[k-1, k], column].tolist(), disp=r.displacement[[k-1, k], column].tolist(),
            charges=r.charges, errors=r.errors,
        ))
    # Data is numeric except for the validated axis and the two material labels.
    payload = dict(axis=plate.axis, materials=plate.materials,
                   relative=[RELATIVE[m] for m in plate.materials], input=plate.sigma,
                   z=[z[i]*1e6 for i in indices], k=indices.index(k), cases=cases,
                   nx=(plate.normal if plate.axis == "x" else plate.tangent).n_edges,
                   ny=(plate.normal if plate.axis == "y" else plate.tangent).n_edges,
                   width=(span[-1]-span[0])*1e6, at=span[column]*1e6)
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    return template.replace("__PLATE_DATA__", json.dumps(payload, ensure_ascii=False, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description="驗證 Device Lab 匯出的雙層介電質平板網格")
    parser.add_argument("mesh", type=Path, nargs="?", default=DEFAULT_MESH, help="device-mesh.json")
    parser.add_argument("--report", type=Path, help="另存離線互動報告（.html）")
    args = parser.parse_args()
    try:
        plate = read_plate(json.loads(args.mesh.read_text(encoding="utf-8")))
        result = solve(plate)
        if args.report:
            if args.report.suffix.lower() != ".html" or args.report.resolve() == args.mesh.resolve():
                raise ValueError("請指定獨立的 .html 報告檔")
            args.report.write_text(report(plate, result), encoding="utf-8")
    except (ValueError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))

    k = plate.interface
    print(f"雙層平板驗證通過　{result.phi.size} 頂點　法向 +{plate.axis}　σ = {plate.sigma:.8g} C/m²")
    print(f"介面電位 {result.phi[k, 0]:.6f} V　解析值 {result.exact[k]:.6f} V")
    for i, j in enumerate((k-1, k)):
        name = plate.materials[i]
        print(f"{name} (εᵣ = {RELATIVE[name]})　E = {result.field[j, 0]:.8g} V/m　"
              f"D = {result.displacement[j, 0]:.8g} C/m²　Q′ = {result.charges[i]:.8g} C/m")
    e = result.errors
    print(f"最大電位誤差 {e['potential']:.3g} V　法向場誤差 {e['field']:.3g} V/m　"
          f"切向場 {e['tangent']:.3g} V/m")
    print(f"跳量誤差 {e['jump']:.3g} C/m²　電荷不平衡 {e['balance']:.3g} C/m　"
          f"最大內點殘差 {e['residual']:.3g} C/m")
    if args.report:
        print(f"報告已寫入 {args.report}")


if __name__ == "__main__":
    main()
