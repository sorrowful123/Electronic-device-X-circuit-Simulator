"""Image-charge benchmarks in a homogeneous dielectric above a grounded plane."""

import argparse
from dataclasses import dataclass
import json
from math import acosh, ceil, log1p, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.constants import epsilon_0
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from device import Mesh1D
from examples._box import box_matrix


# Coordinates in μm, voltage in V. Charge and capacitance per metre along z.
R, H, VOLTAGE = 0.75, 1.25, 1.
A = sqrt(H*H - R*R)
BETA = acosh(H/R)
EPSILON = 3.9*epsilon_0
C_INF = 2*pi*EPSILON / BETA
PROBE = (H-R)/2
E_INF = -2*A*VOLTAGE / (BETA*(A*A-PROBE**2))  # Ey at (0, PROBE), V/μm
RESOLUTIONS = (4, 8, 16, 32)
RADII = (5, 10, 20, 50, 100)
CORE = 3  # μm, half-width and height of fixed observation window


def potential(x, y):
    """Exact voltage in the upper half-plane, excluding (0, A)."""
    return VOLTAGE / BETA * np.log(np.hypot(x, y+A) / np.hypot(x, y-A))


@dataclass
class Result:
    phi: np.ndarray         # V, bottom to top, left to right
    field: float            # Ey at the gap midpoint [V/μm]
    charge: float           # line source or cylinder reaction [C/m]
    error: float            # peak exterior voltage error [V]
    residual: float         # peak free-row residual [C/m]
    balance: float          # absolute net charge including the frame [C/m]


@dataclass
class Comparison:
    x: np.ndarray
    y: np.ndarray
    line: Result | None
    wire: Result
    ground_line: Result | None = None
    ground_wire: Result | None = None
    intersection: Result | None = None


def _peak(values):
    return float(np.max(np.abs(values)))


def _axis(n, radii):
    if n not in RESOLUTIONS or not isinstance(n, int):
        raise ValueError("請使用指定的網格密度")
    if radii is None:
        return np.arange(4*n+1) / n
    if radii not in RADII:
        raise ValueError("請使用指定的畫布尺度")
    # Stretch the mesh outside the observation window. The logarithmic map
    # fits the last cell to the frame without leaving a narrow sliver.
    length = R*radii
    span = log1p(0.1*n*(length-CORE))
    count = ceil(span/log1p(0.1))
    tail = CORE + np.expm1(np.linspace(0., span, count+1)[1:]) / (0.1*n)
    tail[-1] = length
    return np.concatenate((np.arange(CORE*n+1)/n, tail))


def _circle_matrix(matrix, xx, yy, wire, n):
    """Shorten dielectric links to the circular Dirichlet boundary on a uniform grid."""
    # x and y are in μm. On each crossing, find the exterior endpoint and
    # project the circle onto the edge axis. A hit at the other vertex gives d=h.
    ids = np.arange(wire.size).reshape(wire.shape)
    changes = []
    for axis, along, across in ((0, yy-H, xx), (1, xx, yy-H)):
        first = ids[np.nonzero(np.diff(wire, axis=axis))]
        second = first + (wire.shape[1] if axis == 0 else 1)
        outside = np.where(wire.ravel()[first], second, first)
        d = np.abs(along.ravel()[outside]) - np.sqrt(R**2 - across.ravel()[outside]**2)
        # Retain dual width h. Add the same increment to the free equation
        # and to the reaction at the fixed potential, with opposite flux.
        delta = EPSILON * (1/(n*d) - 1)
        rows = np.concatenate((first, second, first, second))
        cols = np.concatenate((first, second, second, first))
        values = np.concatenate((delta, delta, -delta, -delta))
        changes.append(coo_matrix((values, (rows, cols)), shape=matrix.shape))
    return matrix + changes[0] + changes[1]


def compare(n, radii=None, *, circle=False):
    """Pair the staircase cylinder with a line source or a circle on the same grid."""
    if circle and radii is not None:
        raise ValueError("圓周對照只適用固定畫布與均勻格距")
    y = _axis(n, radii)
    x = np.concatenate((-y[:0:-1], y))
    matrix = box_matrix(Mesh1D(x*1e-6), Mesh1D(y*1e-6), np.full(len(y)-1, EPSILON))
    xx, yy = np.meshgrid(x, y)
    frame = (np.abs(xx) == x[-1]) | (yy == 0) | (yy == y[-1])
    radius2 = xx**2 + (yy-H)**2
    wire = radius2 <= R*R
    exterior = radius2 >= R*R
    if radii is not None:
        exterior &= (np.abs(xx) <= CORE) & (yy <= CORE)
    exact = potential(xx[exterior], yy[exterior])
    center = len(x)//2
    probe = int(PROBE*n)

    def solve(cylinder, grounded=False, stiffness=matrix):
        phi = np.zeros_like(xx)
        rhs = np.zeros_like(xx)
        if not grounded:
            phi[frame] = potential(xx[frame], yy[frame])
        if cylinder:
            phi[wire] = VOLTAGE
            free = ~(frame | wire)
        else:
            # Integrated line charge, not a volumetric density.
            rhs[int(A*n), center] = C_INF*VOLTAGE
            free = ~frame
        indices = free.ravel()
        load = rhs.ravel() - stiffness @ phi.ravel()
        phi[free] = spsolve(stiffness[indices][:, indices], load[indices])
        reaction = (stiffness @ phi.ravel()).reshape(phi.shape) - rhs
        charge = float(reaction[wire].sum() if cylinder else rhs.sum())
        balance = abs(charge + float(reaction[frame].sum()))
        residual = _peak(reaction[free])
        if not (balance < 1e-21 and residual < 1e-22 and np.isfinite(phi).all()):
            raise ValueError("電荷收支或內點殘差超界")
        field = (phi[probe-1, center]-phi[probe+1, center]) * (n/2)
        return Result(phi, float(field), charge, _peak(phi[exterior]-exact), residual, balance)

    if circle:
        return Comparison(x, y, None, solve(True),
                          intersection=solve(True, stiffness=_circle_matrix(matrix, xx, yy, wire, n)))
    case = Comparison(x, y, solve(False), solve(True))
    if radii is not None:
        case.ground_line = solve(False, grounded=True)
        case.ground_wire = solve(True, grounded=True)
    return case


def summarize(case):
    """Keep full-precision metrics and a compact voltage map of the common window."""
    if case.line is None:
        raise ValueError("離線報告需要線電荷與圓柱兩個模型")
    row = dict(length=float(case.y[-1]), step=float(case.y[1]),
               nx=len(case.x)-1, ny=len(case.y)-1)
    for key in ("line", "wire", "ground_line", "ground_wire"):
        result = getattr(case, key)
        if result is None:
            continue
        window = result.phi[case.y <= CORE][:, np.abs(case.x) <= CORE]
        row[key] = dict(field=result.field, charge=result.charge, error=result.error,
                        balance=result.balance, residual=result.residual,
                        map=np.rint(window*10000).astype(int).tolist())
    return row


def table(rows):
    q_ref = C_INF*VOLTAGE
    text = [f"無界解析值　C′ = {C_INF*1e12:.6f} pF/m　間隙 Ey = {E_INF:.8f} V/μm",
            "固定畫布 8 × 4 μm　左右與上緣取解析電位　下緣接地",
            "間距(nm)　圓外最大誤差(mV) 線/柱　Ey(V/μm) 線/柱　C′(pF/m)　電容總偏差"]
    for row in rows:
        if "ground_wire" in row:
            continue
        line, wire = row["line"], row["wire"]
        text.append(f"{1000*row['step']:8g}　{1000*line['error']:9.4f} / {1000*wire['error']:8.4f}"
                    f"　{line['field']:.6f} / {wire['field']:.6f}　{wire['charge']*1e12/VOLTAGE:.5f}"
                    f"　{100*(wire['charge']/q_ref-1):+.4f}%")
    text.extend(["放大畫布　L 為半寬及高度　外框影響 = (接地 − 同網格解析邊界) / 無界解析值",
                 "L　接地 Ey(V/μm) 線/柱　接地 C′(pF/m)　電容總偏差　電容外框影響　Ey 外框影響 線/柱"])
    for row in rows:
        if "ground_wire" not in row:
            continue
        line, wire = row["ground_line"], row["ground_wire"]
        text.append(f"{row['length']/R:3g}R　{line['field']:.6f} / {wire['field']:.6f}"
                    f"　{wire['charge']*1e12/VOLTAGE:.5f}　{100*(wire['charge']/q_ref-1):+.4f}%"
                    f"　{100*(wire['charge']-row['wire']['charge'])/q_ref:+.4f}%"
                    f"　{100*(line['field']-row['line']['field'])/E_INF:+.6f}%"
                    f" / {100*(wire['field']-row['wire']['field'])/E_INF:+.6f}%")
    runs = [row[key] for row in rows for key in ("line", "wire", "ground_line", "ground_wire")
            if key in row]
    text.append(f"{len(runs)} 次求解　最大電荷不平衡 {max(r['balance'] for r in runs):.3g} C/m"
                f"　最大內點殘差 {max(r['residual'] for r in runs):.3g} C/m")
    return "\n".join(text)


def report(rows):
    """Render both prescribed sweeps, including the paired controls at every L."""
    expected = [(4., 1/n, False) for n in RESOLUTIONS]
    expected.extend((r*R, 1/RESOLUTIONS[-1], True) for r in RADII)
    actual = [(r["length"], r["step"], "ground_wire" in r) for r in rows]
    if actual != expected or any(("ground_wire" in r) != ("ground_line" in r) for r in rows):
        raise ValueError("報告需要依序提供完整的網格與畫布試算")
    data = dict(rows=rows, cap=C_INF, field=E_INF, radius=R, height=H, source=A,
                voltage=VOLTAGE, core=CORE, probe=PROBE)
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    return template.replace("__IMAGE_DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description="線電荷、圓柱與接地平板的有限畫布驗證")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--report", type=Path, help="儲存離線互動報告（.html）")
    output.add_argument("--circle", action="store_true", help="在相同網格比較圓柱階梯近似與圓周交點")
    args = parser.parse_args()
    if args.report and args.report.suffix.lower() != ".html":
        parser.error("請指定 .html 報告檔")
    try:
        if args.circle:
            print("h(nm) 方法 C′(pF/m) Ey(V/μm) 最大電位誤差(mV) 電容偏差(%) 電場偏差(%)")
            for n in RESOLUTIONS:
                case = compare(n, circle=True)
                for name, f in (("階梯", case.wire), ("交點", case.intersection)):
                    cap = f.charge/VOLTAGE
                    print(f"{1000/n:g} {name} {cap*1e12:.6f} {f.field:.7f} {f.error*1000:.6f} "
                          f"{100*(cap/C_INF-1):+.6f} {100*(f.field/E_INF-1):+.6f}")
            return
        rows = [summarize(compare(n)) for n in RESOLUTIONS]
        rows.extend(summarize(compare(RESOLUTIONS[-1], r)) for r in RADII)
        print(table(rows))
        if args.report:
            args.report.write_text(report(rows), encoding="utf-8")
            print(f"報告已寫入 {args.report}")
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
