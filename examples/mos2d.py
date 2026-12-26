"""Full and finite gates on the same 2D MOS stack. All raw quantities in SI."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from device.mos import COX, N0, P0, MOSCapacitor, VT
from device.mos2d import MOS2D
from device.plane import Mesh2D
from device.pn_solver import ConvergenceError


def stack(resolution):
    """Common grid with physical tips at ±250 and ±500 nm at every level."""
    if type(resolution) is not int or resolution < 2 or resolution % 2:
        raise ValueError("resolution must be an even integer >= 2")
    s = resolution
    r = np.expm1(np.linspace(0., 4., s+1))/np.expm1(4.)
    right = np.r_[250-250*r[::-1], 250+125*r[1:], 500-125*r[-2::-1], 500+500*r[1:]]
    x = 1e-9*np.r_[-right[:0:-1], right]
    line = MOSCapacitor(10*s, oxide_cells=s//2)
    y = np.array(line.mesh.x)
    regions = [[region]*(len(x)-1) for region in line.mesh.regions]
    return x, y, line, Mesh2D.rectangles(x, y, regions)


def _device(mesh, nx, margin):
    gate = range(margin, nx-margin)
    back = range(len(mesh.points)-nx, len(mesh.points))
    return MOS2D(mesh, gate, back)


def _measure(point, x, surface):
    psi = point.psi.reshape(-1, len(x))
    # Tangential field on edges along the oxide top and Si interface.
    ex = -np.diff(psi[[0, surface]], axis=1)/np.diff(x)
    return dict(charge=point.charge, capacitance=point.capacitance,
                silicon_charge=point.silicon_charge, back_charge=point.back_charge,
                imbalance=abs(point.charge+point.silicon_charge+point.back_charge),
                center=float(psi[surface, len(x)//2]), iterations=point.iterations,
                residual=point.residual, peak=float(abs(ex[0]).max()),
                lateral=float(abs(ex[1]).max()))


def scan(resolution=12, *, max_iterations=50):
    x, y, line, mesh = stack(resolution)
    m = line.oxide_cells
    data = dict(x=x.tolist(), y=y.tolist(), interface=m, resolution=resolution,
                vt=VT, cox=COX, p0=P0, n0=N0, cases=[], refinement=[],
                units=dict(x="m", y="m", length="m", gate="V", psi="V", center="V",
                           charge="C/m", capacitance="F/m", line_cap="F/m²",
                           line_charge="C/m²", peak="V/m", lateral="V/m"))
    profiles = {}
    for case, margin in enumerate((0, resolution, 3*resolution)):
        device = _device(mesh, len(x), margin)
        rows = []
        data["cases"].append(dict(length=device.gate_length, margin=margin, rows=rows))

        def step(i, previous):
            gate = i/40
            if previous is None:
                rows.append(dict(gate=gate, status="skipped", reason="earlier bias failed"))
                return None
            try:
                pt = device.solve(gate, previous[0], max_iterations=max_iterations)
            except ConvergenceError as exc:
                rows.append(dict(gate=gate, status="failed", reason=f"2D MOS: {exc}"))
                return None
            try:
                ref = line.solve(gate, previous[1], max_iterations=max_iterations)
            except ConvergenceError as exc:
                rows.append(dict(gate=gate, status="failed", reason=f"1D reference: {exc}"))
                return None
            key = f"g{case}_{i+20:02d}"
            psi = pt.psi.reshape(len(y), len(x))
            profiles[key] = psi
            rows.append(dict(gate=gate, status="ok", key=key, **_measure(pt, x, m),
                             line_cap=ref.capacitance, line_charge=ref.charge,
                             line_surface=ref.surface, line_psi=ref.psi.tolist(),
                             max_dpsi=float(abs(psi-ref.psi[:, None]).max())))
            return pt, ref

        flat = step(0, (None, None))
        for arm in (range(-1, -21, -1), range(1, 49)):
            previous = flat
            for i in arm:
                previous = step(i, previous)
        rows.sort(key=lambda row: row["gate"])
    return data, profiles


def refinement(levels=(6, 12, 24), *, max_iterations=50):
    """Hold the gate at 500 nm and +0.9 V while refining all three regions."""
    results = []
    for s in levels:
        x, y, line, mesh = stack(s)
        device = _device(mesh, len(x), 3*s)
        row = dict(resolution=s, nx=len(x)-1, ny=len(y)-1, length=device.gate_length, gate=.9)
        try:
            point = device.solve(.9, max_iterations=max_iterations)
        except ConvergenceError as exc:
            row.update(status="failed", reason=str(exc))
        else:
            row.update(status="ok", **_measure(point, x, line.oxide_cells))
        results.append(row)
    return results


def write_report(out, data, profiles):
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (out/"mos2d.json").write_text(payload+"\n", encoding="utf-8")
    np.savez_compressed(out/"profiles.npz", **profiles)
    # Retain double precision in the archive. Only the browser copy is rounded.
    maps = {k: b64encode(v.astype("<f4").tobytes()).decode("ascii") for k, v in profiles.items()}
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    html = template.replace("@MAPS@", json.dumps(maps)).replace("@DATA@", payload.replace("<", r"\u003c"))
    (out/"mos2d.html").write_text(html, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int, default=12)
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--refine", action="store_true", help="also run the three tip-resolution checks")
    args = parser.parse_args(argv)
    data, profiles = scan(args.resolution, max_iterations=args.max_iterations)
    if args.refine:
        data["refinement"] = refinement(max_iterations=args.max_iterations)
    write_report(args.output, data, profiles)
    return int(any(r["status"] != "ok" for case in data["cases"] for r in case["rows"])
               or any(r["status"] != "ok" for r in data["refinement"]))


if __name__ == "__main__":
    raise SystemExit(main())
