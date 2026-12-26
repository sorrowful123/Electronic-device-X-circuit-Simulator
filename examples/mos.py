"""Generate a self-contained quasi-static MOS C–V experiment."""

import argparse
import json
from pathlib import Path

from device.mos import COX, NA, PHI_F, TOX, MOSCapacitor, reference
from device.pn import TEMP
from device.pn_solver import ConvergenceError


def _metrics(point):
    return dict(surface=point.surface, charge=point.charge, capacitance=point.capacitance)


def scan(segments=512, *, max_iterations=50) -> list[dict]:
    """Scan outwards from flat band. Stop only the affected arm on failure."""
    devices = {"full": MOSCapacitor(segments), "reduced": MOSCapacitor(segments, oxide_cells=0)}
    rows = []

    def step(gate, previous):
        if previous is None:
            rows.append(dict(gate=gate, status="skipped", reason="earlier bias failed"))
            return None
        points = {}
        for name, device in devices.items():
            try:
                points[name] = device.solve(gate, previous.get(name), max_iterations=max_iterations)
            except ConvergenceError as exc:
                rows.append(dict(gate=gate, status="failed", reason=f"{name}: {exc}"))
                return None
        pt = points["full"]
        rows.append(dict(gate=gate, status="ok", **_metrics(pt),
                         reduced=_metrics(points["reduced"]), reference=_metrics(reference(gate)),
                         silicon_charge=pt.silicon_charge, back_charge=pt.back_charge,
                         iterations=pt.iterations, residual=pt.residual, update=pt.update,
                         psi=pt.psi.tolist(), field=pt.field.tolist(), n=pt.n.tolist(), p=pt.p.tolist()))
        return points

    flat = step(0., {})
    for arm in (range(-1, -21, -1), range(1, 49)):
        previous = flat
        for i in arm:
            previous = step(i/40, previous)
    return sorted(rows, key=lambda r: r["gate"])


def _summary(segments, rows):
    result = dict(segments=segments, **{status: sum(row["status"] == status for row in rows)
                                       for status in ("ok", "failed", "skipped")})
    if result["ok"] != len(rows):
        result["failures"] = [r for r in rows if r["status"] != "ok"]
        return result
    for source in ("reference", "reduced"):
        errors = {key: max(abs(row[key] - row[source][key]) for row in rows)
                  for key in ("surface", "charge", "capacitance")}
        if source == "reference":
            result.update(errors)
        else:
            result["reduced"] = errors
    result["imbalance"] = max(abs(r["charge"]+r["silicon_charge"]+r["back_charge"]) for r in rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-iterations", type=int, default=50)
    args = parser.parse_args(argv)
    device = MOSCapacitor()
    data = dict(x=device.mesh.x, oxide_cells=device.oxide_cells, tox=TOX, cox=COX,
                phi_f=PHI_F, na=NA, temperature=TEMP, refinement=[],
                units=dict(x="m", psi="V", gate="V", surface="V", field="V/m",
                           n="m^-3", p="m^-3", charge="C/m²", capacitance="F/m²"))
    for segments in (128, 256, 512, 1024):
        rows = scan(segments, max_iterations=args.max_iterations)
        data["refinement"].append(_summary(segments, rows))
        if segments == 512:
            data["rows"] = rows

    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (out/"mos.json").write_text(payload + "\n", encoding="utf-8")
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    (out/"mos.html").write_text(template.replace("@DATA@", payload.replace("<", r"\u003c")),
                                encoding="utf-8")
    return int(any(level["failed"] for level in data["refinement"]))


if __name__ == "__main__":
    raise SystemExit(main())
