"""Export a PN sweep with its physical inputs and offline plot. Run as a module."""

import argparse
import csv
import json
import math
from pathlib import Path

from device.pn import Junction
from device.pn_data import report
from device.pn_solver import sweep


def _iv(points):
    """Separate signed branches on a linear voltage, symmetric log current plot."""
    def x(v):
        return 120 + 1000*(v+.2)

    def transform(j):
        return math.copysign(math.log10(1+abs(j)/1e-5), j)

    values = [0.] + [p["current"] for p in points if p["status"] == "ok"]
    low = min(-1, math.floor(transform(min(values))))
    high = max(1, math.ceil(transform(max(values))))

    def y(j):
        return 45 + 370*(high-transform(j))/(high-low)

    labels = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="490" viewBox="0 0 800 490">',
              '<rect width="800" height="490" fill="white"/>',
              '<g font-family="sans-serif" font-size="14" fill="#193552">',
              '<text x="90" y="24">J (A/m²) · symmetric log, 10⁻⁵ A/m² scale</text>',
              '<text x="704" y="475">V (V)</text>']
    stride = max(1, math.ceil((high-low)/14))
    for exponent in range(low, high+1):
        if exponent % stride:
            continue
        j = math.copysign(10.**(abs(exponent)-5), exponent) if exponent else 0.
        labels.extend([f'<text x="96" text-anchor="end" y="{y(j)+5}">{j:g}</text>',
                       f'<path d="M110 {y(j)}h625" stroke="#d6e0e8"/>'])
    for i in range(-2, 5):
        labels.append(f'<text x="{x(i/10)}" y="448" text-anchor="middle">{i/10:g}</text>')
    previous = None
    for row in points:
        if row["status"] != "ok":
            previous = None
            continue
        px, py = x(row["bias"]), y(row["current"])
        if previous:
            labels.append(f'<path d="M{previous} L{px} {py}" stroke="#007869" stroke-width="2"/>')
        labels.append(f'<circle cx="{px}" cy="{py}" r="4" fill="#007869"/>')
        previous = f"{px} {py}"
    labels.append("</g></svg>")
    return "\n".join(labels)


def write_report(out, data):
    out.mkdir(parents=True, exist_ok=True)
    (out/"pn.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    (out/"iv.svg").write_text(_iv(data["points"]), encoding="utf-8")
    with ((out/"scan.csv").open("w", newline="", encoding="utf-8") as scan_file,
          (out/"vertices.csv").open("w", newline="", encoding="utf-8") as vertex_file,
          (out/"edges.csv").open("w", newline="", encoding="utf-8") as edge_file):
        scan, vertex, edge = map(csv.writer, (scan_file, vertex_file, edge_file))
        scan.writerow(("bias_V", "kind", "status", "current_A_m2", "spread_A_m2", "iterations",
                       "residual", "update", "message", "retries"))
        vertex.writerow(("bias_V", "x_m", "psi_V", "n_m-3", "p_m-3", "doping_m-3", "U_m-3_s-1"))
        edge.writerow(("bias_V", "mid_m", "E_V_m", "Jn_A_m2", "Jp_A_m2"))
        for p in data["points"]:
            bias = p["bias"]
            scan.writerow((bias, p["kind"], p["status"], p.get("current"), p.get("spread"),
                           p.get("iterations"), p.get("residual"), p.get("update"), p["message"],
                           " | ".join(p["retries"])))
            if p["status"] == "ok":
                for row in zip(data["x"], p["psi"], p["n"], p["p"], data["doping"], p["recombination"]):
                    vertex.writerow((bias, *row))
                for row in zip(data["mid"], p["field"], p["jn"], p["jp"]):
                    edge.writerow((bias, *row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--segments", type=int, default=200)
    parser.add_argument("--na", type=float, default=1e21, help="acceptor density in m^-3")
    parser.add_argument("--nd", type=float, default=1e21, help="donor density in m^-3")
    parser.add_argument("--srh", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=50)
    args = parser.parse_args()
    try:
        j = Junction(args.segments, args.na, args.nd, args.srh)
        data = report(j, sweep(j, max_iterations=args.max_iterations))
    except (ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    data["parameters"]["max_iterations"] = args.max_iterations
    write_report(args.output, data)
    for p in data["points"]:
        result = f"{p['current']:.9g} A/m²" if p["status"] == "ok" else p["message"]
        print(f"{p['bias']:+.6g} V  {p['kind']}  {result}")
    return int(any(p["status"] != "ok" for p in data["points"]))


if __name__ == "__main__":
    raise SystemExit(main())
