"""DC diode sweep, RC pulse response and diode clamp. All samples are in SI."""

import argparse
import json
import math
from pathlib import Path

from circuit import Capacitor, Circuit, Diode, Resistor, VoltageSource


def _row(point):
    return dict(time=point.time, vin=point.voltage["in"], out=point.voltage["out"],
                ir=point.current["R"], ic=point.current.get("C", 0.),
                id=point.current.get("D", 0.), kcl=point.kcl_error,
                iterations=point.iterations)


def experiments():
    """The pulse is high on (0, 4 ms], so the discontinuities are grid boundaries."""
    v = VoltageSource("V", "in", "0", lambda t: float(0. < t <= .004))
    r = Resistor("R", "in", "out", 1e3)
    c = Capacitor("C", "out", "0", 1e-6)
    d = Diode("D", "out", "0", saturation_current=1e-12)
    dc = Circuit(v, r, d).dc_sweep("V", [k / 100 for k in range(-25, 126)])
    data = {"dc": [_row(p) for p in dc], "rc": {}, "clamp": {}}
    for step in (200, 50, 10):
        times = [us / 1_000_000 for us in range(0, 8001, step)]
        rc = [_row(p) for p in Circuit(v, r, c).transient(times)]
        for p in rc:
            t = p["time"]
            p["exact"] = -math.expm1(-min(t, .004) / .001) * math.exp(-max(t - .004, 0.) / .001)
        data["rc"][str(step)] = rc
        data["clamp"][str(step)] = [_row(p) for p in Circuit(v, r, d, c).transient(times)]
    return data


def write_report(data, path: Path):
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    path.write_text(template.replace("__SAMPLES__", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write an offline HTML report")
    args = parser.parse_args()
    data = experiments()
    one = next(p for p in data["dc"] if p["vin"] == 1.)
    print(f"DC @ 1 V   Vd = {one['out']:.9f} V   Id = {one['id']*1e3:.9f} mA")
    print("dt (us)    RC @ 1 ms (V)   max RC error (V)   clamp peak (V)    max KCL error (A)")
    for dt, rows in data["rc"].items():
        clamp = data["clamp"][dt]
        error = max(abs(p["exact"] - p["out"]) for p in rows)
        kcl = max(p["kcl"] for p in rows + clamp)
        print(f"{dt:>7}    {rows[1000//int(dt)]['out']:.9f}      {error:.9f}"
              f"          {max(p['out'] for p in clamp):.9f}       {kcl:.3e}")
    if args.report:
        write_report(data, args.report)


if __name__ == "__main__":
    main()
