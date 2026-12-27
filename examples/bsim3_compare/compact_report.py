"""Reproduce compact V1 CMOS waveforms and optional reference comparisons."""
import argparse
from contextlib import chdir
import csv
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import brentq
from scipy.stats import qmc

from ADEngine import ADContext
from . import reference
from .bench import inverter
from .compact import MOS


def _bias(v):
    return {"0": 0., "in": v, "vdd": 3.3}


def pulse(step_ps):
    """One up/down input pulse. Rows contain ps, V, V and KCL error in A."""
    if not np.isfinite(step_ps) or step_ps <= 0:
        raise ValueError("Require finite positive dt")
    bench = inverter()
    dt = step_ps*1.e-12
    point = bench.dc(_bias(0.))
    yield 0., 0., point.voltage["out"], max(abs(point.i[bench.count:]))
    for ps in np.arange(step_ps, 12000.+.5*step_ps, step_ps):
        gate = np.interp(ps, [1000., 2000., 6000., 7000.], [0., 3.3, 3.3, 0.])
        old = point
        point = bench.step(_bias(gate), dt, old)
        kcl = point.i+(point.q-old.q)/dt
        yield ps, gate, point.voltage["out"], max(abs(kcl[bench.count:]))


def _save(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def circuits(out):
    b = inverter()
    dc = []
    x = None
    for vin in np.linspace(0., 3.3, 133):
        x = b.dc(_bias(vin), x)
        dc.append((vin, x.voltage["out"], x.i[2], x.iterations))
    _save(out/"dc.csv", "vin_V vout_V supply_A steps", dc)
    x = b.dc(_bias(1.65))
    ac = []
    for hz in np.r_[0., np.geomspace(1e3, 1e11, 161)]:
        gain = b.ac(x, {"in": 1.}, hz)["out"]
        ac.append((hz, gain.real, gain.imag, abs(gain)))
    _save(out/"ac.csv", "hz real imag magnitude", ac)
    print("DC rails, midpoint gain", dc[0][1], dc[-1][1], ac[0][1])
    old = None
    for step in (100, 50, 25):
        wave = np.array(list(pulse(step)))
        _save(out/f"pulse_{step}ps.csv", "ps vin_V vout_V residual_A", wave)
        if old is not None:
            print("dt/2, maximum change (V)", step, max(abs(old-wave[::2, 2])))
        print("dt (ps), maximum KCL error (A)", step, wave[:, 3].max())
        old = wave[:, 2]


def _linearize(m, v):
    ctx = ADContext("dense", 4)
    r = m.evaluate(*(ctx.Var(x, k) for k, x in enumerate(v)))
    current = r.currents[1]
    return np.array([float(current), *current.getDeriv()[:3], float(r.charges[0]),
                     r.charges[0].getDeriv(1), float(r.shortening)])


def stress(out):
    rows = []
    for kind, temp in product(("n", "p"), (260., 300.15, 380.)):
        for l, g, b, d in qmc.Sobol(4, scramble=True, seed=473).random_base2(8):
            length = .5e-6*10**l
            m = MOS(kind, length=length, temperature=temp)
            v = np.array([g, d, -b, 0.])*(3.3 if kind == "n" else -3.3)
            r = _linearize(m, v)
            if not np.isfinite(r).all() or not 0. <= r[-1] < 1.:
                raise ArithmeticError((m, v, r))
            rows.append([kind, temp, length, *v[:3], *r])
    _save(out/"stress.csv", "kind T_K L_m vg vd vb id gm gds gmb qg dqg_dvd fraction", rows)
    print("Samples, negative gds, max shortening", len(rows),
          sum(int(r[8]<0) for r in rows), max(r[-1] for r in rows))


def shift_mv(model):
    """Apparent threshold shift at 100 nA * W/L. Includes transport effects."""
    def gate(drain):
        target = 1e-7*model.width/model.length
        return brentq(lambda g: model.evaluate(g, drain, 0., 0.).currents[1]-target, 0., 3.3)
    return 1e3*(gate(.05)-gate(1.8))


def _deck(s):
    lines = reference.deck(s)
    if not s.name.startswith("p"):
        return lines
    # Keep the positive drive axes and mirror the actual transistor biases.
    # ngspice 44 reports BSIM3 intrinsic instance vectors in NMOS convention.
    lines = [line.replace("m1 d g 0 b ", "m1 pd pg 0 pb ")
             .replace("study nmos", "study pmos")
             .replace("vth0=0.7 u0=0.067", "vth0=-0.7 u0=0.0335") for line in lines]
    card = "\n".join(lines)
    if not all(key in card for key in ("m1 pd pg 0 pb ", "study pmos", "vth0=-0.7 u0=0.0335")):
        raise ValueError("Unexpected demo card, review the mirrored PMOS parameters")
    lines[-1:-1] = [f"e{k} p{k} 0 {k} 0 -1" for k in "gdb"]
    return lines


def _spice(scans):
    # This CLI runs ngspice only once in a fresh interpreter.
    vectors = reference.VECTORS+("gmbs",)
    old = {k: os.environ.get(k) for k in ("HOME", "SPICE_SCRIPTS")}
    with TemporaryDirectory() as tmp, chdir(tmp):
        Path("spinit").write_text("* standalone\n", encoding="ascii")
        try:
            os.environ.update(HOME=tmp, SPICE_SCRIPTS=tmp)
            reference._worker(scans, vectors, make_deck=_deck)
        finally:
            for k, value in old.items():
                if value is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = value
        return {s.name: reference.validate(s, np.loadtxt(s.name+".dat"), vectors)
                for s in scans}


def comparisons(out, grids):
    scans = [s for s in reference.SWEEPS+reference.DC_EXTRA if s.axis == "vd"]
    held = [reference.Sweep(f"extra{k}", l*1e-6, "vd", g, -b)
            for k, (l, g, b) in enumerate(product((.55, 1.8, 2.8, 4.7), (3., 3.25), (0., 2.)))]
    extra = [reference.Sweep(f"mesh{g}", .55e-6, "vd", g) for g in (1, 2, 3)]
    pmos = [reference.Sweep("p"+s.name, s.length, s.axis, s.fixed, s.vb) for s in held]
    data = _spice(scans+held+extra+pmos)
    fields = ("id", "gm", "gds", "gmb", "qg", "cgd")
    rows = []
    for group, curves in (("selection", scans), ("additional", held), ("pmos", pmos)):
        for nm, dibl in ((0, 0), (50, 0), (0, 1), (15, 1), (25, 1), (50, 1), (75, 1), (100, 1)):
            if group != "selection" and nm not in (0, 50):
                continue
            scores = []
            for s in curves:
                sign = -1 if group == "pmos" else 1
                m = MOS("n" if sign == 1 else "p", length=s.length, clm=nm*1e-9, dibl=dibl)
                p = data[s.name]
                indexes = np.arange(180, 331, 10)
                y = np.array([_linearize(m, sign*np.array([s.fixed, p["vd"][k], s.vb, 0.]))[:-1]
                              for k in indexes])
                y[:, [0, 4]] *= sign
                ref = np.array([p[f][indexes] for f in fields]).T
                rms = np.mean((y-ref)**2, axis=0)**.5
                # Normalize the first five metrics by each reference curve peak.
                # cgd can be almost zero, so report its absolute RMSE in fF.
                score = np.r_[100*rms[:-1]/np.max(abs(ref[:, :-1]), axis=0), rms[-1]*1e15]
                scores.append(score)
                rows.append((group, s.name, s.length, s.fixed, s.vb, nm, dibl, *score))
            print(group, nm, dibl, np.round(np.median(scores, axis=0), 4))
    _save(out/"bsim.csv", "group curve L_m vg vb nm_per_V dibl id_pct gm_pct gds_pct "
          "gmb_pct qg_pct cgd_fF", rows)

    _save(out/"shift.csv", "L_um nm_per_V dibl shift_mV", (
        (l, nm, d, shift_mv(MOS(length=l*1e-6, clm=nm*1e-9, dibl=d)))
        for l, nm, d in product((.5, .55, 1., 1.8, 4.7), (0, 50), (0, 1))))

    if grids:
        low, high = (np.array(json.loads(f.read_text(encoding="utf8"))) for f in grids)
        expected = np.array(list(product((1., 2., 3.), (.05, .5, 1., 1.81))))
        for grid in (low, high):
            if (grid.shape != (12, 4) or not np.isfinite(grid).all()
                    or not np.array_equal(grid[:, :2], expected) or np.any(grid[:, 2] <= 0)
                    or np.any(abs(grid[:, 3]) > np.maximum(1e-12, grid[:, 2]*1e-5))):
                raise ValueError("Unexpected mesh results or terminal imbalance")
        rows = []
        for (g, d, coarse, _), (_, _, fine, error) in zip(low, high):
            model = MOS(length=.55e-6).evaluate(g, d, 0., 0.).currents[1]
            bsim = data[f"mesh{int(g)}"]["id"][round(100*d)]
            rows.append((g, d, coarse, fine, error, model, bsim))
        _save(out/"mos2d.csv", "vg vd coarse_A fine_A residual_A compact_A bsim_A", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bsim3", action="store_true")
    parser.add_argument("--grids", nargs=2, type=Path, metavar=("COARSE", "FINE"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    circuits(args.output)
    stress(args.output)
    if args.bsim3 or args.grids:
        comparisons(args.output, args.grids)
