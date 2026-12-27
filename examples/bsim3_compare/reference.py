"""DC sweeps with the BSIM3 implementation in libngspice, isolated in a child."""
import ctypes as ct
from ctypes.util import find_library
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


@dataclass(frozen=True)
class Sweep:
    name: str
    length: float
    axis: str
    fixed: float
    vb: float = 0.
    capmod: int = 3
    flat_mu: bool = False

    @property
    def control(self):
        return self.capmod != 3 or self.flat_mu


WIDTH = 20e-6
TOX = 9e-9
TEMP = 300.15
GRID = np.arange(3301) / 1000


def sweeps():
    for channel, length in (("long", 5e-6), ("short", .5e-6)):
        yield Sweep(channel+"_low", length, "vg", .05)
        yield Sweep(channel+"_high", length, "vg", 3.3)
        yield Sweep(channel+"_body1", length, "vg", .05, -1)
        yield Sweep(channel+"_body33", length, "vg", .05, -3.3)
        for gate in (.6, 1.2, 2., 3.3):
            yield Sweep(f"{channel}_out{round(10*gate)}", length, "vd", gate)
    yield Sweep("long_cap2", 5e-6, "vg", .05, capmod=2)
    yield Sweep("long_flat_mu", 5e-6, "vg", .05, flat_mu=True)


SWEEPS = tuple(sweeps())
DC_EXTRA = (
    Sweep("long_18", 5e-6, "vg", 1.8),
    Sweep("short_18", .5e-6, "vg", 1.8),
    Sweep("mid_low", 1e-6, "vg", .05),
    Sweep("mid_high", 1e-6, "vg", 3.3),
    Sweep("mid_out12", 1e-6, "vd", 1.2),
    Sweep("mid_out33", 1e-6, "vd", 3.3),
)
BODY_EXTRA = tuple(
    Sweep(f"{label}_body{round(-10*vb)}", length, "vg", .05, vb)
    for label, length in (("long", 5e-6), ("mid", 1e-6), ("short", .5e-6))
    for vb in (-.5, -2.)
) + (Sweep("mid_body1", 1e-6, "vg", .05, -1.),
     Sweep("mid_body33", 1e-6, "vg", .05, -3.3))
VECTORS = ("vg", "vd", "vb", "id", "gm", "gds", "qg", "qb", "qd", "cgg", "cgd", "cdg")


def _scans(dc, body):
    scans = SWEEPS + (DC_EXTRA if dc or body else ())
    return (scans + BODY_EXTRA, VECTORS + ("gmbs",)) if body else (scans, VECTORS)


def check_slope(f, derivative, label):
    """Five-point difference at 1 mV, normalized by peak absolute derivative."""
    estimate = (f[:-4] - f[4:] + 8*(f[3:-1] - f[1:-3])) / .012
    actual = derivative[2:-2]
    peak = np.max(np.abs(actual))
    error = np.max(np.abs(estimate-actual)) / peak if peak else np.inf
    if not error < 1e-4:
        raise ValueError(f"{label}: inconsistent derivative ({error:.3g})")
    return error


def validate(sweep, rows, vectors=VECTORS):
    """Do not accept stale plots, failed sweeps, or silently truncated vectors."""
    if rows.shape != (len(GRID), len(vectors)+1) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid data in {sweep.name}: {rows.shape}")
    p = dict(zip(vectors, rows[:, 1:].T))
    if "gmbs" in p:
        p["gmb"] = p.pop("gmbs")
    other = "vg" if sweep.axis == "vd" else "vd"
    for value, expected in [(rows[:, 0], GRID), (p[sweep.axis], GRID),
                            (p[other], sweep.fixed), (p["vb"], sweep.vb)]:
        if not np.allclose(value, expected, atol=1e-11, rtol=0):
            raise ValueError(f"Incorrect sweep or terminal bias: {sweep.name}")
    # Canonicalize every bias after validation so identical intersections
    # have identical CSV keys even if SPICE rounded a voltage by one ulp.
    p[sweep.axis] = GRID.copy()
    p[other] = np.full_like(GRID, sweep.fixed)
    p["vb"] = np.full_like(GRID, sweep.vb)
    p["qch"] = -(p["qg"] + p["qb"])  # Device overlap and junction capacitances disabled.
    pairs = (("id", "gm"), ("qg", "cgg"), ("qd", "cdg")) if sweep.axis == "vg" else (
        ("id", "gds"), ("qg", "cgd"))
    for quantity, slope in pairs:
        check_slope(p[quantity], p[slope], sweep.name + "/" + slope)
    # Keep 10 mV samples for plotting and fitting after checking all interior points.
    return {key: values[::10].copy() for key, values in p.items()}


def verify_model(log):
    if "BSIM3 models" not in log or not re.search(r"(?m)^stdout version\s+3\.3\.0\s*$", log):
        raise RuntimeError("Expected BSIM3v3.3.0, got " + log[-600:])


def deck(sweep):
    card = Path(__file__).with_name("demo.mod").read_text(encoding="ascii")
    if sweep.capmod == 2:
        card = card.replace("capmod=3", "capmod=2")
    if sweep.flat_mu:
        card += "+ ua=0 ub=0 uc=0\n"
    return [
        "BSIM3 single NMOS " + sweep.name,
        f"vg g 0 {sweep.fixed if sweep.axis == 'vd' else 0}",
        f"vd d 0 {sweep.fixed if sweep.axis == 'vg' else 0}",
        f"vb b 0 {sweep.vb}",
        f"m1 d g 0 b study w={WIDTH} l={sweep.length} pd={WIDTH} ps={WIDTH} nqsmod=0",
        *card.splitlines(), ".temp 27", ".options tnom=27", ".end",
    ]


def _worker(scans, vectors, *, make_deck=None):
    # ngspice keeps process-global state and may create b3v33check.log.
    lib = ct.CDLL(find_library("ngspice"))
    messages = []

    @ct.CFUNCTYPE(ct.c_int, ct.c_char_p, ct.c_int, ct.c_void_p)
    def receive(line, ident, user):
        messages.append(line.decode(errors="replace"))
        return 0

    @ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_bool, ct.c_bool, ct.c_int, ct.c_void_p)
    def exited(status, immediate, requested, ident, user):
        messages.append(f"stderr controlled exit {status}")
        return 0

    def check(code):
        # A failed SPICE command can still return zero.
        log = "\n".join(messages)
        messages.clear()
        if code or any(line.startswith("stderr") for line in log.splitlines()):
            raise RuntimeError(log[-1500:])
        return log

    def command(s):
        return check(lib.ngSpice_Command(s.encode("ascii")))

    check(lib.ngSpice_Init(receive, None, exited, None, None, None, None))
    version = re.search(r"ngspice-[\d.]+", command("version"))
    if not version:
        raise RuntimeError("Missing ngspice version")
    print(version.group())
    command("set numdgt=17")
    command("set wr_singlescale")
    signals = "v(g) v(d) v(b) " + " ".join(f"@m1[{v}]" for v in vectors[3:])
    for s in scans:
        lines = (deck if make_deck is None else make_deck)(s)
        circuit = (ct.c_char_p * (len(lines)+1))(*(line.encode("ascii") for line in lines))
        check(lib.ngSpice_Circ(circuit))
        command("save " + signals)
        command(f"dc {s.axis} 0 3.3 .001")
        info = command("showmod m1 : version capmod tox xpart")
        verify_model(info)
        for key, expected in (("capmod", s.capmod), ("tox", TOX), ("xpart", 0)):
            found = re.search(rf"(?m)^stdout {key}\s+(\S+)", info)
            if not found or float(found[1]) != expected:
                raise RuntimeError(f"Unexpected {key} in {info}")
        command(f"wrdata {s.name}.dat {signals}")
        command("destroy all")
        command("remcirc")


def simulate(*, include_dc=False, include_body=False):
    if not find_library("ngspice"):
        raise RuntimeError("Missing libngspice (Debian: libngspice0). No fallback data.")
    with TemporaryDirectory(prefix="bsim3-") as tmp:
        # Isolate startup configuration. In 44.2 the nospinit entry points
        # cannot be called before initializing the shared library.
        Path(tmp, "spinit").write_text("* No external setup required.\n", encoding="ascii")
        env = dict(os.environ, HOME=tmp, SPICE_SCRIPTS=tmp)
        command = [sys.executable, str(Path(__file__).resolve())]
        if include_dc:
            command.append("--dc")
        if include_body:
            command.append("--body")
        result = subprocess.run(command,
                                cwd=tmp, env=env, capture_output=True, text=True, timeout=90)
        if result.returncode:
            raise RuntimeError(f"ngspice worker exited {result.returncode}: {result.stderr}")
        scans, vectors = _scans(include_dc, include_body)
        return result.stdout.strip(), {
            s.name: validate(s, np.loadtxt(Path(tmp) / (s.name + ".dat")), vectors) for s in scans
        }


if __name__ == "__main__":
    _worker(*_scans("--dc" in sys.argv, "--body" in sys.argv))
