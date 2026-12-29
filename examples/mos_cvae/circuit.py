"""Optional one-pair diagnostic in the existing *local* V1.1 Bench (no shared solver changes)."""
import json
from pathlib import Path

import numpy as np
import torch

from examples.bsim3_compare.bench import Bench
from examples.bsim3_compare.compact import Response
from .data import DESIGNS, card, read, T0
from .evaluate import ARMS
from .train import inputs, load_model, write_csv


class DecoderDevice:
    """Freeze z, c and T. Push the local PyTorch Jacobian into arbitrary Dual directions."""
    extrinsic = None

    def __init__(self, decoder, z, c, temperature=T0):
        self.decoder = decoder
        self.z, self.c = z.detach().reshape(1, 2), c.detach().reshape(1, 3)
        self.t = self.c.new_full((1, 1, 1), temperature)
        self.max_excess = 0.
        self.outside = 0

    def evaluate(self, *pins):
        # Fixed pin order: G,D,B,S. No posterior sampling in Newton iterations.
        v = [float(x) for x in pins]
        _, d, b, s = v
        if b == s:
            vds = float(self.c[0, 0]) * (d - s)
            excess = max(0., vds - 3.4, -.1 - vds)
            self.max_excess = max(self.max_excess, excess)
            self.outside += int(excess > 0)
        y, j = self.decoder.stamp(self.z, self.c, self.c.new_tensor([[v]]), self.t)
        dv = [x - value for x, value in zip(pins, v)]
        outputs = [val + sum(w * delta for w, delta in zip(row, dv))
                   for val, row in zip(y[0, 0].tolist(), j[0, 0].tolist())]
        # There is no internal CLM observable in this surrogate.
        return Response(tuple(outputs[:4]), tuple(outputs[4:]), None)


def inverter_check(root, out, points=33, pulse_ps=0):
    """Independent DC/AC sweep with optional 12 ns backward Euler. Retain failures."""
    folder = Path(out)
    cfg = json.loads((folder / "config.json").read_text())
    data = read(root, cfg["profile"], cfg["seed"], "test")
    pair = [DESIGNS.index(d) for d in (("n", 10, 1.), ("p", 20, 1.))]
    idx = [np.flatnonzero(data["group"] == g)[0] for g in pair]
    pair_data = {k: a[idx] for k, a in data.items()}
    models = {"teacher": [card(g, *p) for g, p in zip(pair, pair_data["card"])]}
    for name in ARMS:
        model, scales = load_model(folder / f"{name}.pt")
        b = inputs(pair_data, "cpu", scales)
        with torch.no_grad():
            means = model.encode(b["x"], b["c"])[0]
        models[name] = [DecoderDevice(model.decoder, z, c) for z, c in zip(means, b["c"])]

    rows = []
    for name, (nmos, pmos) in models.items():
        bench = Bench(("0", "in", "vdd"), ((nmos, "in", "out", "0", "0"),
                                           (pmos, "in", "out", "vdd", "vdd")),
                      capacitors=(("out", "0", .5e-12),))
        def sweep(voltages, dt):
            old = None
            for k, vin in enumerate(voltages):
                bias = {"0": 0., "in": float(vin), "vdd": 3.3}
                row = dict(model=name, mode="pulse" if dt else "dc", time_ns=k*dt*1e9,
                           vin=vin, vout="", gain_dc="", gain_1MHz_abs="", status="ok",
                           max_trial_excess_V=0.)
                for dev in (nmos, pmos):
                    if isinstance(dev, DecoderDevice):
                        dev.max_excess = 0.
                        dev.outside = 0
                try:
                    point = bench.step(bias, dt, old) if k and dt else bench.dc(bias, old)
                    row["vout"] = point.voltage["out"]
                    if not -.1 <= row["vout"] <= 3.4:
                        row["status"] = "outside training domain"
                    if not dt:
                        row["gain_dc"] = bench.ac(point, {"in": 1.}, 0.)["out"].real
                        row["gain_1MHz_abs"] = abs(bench.ac(point, {"in": 1.}, 1e6)["out"])
                    old = point
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                    row["status"] = str(exc)
                    old = None
                row["max_trial_excess_V"] = max(getattr(dev, "max_excess", 0.)
                                               for dev in (nmos, pmos))
                row["outside_decoder_calls"] = sum(getattr(dev, "outside", 0)
                                                   for dev in (nmos, pmos))
                rows.append(row)
                if dt and row["status"] != "ok":
                    break  # Never carry failed history into another step.

        sweep(np.linspace(0., 3.3, points), 0.)
        if pulse_ps:
            t = np.arange(round(12000 / pulse_ps) + 1) * pulse_ps * .001
            sweep(np.interp(t, [0, 1, 2, 6, 7, 12], [0, 0, 3.3, 3.3, 0, 0]), pulse_ps * 1e-12)
    write_csv(folder / "inverter.csv", rows)
    return rows
