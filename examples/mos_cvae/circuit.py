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
        self.z, self.c = z.detach().reshape(1, -1), c.detach().reshape(1, 3)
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
        condition = self.c[:, 1:] if getattr(self.decoder, "polarity", 0) else self.c
        y, j = self.decoder.stamp(self.z, condition, self.c.new_tensor([[v]]), self.t)
        dv = [x - value for x, value in zip(pins, v)]
        outputs = [val + sum(w * delta for w, delta in zip(row, dv))
                   for val, row in zip(y[0, 0].tolist(), j[0, 0].tolist())]
        # There is no internal CLM observable in this surrogate.
        return Response(tuple(outputs[:4]), tuple(outputs[4:]), None)


class _Probe:
    """Observe the exact device stamps used in the intrinsic inverter."""
    extrinsic = None

    def __init__(self, device):
        self.device = device

    def evaluate(self, *pins):
        response = self.device.evaluate(*pins)
        self.gds = response.currents[1].getDeriv(1)
        return response


class _Inverter(Bench):
    def __init__(self, nmos, pmos):
        self.n, self.p = _Probe(nmos), _Probe(pmos)
        super().__init__(("0", "in", "vdd"), ((self.n, "in", "out", "0", "0"),
                         (self.p, "in", "out", "vdd", "vdd")), capacitors=(("out", "0", .5e-12),))
        self.steps = []

    def _stamp(self, v, iteration):
        point = super()._stamp(v, iteration)
        self.steps.append((point, self.n.gds, self.p.gds))
        return point

    def trace(self, row, previous, dt):
        # Reconstruct the single-node KCL using the same stamps. No extra solves.
        rate = 1./dt if dt else 0.
        node = self.count
        for k, (point, gn, gp) in enumerate(self.steps):
            residual = point.i[node]
            if rate:
                residual += rate * (point.q[node] - previous.q[node])
            jacobian = point.g[node, node] + rate * point.c[node, node]
            applied = self.steps[k+1][0].v[node]-point.v[node] if k+1 < len(self.steps) else ""
            yield dict(model=row["model"], mode=row["mode"], time_ns=row["time_ns"],
                       vin=row["vin"], iteration=point.iterations, vout=point.v[node],
                       residual_A=residual, gn_S=gn, gp_S=gp, jacobian_S=jacobian,
                       raw_V=-residual/jacobian if jacobian else "", applied_V=applied,
                       status=row["status"])


def pair_indices(data, index):
    groups = [DESIGNS.index(d) for d in (("n", 10, 1.), ("p", 20, 1.))]
    return [np.flatnonzero(data["group"] == g)[index] for g in groups]


def inverter_check(root, out, points=33, pulse_ps=0, *, settings=None, networks=None,
                   test_data=None, pair_index=0):
    """Independent DC/AC sweep with optional 12 ns backward Euler. Retain failures."""
    folder = Path(out)
    cfg = settings or json.loads((folder / "config.json").read_text())
    data = read(root, cfg["profile"], cfg["seed"], "test") if test_data is None else test_data
    idx = pair_indices(data, pair_index)
    pair_data = {k: a[idx] for k, a in data.items()}
    models = {"teacher": [card(g, *p) for g, p in zip(pair_data["group"], pair_data["card"])]}
    if networks is None:
        networks = {name: load_model(folder / f"{name}.pt") for name in ARMS}
    for name, (model, scales) in networks.items():
        b = inputs(pair_data, "cpu", scales)
        with torch.no_grad():
            means = model.encode(b["x"], b["c"])[0]
        models[name] = [DecoderDevice(model.decoder, z, c) for z, c in zip(means, b["c"])]

    rows, traces = [], []
    for name, (nmos, pmos) in models.items():
        bench = _Inverter(nmos, pmos)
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
                bench.steps.clear()
                initial = old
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
                row["iterations"] = len(bench.steps)-1
                traces.extend(bench.trace(row, initial, dt if k else 0.))
                rows.append(row)
                if dt and row["status"] != "ok":
                    break  # Never carry failed history into another step.

        sweep(np.linspace(0., 3.3, points), 0.)
        if pulse_ps:
            t = np.arange(round(12000 / pulse_ps) + 1) * pulse_ps * .001
            sweep(np.interp(t, [0, 1, 2, 6, 7, 12], [0, 0, 3.3, 3.3, 0, 0]), pulse_ps * 1e-12)
    write_csv(folder / "inverter.csv", rows)
    if traces:
        write_csv(folder / "newton.csv", traces)
    return rows
