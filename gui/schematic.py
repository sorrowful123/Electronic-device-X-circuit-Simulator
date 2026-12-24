"""Translate an explicit pin graph to an isolated MNA circuit. No model code is loaded."""

from dataclasses import asdict
import math
import re

from scipy.cluster.hierarchy import DisjointSet

from circuit import (Amplifier, Capacitor, Circuit, CurrentSource, Diode, Inductor,
                     Resistor, VoltageSource)


BASIC = {"R": Resistor, "C": Capacitor, "L": Inductor, "D": Diode,
         "V": VoltageSource, "I": CurrentSource, "A": Amplifier}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x, label):
    _check(type(x) in (float, int) and math.isfinite(x), f"{label} 需要有限數值。")
    return float(x)


def _index(items, limit):
    _check(isinstance(items, list) and len(items) <= limit, f"清單格式錯誤或超過 {limit} 項。")
    result = {}
    for item in items:
        name = item.get("id") if isinstance(item, dict) else None
        _check(isinstance(name, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", name)
               and name not in result, "元件或模型的識別碼無效或重複。")
        result[name] = item
    return result


def _source(part, amplitude):
    wave = part.get("wave", "dc")
    if wave == "dc":
        return amplitude
    _check(wave == "sin", "電源波形須為直流或正弦。")
    freq = _number(part.get("frequency"), "頻率")
    _check(freq > 0, "頻率須大於零。")
    bias = _number(part.get("offset", 0), "直流偏移")
    return lambda t: bias + amplitude * math.sin(math.tau * freq * t)


def _compile(data):
    models = _index(data.get("models", []), 48)
    nets = DisjointSet(["0"])
    leaves = []
    visible = []

    def expand(graph, scope="", ports=None):
        _check(isinstance(graph, dict), f"{scope}缺少子電路圖。")
        parts = _index(graph.get("parts"), 128)
        pins = {}
        used_ports = set()
        for name, part in parts.items():
            kind = part.get("type")
            full = scope + name
            _check(isinstance(kind, str) and (kind in BASIC or kind in ("G", "J", "P", "X")),
                   f"{full} 的元件類型無效。")
            if kind == "X":
                _check(not scope, "子電路內只能放基本元件。")
                key = part.get("model")
                model = models.get(key) if isinstance(key, str) else None
                _check(model and model.get("source") == "sub",
                       f"{full} 尚未綁定可求解模型，請改用基本元件子電路。")
                labels = model.get("pins")
                _check(isinstance(labels, list) and 1 <= len(labels) <= 16
                       and all(isinstance(x, str) and x.strip() for x in labels)
                       and len(set(labels)) == len(labels), f"{full} 的接腳名稱不正確。")
                count = len(labels)
            else:
                count = 3 if kind == "A" else 2 if kind in BASIC else 1
            local = [f"{name}:{i}" for i in range(count)]
            terminals = [scope + key for key in local]
            pins.update(zip(local, terminals))
            for terminal in terminals:
                nets.add(terminal)
            if not scope:
                visible.extend(terminals)
            if kind == "G":
                nets.merge("0", terminals[0])
            elif kind == "P":
                label = part.get("pin")
                _check(ports and isinstance(label, str) and label in ports and label not in used_ports,
                       f"{full} 的子電路接腳無效或重複。")
                used_ports.add(label)
                nets.merge(ports[label], terminals[0])
            elif kind == "X":
                expand(model.get("body"), full + "/", dict(zip(labels, terminals)))
            elif kind in BASIC:
                leaves.append((full, terminals, part))
                _check(len(leaves) <= 128, "展開後最多支援 128 個基本元件。")
        if ports:
            _check(used_ports == ports.keys(), f"{scope}缺少對外接腳。")
        wires = graph.get("wires")
        _check(isinstance(wires, list) and len(wires) <= 512, "導線清單格式或數量錯誤。")
        attached = set()
        for wire in wires:
            _check(isinstance(wire, list) and len(wire) == 2
                   and all(isinstance(k, str) and k in pins for k in wire) and wire[0] != wire[1],
                   f"{scope}導線端點不存在或重複。")
            attached.update(wire)
            nets.merge(pins[wire[0]], pins[wire[1]])
        missing = [scope + k for k in pins if k not in attached]
        _check(not missing, "尚未接線的端點 " + "、".join(missing[:8]))

    expand(data)
    _check(leaves, "請先放置元件。")
    _check(nets.subset_size("0") > 1, "請放置接地符號並接線。")
    driven = {nets[key] for _, terminals, _ in leaves for key in terminals}
    driven.add(nets["0"])
    for key in nets:
        _check(nets[key] in driven, f"{key} 所在的導線未連接任何基本元件。")
    names = {nets["0"]: "0"}

    def node(pin):
        return names.setdefault(nets[pin], f"N{len(names)}")

    public = {pin: node(pin) for pin in visible}
    branches = []
    fastest = 0.
    for name, terminals, part in leaves:
        kind = part["type"]
        value = _number(part.get("value"), name)
        pins = [node(pin) for pin in terminals]
        if kind == "A":
            branches.append(Amplifier(name, pins[2], "0", pins[0], pins[1], value))
        else:
            _check(pins[0] != pins[1], f"{name} 兩端接在同一節點。")
            if kind in ("V", "I"):
                value = _source(part, value)
                if callable(value):
                    fastest = max(fastest, float(part["frequency"]))
            if kind == "D":
                ideality = _number(part.get("ideality", 1.), "理想因子")
                branches.append(Diode(name, *pins, value, ideality))
            else:
                branches.append(BASIC[kind](name, *pins, value))
    return Circuit(*branches), public, len(branches), fastest


def _adaptive(circuit, times, analysis, count, fastest):
    rtol = _number(analysis.get("rtol", 1e-5), "相對容差")
    _check(rtol in (1e-4, 1e-5, 1e-6), "請選擇可用的 VSVO 容差。")
    # Limit internal steps independently of the requested output grid.
    # Neither full nor half steps can detect a sine if they keep landing
    # on zero crossings. Apply the limit even to manual settings.
    cap = _number(analysis.get("max_step", times[-1] / 128), "內部步長上限")
    if fastest:
        cap = min(cap, 1. / fastest / 24)
    limit = min(12000, 100000 // count)
    _check(cap > 0 and times[-1]/cap <= limit,
           f"內部步長上限須為正，這個電路最多可試步 {limit} 次。")
    run = circuit.vsvo(times, rtol=rtol, atol_v=rtol/10, atol_i=rtol/1000,
                       max_step=cap, max_attempts=limit)
    log = dict(max_step=cap, attempts=[asdict(a) for a in run.attempts],
               output_solves=run.linear_solves - sum(a.linear_solves for a in run.attempts))
    return run, log


def solve_schematic(data: dict) -> dict:
    _check(isinstance(data, dict) and type(data.get("version")) is int and data["version"] == 1,
           "無法辨識電路圖版本。")
    circuit, nodes, count, fastest = _compile(data)
    log = None
    analysis = data.get("analysis")
    _check(isinstance(analysis, dict), "缺少分析條件。")
    if analysis.get("mode") == "dc":
        points = [circuit.dc()]
    else:
        _check(analysis.get("mode") == "tran", "請選擇 DC 或暫態。")
        stop = _number(analysis.get("stop"), "結束時間")
        step = _number(analysis.get("step"), "時間步長")
        _check(0 < step <= stop and 1 <= stop/step <= min(4000, 40000 // count),
               "步長須為正，最多 4000 步且步數乘元件數不得超過 40000。")
        n = round(stop/step)
        _check(math.isclose(stop/step, n, rel_tol=1e-12), "結束時間須為步長的整數倍。")
        times = [stop * (i/n) for i in range(n+1)]
        method = analysis.get("method", "be")
        if method == "vsvo":
            run, log = _adaptive(circuit, times, analysis, count, fastest)
            points = run.points
        else:
            points = circuit.transient(times, method=method)
    result = dict(nodes=nodes, time=[p.time for p in points],
                  linear_solves=sum(p.linear_solves for p in points),
                  voltage={k: [p.voltage[k] for p in points] for k in dict.fromkeys(nodes.values())},
                  current={k: [p.current[k] for p in points] for k in points[0].current},
                  kcl=max(p.kcl_error for p in points))
    if log is not None:
        result.update(vsvo=log, kcl=run.kcl_error)
    return result
