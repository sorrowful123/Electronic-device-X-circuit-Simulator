"""Translate physical intervals and mesh controls into immutable mesh snapshots."""
from math import isfinite, pi, sqrt

import numpy as np
from scipy.special import ndtr

from device.meshing import allocate, graded, refine, smooth


def _number(data, key, default=None, *, integer=False, positive=False):
    value = data.get(key, default)
    if not isinstance(value, str) or not value.isascii() or "_" in value:
        raise ValueError(f"{key} 須為數字。")
    try:
        v = float(value)
    except ValueError as exc:
        raise ValueError(f"{key} 須為數字。") from exc
    if not isfinite(v) or ((integer or positive) and v <= 0) or (integer and not v.is_integer()):
        kind = "正整數" if integer else "有限正數" if positive else "有限數字"
        raise ValueError(f"{key} 須為{kind}。")
    return int(v) if integer else v


def _optional(data, key):
    if data.get(key, "") == "":
        return None
    return _number(data, key, positive=True)


class Distribution:
    """Analytic fixed sources, evaluated anew on each set of control volumes."""

    def __init__(self, kind, amplitude, center=0., sigma=1.):
        if kind not in ("constant", "gaussian", "sine", "custom"):
            raise ValueError("請選擇電荷分布。")
        self.kind = kind
        self.amplitude = amplitude
        self.center = center
        self.sigma = sigma

    def distance(self, x):
        return np.maximum(0., np.maximum(x[:-1]-self.center, self.center-x[1:]))

    def curvature(self, x, epsilon):
        """Upper bound for exact endpoint interpolation error in V, per edge."""
        rho = np.abs(self.amplitude)
        if self.kind == "gaussian":
            with np.errstate(over="ignore"):
                rho = rho*np.exp(-.5*(self.distance(x)/self.sigma)**2)
        return np.diff(x)**2 * rho / (8*epsilon)

    def averages(self, x):
        if self.kind == "constant":
            return np.full(len(x), self.amplitude)
        faces = np.r_[x[0], x[:-1]+np.diff(x)/2, x[-1]]
        widths = np.diff(faces)
        if np.any(widths <= 0):
            raise ValueError("控制面間距低於座標精度。")
        if self.kind == "sine":
            length = x[-1]-x[0]
            phase = 2*pi*((faces[:-1]-x[0])+widths/2)/length
            return self.amplitude * np.sin(phase) * np.sinc(widths/length)
        # Integrate the Gaussian in either tail without subtracting near-one CDFs.
        with np.errstate(over="ignore"):
            z = (faces-self.center)/self.sigma
        mass = np.where(z[:-1] >= 0, -np.diff(ndtr(-z)), np.diff(ndtr(z)))
        avg = mass * sqrt(2*pi) * self.sigma / widths
        # When the interval is extremely small compared with sigma, avoid CDF cancellation.
        narrow = widths < 1e-6*self.sigma
        with np.errstate(over="ignore"):
            avg[narrow] = np.exp(-.5*((z[:-1][narrow]+z[1:][narrow])/2)**2)
        return self.amplitude*avg


class MeshPlan:
    """Use the same start mesh for preview and solve. Lengths are converted once."""

    def __init__(self, kind, settings, scale, maximum):
        if not isinstance(settings, dict):
            raise ValueError("缺少建網設定。")
        self.options = settings
        self.scale = scale
        self.limit = _number(settings, "limit", integer=True)
        if self.limit > maximum:
            raise ValueError(f"段數上限不可超過 {maximum}。")
        self.adaptive = kind == "adaptive"
        self.seed = settings.get("seed") if self.adaptive else kind
        if self.seed not in ("manual", "rules"):
            raise ValueError("請指定手動或規則式初始網格。")
        self.growth = None
        if self.seed == "rules" or self.adaptive:
            self.growth = _optional(settings, "growth")
            if self.growth is not None and self.growth <= 1:
                raise ValueError("相鄰倍率上限必須大於 1。")
        if self.adaptive:
            self.threshold = _number(settings, "threshold", positive=True)
            self.rounds = _number(settings, "rounds", integer=True)
            if self.rounds > 32:
                raise ValueError("最多可求解 32 輪。")
        self.rows = settings.get("rows")
        if not isinstance(self.rows, list) or not 1 <= len(self.rows) <= 256:
            raise ValueError("請設定 1 至 256 個實體區間。")
        points = [_number(settings, "start", "0")]
        for i, row in enumerate(self.rows, 1):
            if not isinstance(row, dict) or ("width" in row) == ("end" in row):
                raise ValueError(f"第 {i} 區請選用 WIDTH 或 X.MAX。")
            right = (points[-1]+_number(row, "width", positive=True) if "width" in row
                     else _number(row, "end"))
            if not isfinite(right) or right <= points[-1]:
                raise ValueError(f"第 {i} 區終點須大於起點。")
            points.append(right)
        self.bounds = np.array(points)*scale
        if np.any(np.diff(self.bounds) <= 0):
            raise ValueError("區間長度低於座標精度。")

    def _manual(self, row, a, b, available):
        if "count" in row and not ("h1" in row or "h2" in row):
            return graded(a, b, count=_number(row, "count", integer=True),
                          ratio=_number(row, "ratio", "1", positive=True), limit=available)
        if "h1" in row and not ("count" in row or "ratio" in row):
            h1 = _number(row, "h1", positive=True)
            h2 = _optional(row, "h2") or h1
            return graded(a, b, h1=h1*self.scale, h2=h2*self.scale, limit=available)
        raise ValueError("請擇一使用 N.SPACES 與 RATIO，或 H1 與 H2。")

    def owners(self, x):
        # All original boundaries are exact members of each refined mesh.
        return np.searchsorted(self.bounds[1:], x[:-1], side="right")

    def quality(self, x):
        return x if self.growth is None else smooth(x, self.growth, self.limit)

    def initial(self, evaluate):
        cfg = self.options
        counts = None
        if self.seed == "rules":
            target = _number(cfg, "target", integer=True)
            if target > self.limit:
                raise ValueError(f"目標 {target} 段超過上限 {self.limit}。請調整段數預算。")
            counts = allocate(np.diff(self.bounds), target, _number(cfg, "minimum", integer=True),
                              _number(cfg, "power"))
        pieces = [self.bounds[:1]]
        free = self.limit
        for i, (a, b) in enumerate(zip(self.bounds, self.bounds[1:])):
            try:
                if counts is None:
                    part = self._manual(self.rows[i], a, b, free)
                else:
                    part = graded(a, b, count=counts[i], limit=free)
            except ValueError as exc:
                raise ValueError(f"第 {i+1} 區（尚餘 {free} 段）。{exc}") from exc
            free -= len(part)-1
            pieces.append(part[1:])
        x = np.concatenate(pieces)
        if counts is None:
            return self.quality(x)
        step = _optional(cfg, "maxStep")
        k = _optional(cfg, "resolution") if evaluate(x)[0].kind == "gaussian" else None
        tau = _optional(cfg, "tolerance")
        for _ in range(64):
            h = np.diff(x)
            marked = np.zeros(len(h), dtype=bool)
            src, eps = evaluate(x)
            if step:
                marked |= h > step*self.scale*(1+1e-12)
            if k and src.kind == "gaussian":
                marked |= (src.distance(x) < 3*src.sigma) & (h > src.sigma/k*(1+1e-12))
            if tau:
                marked |= src.curvature(x, eps) > tau*(1+1e-12)
            if not marked.any():
                return self.quality(x)
            x = refine(x, 1+marked, self.limit)
        raise ValueError("初始細分達 64 輪。請檢查源項尺度和間距限制。")

    def next_mesh(self, x, indicator, iteration):
        marked = indicator > self.threshold*(1+1e-12)
        if not marked.any():
            return None
        if iteration >= self.rounds:
            raise ValueError(f"已求解 {iteration} 輪，最大指標 {indicator.max():.5g} V 仍超過"
                             f"門檻 {self.threshold:g} V。請增加輪數或調整門檻。")
        try:
            return self.quality(refine(x, 1+marked, self.limit))
        except ValueError as exc:
            raise ValueError(f"第 {iteration} 輪後有 {marked.sum()} 段待細分。{exc}") from exc

    def info(self, x, history):
        h = np.diff(x)
        cuts = np.searchsorted(x, self.bounds)
        ratio = np.maximum(h[:-1]/h[1:], h[1:]/h[:-1])
        return dict(counts=np.diff(cuts).tolist(), first=h[cuts[:-1]].tolist(),
                    last=h[cuts[1:]-1].tolist(), growth=float(ratio.max(initial=1.)),
                    minimum=float(h.min()), maximum=float(h.max()), history=history)
