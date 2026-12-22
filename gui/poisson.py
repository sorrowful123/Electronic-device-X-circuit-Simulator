"""Translate one browser form into a fresh M2 case. All returned data are SI."""

import re

import numpy as np

from device import Field, Mesh1D, solve_poisson
from .meshing import Distribution, MeshPlan


MAX_SEGMENTS = 16384
UNITS = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "nm": 1e-9}
LABELS = {
    "coordinates": "頂點座標", "length": "長度", "segments": "線段數", "voltage": "指定電位",
    "epsilon": "介電常數", "rho": "電荷密度", "initial": "初始電位",
    "left": "左端電位", "right": "右端電位", "center": "中心位置", "sigma": "標準差",
}


class InputError(ValueError):
    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


def _numbers(data, key, count=1, *, broadcast=False):
    raw = data.get(key)
    label = LABELS[key]
    if not isinstance(raw, str) or not raw.strip():
        raise InputError(key, f"請輸入{label}。")
    parts = re.split(r"\s*[,，]\s*|\s+", raw.strip())
    if not raw.replace("，", ",").isascii() or "_" in raw:
        raise InputError(key, f"{label}請使用半形數字或科學記號。")
    if count is not None and len(parts) != count and not (broadcast and len(parts) == 1):
        hint = "1 個共用數值或 " if broadcast else ""
        raise InputError(key, f"{label}需輸入 {hint}{count} 個數值，目前有 {len(parts)} 個。")
    try:
        values = np.array(parts, dtype=np.float64)
    except (ValueError, OverflowError) as exc:
        raise InputError(key, f"{label}請填數字，多筆以逗號或空格分隔。") from exc
    if not np.isfinite(values).all():
        raise InputError(key, f"{label}必須是有限數值。")
    if broadcast and len(values) == 1:
        return np.full(count, values[0])
    return values


def _scalar(data, key):
    return float(_numbers(data, key)[0])


def _mesh(data, scale):
    if data.get("mesh") == "uniform":
        length = _scalar(data, "length") * scale
        if length <= 0:
            raise InputError("length", "長度必須大於零。")
        n = _scalar(data, "segments")
        if not n.is_integer() or not 1 <= n <= MAX_SEGMENTS:
            raise InputError("segments", f"線段數須為 1 到 {MAX_SEGMENTS:,} 的整數。")
        x = np.linspace(0, length, int(n) + 1)
        key = "length"
    elif data.get("mesh") == "custom":
        x = _numbers(data, "coordinates", None) * scale
        key = "coordinates"
    else:
        raise InputError("mesh", "請選擇網格類型。")
    if not 2 <= len(x) <= MAX_SEGMENTS + 1:
        raise InputError(key, f"請輸入 2 到 {MAX_SEGMENTS + 1:,} 個座標。")
    if not np.all(x[1:] > x[:-1]) or not np.isfinite(float(x[-1]) - float(x[0])):
        raise InputError(key, "座標須由小到大排列，不能重複，且總長度須為有限值。")
    try:
        return Mesh1D(x)
    except ValueError as exc:
        raise InputError(key, "線段長度超出精度範圍，請調整網格。") from exc


def _charges(data, mesh, scale):
    profile = data.get("profile")
    if profile == "custom":
        return _numbers(data, "rho", mesh.n_vertices)
    amplitude = _scalar(data, "rho")
    x = np.asarray(mesh.x)
    if profile == "constant":
        return np.full(len(x), amplitude)
    if profile == "sine":
        angle = (x - x[0]) / (x[-1] - x[0]) * (2 * np.pi)
        values = amplitude * np.sin(angle)
        values[[0, -1]] = 0
        return values
    if profile == "gaussian":
        center = _scalar(data, "center") * scale
        sigma = _scalar(data, "sigma") * scale
        if sigma <= 0:
            raise InputError("sigma", "高斯分布的標準差必須大於零。")
        with np.errstate(over="ignore"):
            return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    raise InputError("profile", "請選擇電荷分布。")


def _painted(mesh, paint):
    """Assign each edge a material and integrate its charge over both halves."""
    if not isinstance(paint, dict):
        raise InputError("painting", "請提供區域及端點顏色。")
    regions, contacts = paint.get("regions"), paint.get("contacts")
    if not isinstance(regions, list) or not 1 <= len(regions) <= 8:
        raise InputError("painting", "區域色票數應為 1 到 8。")
    if not isinstance(contacts, list) or len(contacts) != 2:
        raise InputError("painting", "請提供兩種端點電位。")

    def indices(key, count, limit):
        values = paint.get(key)
        if (not isinstance(values, list) or len(values) != count or
                any(type(i) is not int or not 0 <= i < limit for i in values)):
            raise InputError("painting", "著色與網格不符，請檢查每一段與兩個端點。")
        return values

    edges = indices("edges", mesh.n_edges, len(regions))
    points = indices("points", 2, len(contacts))
    eps, densities = [], []
    for letter, params in zip("ABCDEFGH", regions):
        if not isinstance(params, dict):
            raise InputError("painting", f"請設定區域 {letter} 的材料與電荷。")
        try:
            eps.append(_scalar(params, "epsilon"))
            densities.append(_scalar(params, "rho"))
        except InputError as exc:
            raise InputError("painting", f"區域 {letter}。{exc}") from exc
        if eps[-1] <= 0:
            raise InputError("painting", f"區域 {letter} 的介電常數必須大於零。")
    volts = []
    for letter, value in zip("PQ", contacts):
        try:
            volts.append(_scalar({"voltage": value}, "voltage"))
        except InputError as exc:
            raise InputError("painting", f"端點色票 {letter} 的電位須為有限數值。") from exc

    mesh = Mesh1D(mesh.x, regions=["ABCDEFGH"[i] for i in edges],
                  contacts=(f"left:{'PQ'[points[0]]}", f"right:{'PQ'[points[1]]}"))
    edge_rho = np.array(densities)[edges]
    halves = np.array(mesh.edge_lengths) / 2
    controls = np.array(mesh.control_lengths)
    with np.errstate(over="raise", invalid="raise"):
        # Average by actual lengths, including on nonuniform meshes.
        rho = np.empty(mesh.n_vertices)
        rho[0], rho[-1] = edge_rho[0], edge_rho[-1]
        rho[1:-1] = (edge_rho[:-1] * (halves[:-1] / controls[1:-1]) +
                     edge_rho[1:] * (halves[1:] / controls[1:-1]))
    return mesh, np.array(eps)[edges], rho, tuple(volts[i] for i in points), edge_rho


def _generated(data, scale, preview):
    plan = MeshPlan(data["mesh"], data.get("meshOptions"), scale, MAX_SEGMENTS)
    paint = data.get("paint")
    if "paint" in data:
        _, eps, _, boundary, densities = _painted(Mesh1D(plan.bounds), paint)

        def evaluate(x):
            owners = plan.owners(x)
            return Distribution("constant", densities[owners]), eps[owners]
    else:
        eps = _numbers(data, "epsilon", len(plan.rows), broadcast=True)
        if np.any(eps <= 0):
            raise InputError("epsilon", "每一區的介電常數都必須大於零。")
        boundary = (_scalar(data, "left"), _scalar(data, "right"))
        profile = data.get("profile")
        if profile == "custom":
            if data["mesh"] != "manual":
                raise InputError("profile", "自動改網無法轉移逐點電荷，請改用手動網格或連續分布。")
            source = Distribution("custom", 0.)
        elif profile == "gaussian":
            sigma = _scalar(data, "sigma")*scale
            if sigma <= 0:
                raise InputError("sigma", "高斯分布的標準差必須為正。")
            source = Distribution(profile, _scalar(data, "rho"), _scalar(data, "center")*scale, sigma)
        else:
            source = Distribution(profile, _scalar(data, "rho"))

        def evaluate(x):
            return source, eps[plan.owners(x)]

    x = plan.initial(evaluate)
    if preview:
        return dict(x=x.tolist(), meshInfo=plan.info(x, []))
    history = []
    if plan.adaptive:
        _scalar(data, "initial")  # Per-vertex guesses are tied to a single mesh.
    while True:
        mesh = Mesh1D(x)
        src, values = evaluate(x)
        extra = {}
        if paint is not None:
            edges = np.array(paint["edges"])[plan.owners(x)]
            mesh, values, charge, boundary, edge_rho = _painted(
                mesh, dict(paint, edges=edges.tolist()))
            extra.update(regions=list(mesh.regions), contacts=list(mesh.contacts),
                         edge_rho=edge_rho.tolist())
        elif src.kind == "custom":
            charge = _numbers(data, "rho", mesh.n_vertices)
        else:
            charge = src.averages(x)
        result = _solve(data, mesh, values, charge, boundary, extra)
        if not plan.adaptive:
            break
        indicator = np.maximum(np.abs(np.diff(result["phi"])), src.curvature(x, values))
        history.append(dict(segments=mesh.n_edges, indicator=float(indicator.max())))
        updated = plan.next_mesh(x, indicator, len(history))
        if updated is None:
            break
        x = updated
    result["meshInfo"] = plan.info(x, history)
    return result


def solve_case(data, *, preview=False):
    """Run one independent form submission, including M2's residual check."""
    if not isinstance(data, dict):
        raise InputError(None, "請提供一組模擬設定。")
    unit = data.get("unit")
    if not isinstance(unit, str) or unit not in UNITS:
        raise InputError("unit", "請選擇長度單位。")
    mode = data.get("mode")
    if mode not in ("analytic", "dense", "sparse"):
        raise InputError("mode", "請選擇微分模式。")

    if data.get("mesh") in ("manual", "rules", "adaptive"):
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                return _generated(data, UNITS[unit], preview)
        except InputError:
            raise
        except (ValueError, ArithmeticError) as exc:
            raise InputError("meshPanel", f"請檢查網格參數。{exc}") from exc
    mesh = _mesh(data, UNITS[unit])
    if preview:
        return dict(x=list(mesh.x))
    extra = {}
    if "paint" in data:
        mesh, values, charge, boundary, edge_rho = _painted(mesh, data["paint"])
        extra.update(regions=list(mesh.regions), contacts=list(mesh.contacts),
                     edge_rho=edge_rho.tolist())
    else:
        values = _numbers(data, "epsilon", mesh.n_edges, broadcast=True)
        if (values <= 0).any():
            raise InputError("epsilon", "每一段的介電常數都必須大於零。")
        charge = _charges(data, mesh, UNITS[unit])
        boundary = (_scalar(data, "left"), _scalar(data, "right"))
    return _solve(data, mesh, values, charge, boundary, extra)


def _solve(data, mesh, values, charge, boundary, extra):
    epsilon = Field(mesh, "epsilon", location="edge", role="parameter", unit="F/m",
                    values=values)
    rho = Field(mesh, "rho", location="vertex", role="parameter", unit="C/m^3",
                values=charge)
    phi = Field(mesh, "phi", location="vertex", role="unknown", unit="V",
                values=_numbers(data, "initial", mesh.n_vertices, broadcast=True))
    residual = solve_poisson(phi, epsilon, rho, boundary, mode=data["mode"])
    with np.errstate(over="raise", invalid="raise"):
        field = -np.diff(phi.values) / mesh.edge_lengths
    return dict(x=list(mesh.x), phi=phi.values.tolist(), field=field.tolist(),
                rho=rho.values.tolist(), epsilon=epsilon.values.tolist(),
                residual=residual.tolist(), **extra)
