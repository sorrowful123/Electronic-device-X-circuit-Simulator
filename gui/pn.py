"""Validate the bounded PN lab example. Concentrations are in m^-3."""

from device.pn import Junction
from device.pn_data import report
from device.pn_solver import sweep
from .poisson import InputError


def solve_pn(data):
    if not isinstance(data, dict) or set(data) != {"segments", "na", "nd", "srh"}:
        raise InputError("settings", "需要網格段數、兩側摻雜和 SRH 設定。")
    for key in ("na", "nd"):
        x = data[key]
        if type(x) not in (float, int) or not 1e20 <= x <= 1e22:
            raise InputError(key, "摻雜濃度範圍為 10²⁰ 至 10²² m⁻³。")
    if type(data["segments"]) is not int or data["segments"] not in (50, 100, 200, 400, 800):
        raise InputError("segments", "請選擇 50、100、200、400 或 800 段網格。")
    if not isinstance(data["srh"], bool):
        raise InputError("srh", "請指定是否開啟 SRH 復合。")
    j = Junction(**data)
    return report(j, sweep(j))
