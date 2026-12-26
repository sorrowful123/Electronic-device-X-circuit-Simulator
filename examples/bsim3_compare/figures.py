"""Comparison figures. All curves use the same arrays as the CSV exports."""
import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

from . import reference as ref

NAVY, TEAL, ORANGE = "#15334b", "#007a74", "#c34f22"


def _page(title, extra=None):
    fig = Figure(figsize=(11.2, 7.2), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(left=.087, right=.976, bottom=.10, top=.834, wspace=.25, hspace=.55)
    fig.text(.025, .949, title, size=17, weight="bold", color=NAVY, va="center")
    keys = [(NAVY, "-", "BSIM3v3.3.0"), (TEAL, "--", "長通道候選式")]
    if extra:
        keys.append((ORANGE, ":", extra))
    handles = [Line2D([], [], color=c, ls=ls, lw=2.4, label=s) for c, ls, s in keys]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.99, .945),
               ncol=len(keys), frameon=False, columnspacing=1.2)
    return fig, axes


def _axes(ax, title, unit, gate=True):
    ax.set_title(title, loc="left", fontsize=12, color=NAVY, pad=9, weight="bold")
    ax.set_xlabel("閘源電壓 VGS (V)" if gate else "汲源電壓 VDS (V)")
    ax.set_ylabel(unit)
    ax.set_xlim(0, 3.3)
    ax.set_xticks([0, .5, 1, 1.5, 2, 2.5, 3, 3.3])
    ax.set_axisbelow(True)
    ax.grid(color="#dce6ea", lw=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a2b6c0")
    ax.tick_params(length=3, labelsize=9, colors="#395065")


def _lines(ax, x, ref, candidate, control=None):
    ax.plot(x, ref, color=NAVY, lw=2.3)
    ax.plot(x, candidate, color=TEAL, linestyle="--", lw=2.3)
    if control is not None:
        ax.plot(x, control, color=ORANGE, linestyle=":", lw=2.3)


def _save(fig, path):
    fig.savefig(path, dpi=160)
    fig.clear()


def _style():
    families = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ("Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC")
    name = next((font for font in fonts if font in families), None)
    if name is None:
        raise RuntimeError("Chinese labels require Noto Sans CJK or a compatible CJK font.")
    return rc_context({"font.family": ["DejaVu Sans", name], "axes.labelcolor": NAVY,
                       "font.size": 10, "mathtext.default": "regular"})


def draw(out, data, models):
    with _style():
        _transfer(out, data, models)
        _output(out, data, models)
        _controls(out, data, models)


def _transfer(out, data, models):
    fig, axes = _page("01    轉移特性   /   只用一條曲線校準")
    names = ("long_low", "long_body1", "long_high", "short_high")
    titles = ("A   校準曲線，L = 5 μm，汲壓 0.05 V", "B   只改基板偏壓至 −1 V",
              "C   L = 5 μm，汲壓 3.3 V", "D   L = 0.5 μm，汲壓 3.3 V")
    for i, (ax, key) in enumerate(zip(axes, names)):
        p, m = data[key], models[key]
        _axes(ax, titles[i], "通道電流 (A)" if i < 2 else "通道電流 (mA)")
        if i < 2:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(numticks=6))
            ax.set_ylim(1e-21, 1e-3)
            if i == 0:
                ax.axvspan(.1, 1.2, color="#d9f2ee", zorder=-1)
                ax.text(.65, 2e-19, "擬合區間", color=TEAL, ha="center")
            _lines(ax, p["vg"], p["id"], m["id"])
        else:
            _lines(ax, p["vg"], p["id"]*1e3, m["id"]*1e3)
            ax.set_ylim(bottom=0)
    _save(fig, out/"transfer.png")


def _output(out, data, models):
    fig, axes = _page("02    從電流到斜率   /   驗證曲線")
    for ax, channel, length in zip(axes[:2], ("long", "short"), ("5", "0.5")):
        key = channel+"_out12"
        p, m = data[key], models[key]
        _axes(ax, f"汲極電流    L = {length} μm，閘壓 1.2 V", "$I_D$ (μA)", False)
        _lines(ax, p["vd"], p["id"]*1e6, m["id"]*1e6)
        ax.set_ylim(bottom=0)
    ax = axes[2]
    p, m = data["long_out12"], models["long_out12"]
    _axes(ax, "輸出電導    L = 5 μm，閘壓 1.2 V", "$g_{ds}$ (μS)", False)
    _lines(ax, p["vd"], p["gds"]*1e6, m["gds"]*1e6)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e3)
    ax.text(1.25, .017, "候選式繼續下降，超出圖框", fontsize=9, color=TEAL)
    ax = axes[3]
    p, m = data["long_high"], models["long_high"]
    _axes(ax, "跨導效率    L = 5 μm，汲壓 3.3 V", "$g_m/I_D$ (1/V)")
    _lines(ax, p["vg"], p["gm"]/p["id"], m["gm"]/m["id"])
    _save(fig, out/"output.png")


def _controls(out, data, models):
    fig, axes = _page("03    拆開輸運與電荷   /   L = 5 μm", "BSIM3 對照設定")
    p, m = data["long_low"], models["long_low"]
    for ax, field, unit, title, alt, factor in zip(
        axes[:3], ("id", "gm", "cgg"), ("$I_D$ (μA)", "$g_m$ (μS)", "$C_{GG}$ (fF)"),
        ("A   電流，橘線關閉垂直場修正", "B   跨導，橘線關閉垂直場修正",
         "C   閘極電容，橘線改用 capMod = 2"),
        ("long_flat_mu", "long_flat_mu", "long_cap2"), (1e6, 1e6, 1e15)
    ):
        _axes(ax, title, unit)
        _lines(ax, p["vg"], p[field]*factor, m[field]*factor, data[alt][field]*factor)
        ax.set_ylim(bottom=0)
    ax = axes[3]
    p, m = data["long_out12"], models["long_out12"]
    _axes(ax, "D   通道電荷分配，閘壓 1.2 V", "汲端比例 (%)", False)
    _lines(ax, p["vd"], p["qd"]/p["qch"]*100, m["qd"]/m["qch"]*100)
    _save(fig, out/"controls.png")


def _dc_page(title, rows, cols, legend):
    fig = Figure(figsize=(12, 7.4), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, cols)
    fig.subplots_adjust(left=.082, right=.972, bottom=.096, top=.82, wspace=.34, hspace=.56)
    fig.text(.034, .925, title, size=17, weight="bold", color=NAVY, va="center")
    handles = [Line2D([], [], color=c, ls=ls, lw=2.6, label=s) for c, ls, s in legend]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.99, .925),
               ncol=len(legend), frameon=False, columnspacing=1.2)
    return fig, axes


def _tail(ax):
    ax.set_xlim(1.8, 3.3)
    ax.set_xticks([1.8, 2.1, 2.4, 2.7, 3., 3.3])


def draw_dc(out, data, models):
    with _style():
        legend = [(NAVY, "-", "BSIM3"), (ORANGE, ":", "A   長通道"), (TEAL, "--", "B   四項修正")]
        fig, axes = _dc_page("固定閘壓 1.2 V   /   電流與飽和區斜率", 2, 3, legend)
        for col, (label, name) in enumerate((("5", "long"), ("1", "mid"), ("0.5", "short"))):
            key = name+"_out12"
            p, cases = data[key], models[key]
            for ax, field, unit in zip(axes[:, col], ("id", "gds"), ("$I_D$ (μA)", "$g_{ds}$ (μS)")):
                title = f"L = {label} μm" if field == "id" else f"L = {label} μm    /    汲壓放大"
                _axes(ax, title, unit, gate=False)
                tail = p["vd"] >= 1.8 if field == "gds" else slice(None)
                for curve, (color, style, _) in zip((p, cases["a"], cases["b"]), legend):
                    ax.plot(p["vd"][tail], curve[field][tail]*1e6, color=color, ls=style, lw=2.6)
                if field == "gds":
                    _tail(ax)
                    ax.set_ylim(bottom=-.06*ax.get_ylim()[1])
                else:
                    ax.set_ylim(bottom=0)
        _save(fig, out/"dc_output.png")

        legend = [(NAVY, "-", "BSIM3"), (TEAL, "--", "B   四項修正"), (ORANGE, ":", "B   關閉一項")]
        fig, axes = _dc_page("一次關閉一項   /   固定其餘參數", 2, 2, legend)
        panels = (
            ("short_out12", "clm", "gds", "關閉 CLM    L = 0.5 μm，閘壓 1.2 V", "$g_{ds}$ (μS)"),
            ("long_out12", "dibl", "gds", "關閉 DIBL    L = 5 μm，閘壓 1.2 V", "$g_{ds}$ (μS)"),
            ("long_low", "mobility", "gm", "關閉遷移率退化    L = 5 μm，汲壓 0.05 V", "$g_m$ (μS)"),
            ("short_high", "velocity", "id", "關閉速度飽和    L = 0.5 μm，汲壓 3.3 V", "$I_D$ (mA)"),
        )
        for ax, (key, effect, field, title, unit) in zip(axes.flat, panels):
            p, cases = data[key], models[key]
            gate = field != "gds"
            _axes(ax, title, unit, gate)
            x = p["vg" if gate else "vd"]
            mask = slice(None) if gate else x >= 1.8
            scale = 1e3 if field == "id" else 1e6
            lines = (p, cases["b"], cases["no_"+effect])
            _lines(ax, x[mask], *(y[field][mask]*scale for y in lines))
            if not gate:
                _tail(ax)
            ax.set_ylim(bottom=0)
        _save(fig, out/"dc_effects.png")


def draw_body(out, panels):
    with _style():
        legend = [(NAVY, "-", "BSIM3"), (ORANGE, ":", "B   固定斜率"),
                  (TEAL, "--", "C   平方根")]
        fig, axes = _dc_page("基板反偏    /    汲壓 0.05 V", 2, 2, legend)
        for row, (length, bulk, left) in enumerate(((5e-6, -3.3, 1.), (.5e-6, -.5, 0.))):
            series = panels[length, bulk]
            x = series["bsim"]["vg"]
            for ax, field in zip(axes[row], ("id", "gmb")):
                title = f"L = {length*1e6:g} μm，基板反偏 {abs(bulk):g} V"
                _axes(ax, title, "$I_D L/W$ (A)" if field == "id" else "$g_{mb}$ (μS)")
                for name, (color, style, _) in zip(("bsim", "b", "c"), legend):
                    scale = length/ref.WIDTH if field == "id" else 1e6
                    ax.plot(x, series[name][field]*scale, color=color, ls=style, lw=2.5)
                if field == "id":
                    ax.set_yscale("log")
                    ax.axhspan(1e-12, 1e-9, color="#d6e9f4", alpha=.60, zorder=-1)
                    ax.set_ylim(1e-15, 1e-4)
                    ax.set_xlim(left, left+1.8)
                    ax.set_xticks(left+np.arange(7)*.3)
                    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
                else:
                    ax.set_ylim(bottom=0)
        _save(fig, out/"body.png")
