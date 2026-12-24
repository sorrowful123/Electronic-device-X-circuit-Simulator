"""Adaptive BDF1/2 checks against the fixed-grid examples. Run as a module."""

from .rectifier import metrics, rectifier
from .transient_methods import PERIOD, lc_metrics, rectifier_reference, tank


def tank_run(rtol):
    return tank().vsvo((PERIOD * k / 40 for k in range(441)), breakpoints=[PERIOD],
                       rtol=rtol, atol_v=rtol/10, atol_i=rtol/1000, max_step=PERIOD/24)


def rectifier_run(rtol, cycles=10):
    return rectifier().vsvo((i/10000 for i in range(cycles*200+1)),
                            rtol=rtol, atol_v=rtol/10, max_step=1/1200)


def rectifier_errors(run):
    voltage, current = rectifier_reference([p.time for p in run.points])
    return (max(abs(p.voltage["out"]-v) for p,v in zip(run.points, voltage)),
            max(abs(p.current["D1"]-i) for p,i in zip(run.points, current)))


def counts(run):
    good = [a for a in run.attempts if a.accepted]
    be = sum(a.order == 1 for a in good)
    widths = [a.step*1e6 for a in good]
    return (f"BDF1={be} BDF2={len(good)-be} rejected={run.rejected} "
            f"h(us)=[{min(widths):.5g},{max(widths):.5g}] solves={run.linear_solves}")


if __name__ == "__main__":
    for tol in (1e-4, 1e-5, 1e-6):
        wave = rectifier_run(tol)
        dv, di = rectifier_errors(wave)
        m = metrics(wave.points)
        print(f"RC+D rtol={tol:g} {counts(wave)} ripple={m['ripple']:.7f} V "
              f"max dV={dv*1000:.6g} mV max dI={di*1e6:.6g} uA KCL={wave.kcl_error:.4g} A")
    run = tank_run(1e-5)
    m = lc_metrics(run.points)
    print(f"LC rtol=1e-5 {counts(run)} energy={100*m['energy']:.6f}% lag={m['lag']:.4f} deg")
