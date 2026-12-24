"""JSON-compatible SI data shared by the browser and the batch report."""

from .pn import EPS, LENGTH, MU_N, MU_P, NI, Q, TAU, TEMP, VT

FIELDS = ("psi", "n", "p", "recombination", "field", "jn", "jp")


def _row(step):
    data = dict(bias=step.bias, kind="auxiliary" if step.auxiliary else "target",
                retries=list(step.retries), message=step.message)
    point = step.point
    if point is None:
        data["status"] = "skipped" if step.message.startswith("skipped") else "failed"
        return data
    data.update(status="ok", current=point.density, spread=point.spread, iterations=point.iterations,
                residual=point.residual, update=point.update)
    for name in FIELDS:
        data[name] = getattr(point, name).tolist()
    return data


def report(j, rows):
    return dict(
        parameters=dict(na=j.na, nd=j.nd, segments=j.mesh.n_edges, srh=j.srh,
                        length=LENGTH, junction=LENGTH/2, ni=NI, temperature=TEMP, vt=VT, q=Q,
                        mu_n=MU_N, mu_p=MU_P, epsilon=EPS, tau_n=TAU, tau_p=TAU,
                        charge_scale=j.charge_scale, current_scale=j.current_scale),
        units=dict(x="m", mid="m", length="m", junction="m", na="m^-3", nd="m^-3", ni="m^-3",
                   doping="m^-3", temperature="K", vt="V", q="C", epsilon="F/m", tau_n="s", tau_p="s",
                   mu_n="m^2/(V s)", mu_p="m^2/(V s)", charge_scale="C/m^2", current_scale="A/m^2",
                   bias="V", current="A/m^2", spread="A/m^2", psi="V", n="m^-3", p="m^-3",
                   recombination="m^-3 s^-1", field="V/m", jn="A/m^2", jp="A/m^2",
                   residual="1", update="1"),
        x=list(j.mesh.x), mid=[(a+b)/2 for a, b in zip(j.mesh.x, j.mesh.x[1:])],
        doping=j.doping.tolist(), points=[_row(row) for row in sorted(rows, key=lambda s: s.bias)])
