"""Nonuniform two-edge SI case shared by assembly and solve tests."""

from device import Field, Mesh1D


MODES = ("analytic", "dense", "sparse")


def fields(values=(2, 0, 4), epsilon=(1, 1), rho=(-2, -2, -2), x=(0, 1, 3)):
    mesh = Mesh1D(x)
    return (
        Field(mesh, "potential", location="vertex", role="unknown", unit="V", values=values),
        Field(mesh, "eps", location="edge", role="parameter", unit="F/m", values=epsilon),
        Field(mesh, "charge", location="vertex", role="parameter", unit="C/m^3", values=rho),
    )
