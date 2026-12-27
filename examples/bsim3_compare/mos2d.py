"""Optional independent 2-D NMOS reference. Run in a fresh DEVSIM process.

DEVSIM simple_physics uses cm, V, A. Only terminal data leave this script.
"""
import argparse
import json
from pathlib import Path


def simulate(refinement):
    import devsim as ds
    from devsim.python_packages import simple_physics as phys
    from devsim.python_packages.model_create import CreateSolution

    name = "benchmark"
    ds.create_2d_mesh(mesh=name)
    # Rectangular silicon, symmetric 0.2 um side regions, 9 nm gate oxide.
    length, side, bottom, top = 5.5e-5, 2.e-5, 5.e-5, -9.e-7
    for dim, lines in (
        ("x", [(-side, 3.e-6), (0., 6.e-7), (length/2, 2.e-6),
               (length, 6.e-7), (length+side, 3.e-6)]),
        ("y", [(top-3.e-7, 3.e-7), (top, 3.e-7), (0., 1.e-7), (4.e-6, 9.e-7),
               (1.e-5, 1.e-6), (bottom, 6.e-6), (bottom+6.e-6, 6.e-6)])):
        for pos, size in lines:
            ds.add_2d_mesh_line(mesh=name, dir=dim, pos=pos, ps=size/refinement)
    ds.add_2d_region(mesh=name, region="outside", material="Air")
    ds.add_2d_region(mesh=name, region="si", material="Silicon",
                     xl=-side, xh=length+side, yl=0., yh=bottom)
    ds.add_2d_region(mesh=name, region="ox", material="Oxide",
                     xl=0., xh=length, yl=top, yh=0.)
    for terminal, region, left, right, y in (
        ("source", "si", -side, -3.e-6, 0.), ("drain", "si", length+3.e-6, length+side, 0.),
        ("body", "si", -side, length+side, bottom), ("gate", "ox", 0., length, top)):
        ds.add_2d_contact(mesh=name, name=terminal, region=region, material="metal",
                          xl=left, xh=right, yl=y, yh=y)
    ds.add_2d_interface(mesh=name, name="channel", region0="si", region1="ox")
    ds.finalize_mesh(mesh=name)
    ds.create_device(device=name, mesh=name)
    ds.node_model(device=name, region="si", name="NetDoping", equation=(
        f"-1.7e17+2.5e18*erfc((y-8e-6)/1e-6)*(erfc(x/1e-6)+erfc(({length}-x)/1e-6))"))
    for region in ("si", "ox"):
        CreateSolution(name, region, "Potential")
    phys.SetSiliconParameters(name, "si", 300.15)
    phys.SetOxideParameters(name, "ox", 300.15)
    phys.CreateSiliconPotentialOnly(name, "si")
    phys.CreateOxidePotentialOnly(name, "ox", "log_damp")
    electrodes = ("source", "drain", "body")

    def bias(pin, value):
        ds.set_parameter(device=name, name=phys.GetContactBiasName(pin), value=value)

    for pin in electrodes:
        bias(pin, 0.)
        phys.CreateSiliconPotentialOnlyContact(name, "si", pin)
    bias("gate", .46)
    phys.CreateOxideContact(name, "ox", "gate")
    phys.CreateSiliconOxideInterface(name, "channel")
    ds.solve(type="dc", absolute_error=1e-12, relative_error=1e-10, maximum_iterations=60)
    for carrier in ("Electrons", "Holes"):
        CreateSolution(name, "si", carrier)
        ds.set_node_values(device=name, region="si", name=carrier, init_from="Intrinsic"+carrier)
    phys.CreateSiliconDriftDiffusion(name, "si")
    for pin in electrodes:
        phys.CreateSiliconDriftDiffusionAtContact(name, "si", pin)

    def solve():
        ds.solve(type="dc", absolute_error=1.e30, relative_error=1.e-7, maximum_iterations=50)

    def amps(pin):
        return .002*sum(ds.get_contact_current(device=name, contact=pin, equation=eq)
                        for eq in (phys.ece_name, phys.hce_name))

    solve()
    results = []
    # Sweep in opposite directions on alternating gate settings.
    drain = 0
    for gate in range(1, 31):
        bias("gate", .46+gate/10)
        solve()
        if gate not in (10, 20, 30):
            continue
        for target in ((5, 50, 100, 181) if drain < 100 else (181, 100, 50, 5)):
            while drain != target:
                drain += max(-10, min(10, target-drain))
                bias("drain", drain/100)
                solve()
            error = abs(sum(amps(pin) for pin in electrodes))
            current = amps("drain")
            if not (current > 0 and error < max(1e-12, 1e-5*current)):
                raise ArithmeticError((gate, drain, current, error))
            results.append((gate/10, drain/100, current, error))
    return sorted(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refinement", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    data = simulate(args.refinement)
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2)+"\n", encoding="utf8")
