"""Run from the repository root with python3 -m examples.bsim3_compare."""
import argparse
from pathlib import Path

from . import body_study, compare, model, reference, study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("bsim3-results"))
    parser.add_argument("--disable", nargs="+", choices=tuple(model.EFFECTS), default=(),
                        help="Also export B with these corrections disabled, without refitting.")
    parser.add_argument("--body", action="store_true",
                        help="Also compare square-root depletion and run a DC load-line check.")
    args = parser.parse_args()
    version, data = reference.simulate(include_dc=True, include_body=args.body)
    info, models = compare.write_results(args.output, version, data)
    from . import figures
    figures.draw(args.output, data, models)
    print(version, "BSIM3", info["bsim3"], "volume 3 sweeps", len(reference.SWEEPS))
    print("Volume 3 calibration", info["fit"], "points", info["curves"]["long_low"]["fit_count"])
    fits = study.calibrate(data, psi_ref=body_study.PSI_REF if args.body else None)
    if args.body:
        result = body_study.export(args.output/"body", version, data, fits)
        print("Nonlinear depletion", fits["c"], "load line", result["load"]["c"])
    out = args.output/"dc"
    cases = study.export(out, version, data, fits, args.disable)
    figures.draw_dc(out, data, cases)
    print("Matched DC sweeps", len(cases), "A", fits["a"]["params"], "B", fits["b"]["params"])
    if args.disable:
        print("selected columns in dc/curves.csv omit", *args.disable)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
