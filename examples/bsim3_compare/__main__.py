"""Run from the repository root with python3 -m examples.bsim3_compare."""
import argparse
from pathlib import Path

from . import compare, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("bsim3-results"))
    args = parser.parse_args()
    version, data = reference.simulate()
    info, models = compare.write_results(args.output, version, data)
    from . import figures
    figures.draw(args.output, data, models)
    print(version, "BSIM3", info["bsim3"], "curves", len(data))
    print("Calibration", info["fit"], "points", info["curves"]["long_low"]["fit_count"])
    print(args.output.resolve())


if __name__ == "__main__":
    main()
