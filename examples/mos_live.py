"""Bundle the browser MOS calculation and teaching view into one offline file."""

import argparse
import json
from pathlib import Path

from device.mos import EPS, EPS_OX, N0, P0, Q, TOX, VT


def page():
    here = Path(__file__)
    model = dict(eps=EPS, ox=EPS_OX, tox=TOX, q=Q, vt=VT, n0=N0, p0=P0)
    script = here.with_suffix(".js").read_text(encoding="utf-8")
    template = here.with_suffix(".html.in").read_text(encoding="utf-8")
    return template.replace("@SOLVER@", script.replace("@MODEL@", json.dumps(model)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page(), encoding="utf-8")


if __name__ == "__main__":
    main()
