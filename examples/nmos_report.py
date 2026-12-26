"""Turn a completed examples.nmos output directory into a single offline lab."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np


def _encoded(a):
    return b64encode(np.asarray(a, dtype="<f4").tobytes()).decode("ascii")


def _attach(case, raw):
    nx = len(case["x_m"])
    ny = len(case["y_m"])-case["interface"]
    i, j = raw["edges"].T
    # Mid-face current densities in +x and +y. Recover grid order by vertex ID.
    horizontal = np.flatnonzero(j-i == 1)
    vertical = np.flatnonzero(j-i == nx)
    horizontal = horizontal[np.argsort(i[horizontal])]
    vertical = vertical[np.argsort(i[vertical])]
    if len(horizontal) != ny*(nx-1) or len(vertical) != (ny-1)*nx:
        raise ValueError("expected rectangular transport mesh")
    expected = {f"{k}_psi" for k, row in enumerate(case["points"]) if row["status"] == "ok"}
    if {key for key in raw if key.endswith("_psi")} != expected:
        raise ValueError("summary and field point sets mismatch")
    for k, row in enumerate(case["points"]):
        if row["status"] != "ok":
            continue
        psi, n, p, jn, jp = (raw[f"{k}_{name}"] for name in ("psi", "n", "p", "jn", "jp"))
        if (psi.shape != (nx*len(case["y_m"]),) or not n.shape == p.shape == (nx*ny,)
                or not jn.shape == jp.shape == i.shape
                or psi[case["probe"]] != row["center_V"] or n[nx//2] != row["center_n"]
                or p[nx//2] != row["center_p"]):
            raise ValueError(f"summary and fields mismatch at point {k}")
        current = jn+jp
        row["map"] = dict(psi=_encoded(psi[-nx*ny:]),
                          n=_encoded(np.log10(n*1e-6)),
                          p=_encoded(np.log10(p*1e-6)),
                          jx=_encoded(current[horizontal]), jy=_encoded(current[vertical]))


def write(folder):
    folder = Path(folder)
    data = json.loads((folder/"nmos.json").read_text(encoding="utf-8"))
    for case in data["cases"]:
        path = folder/case["file"]
        if path.resolve().parent != folder.resolve():
            raise ValueError("data file must be in report directory")
        with np.load(path, allow_pickle=False) as raw:
            _attach(case, raw)
    doc = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (folder/"nmos.html").write_text(doc.replace("@DATA@", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    write(parser.parse_args().folder)
