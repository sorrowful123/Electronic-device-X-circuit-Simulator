"""Check an alternative DC solve against a frozen nmos.json. Standard library only."""

import argparse
import json
import math
from pathlib import Path

QUICK = (0., .5, .9, 1.2)
# These tolerances compare methods on identical meshes only.
LIMITS = {"Id": (1e-15, 1e-4), "Is": (1e-15, 1e-4), "Ib": (1e-15, 1e-4),
          "cut": (1e-15, 1e-4), "back_right": (1e-15, 1e-4), "center_V": (2e-6, 0.),
          "center_n": (0., 1e-4), "center_p": (0., 1e-4)}


def _index(items, keys):
    data = {tuple(item[k] for k in keys): item for item in items}
    if not data or len(data) != len(items):
        raise ValueError(f"empty or duplicate keys: {keys}")
    return data


def _valid(row):
    fields = (*LIMITS, "cut_error", "back_right", "kcl", "Ig", "imbalance", "residual", "update")
    if row["status"] != "ok" or not all(
            type(row[k]) in (int, float) and math.isfinite(row[k]) for k in fields):
        return False
    ids = row["Id"], row["Is"], row["Ib"]
    bound = 2e-14+1e-6*max(map(abs, ids))
    return (row["Ig"] == 0. and min(row["center_n"], row["center_p"]) > 0.
            and (row["Vd"] != 0 or all(i == 0. for i in ids))
            and 0 <= row["residual"] <= 1e-10 and 0 <= row["update"] <= 1e-8
            and 0 <= row["imbalance"] <= bound and abs(sum(ids)) <= bound
            and abs(row["kcl"]) <= bound and abs(row["cut_error"]) <= bound
            and abs(row["cut"]-row["Id"]-row["back_right"]) <= bound)


def check(reference, candidate, *, quick=False):
    """Return all failures. Method labels, files and iteration counts can differ."""
    errors = []
    if (reference["format"] != "nmos-dc-v1"
            or any(reference[k] != candidate[k] for k in ("model", "format", "units"))):
        return ["different model, format or units"]
    ref, new = (_index(doc["cases"], ("level", "length_um")) for doc in (reference, candidate))
    if ref.keys() != new.keys():
        return ["different mesh levels or lengths"]
    for key, case in ref.items():
        other = new[key]
        if any(case[k] != other[k] for k in ("x_m", "y_m", "interface", "probe")):
            errors.append(f"{key}: different coordinates or sample location")
            continue
        rows, runs = (_index(c["points"], ("Vg", "Vd")) for c in (case, other))
        if quick:
            rows = {b: p for b, p in rows.items() if b[0] in QUICK}
            if set(rows) != {(v, d) for v in QUICK for d in (0., .05)}:
                errors.append(f"{key}: reference missing quick points")
        if rows.keys() != runs.keys():
            errors.append(f"{key}: different bias sets")
            continue
        for bias, p in rows.items():
            q = runs[bias]
            label = f"level,L={key} Vg,Vd={bias}"
            if not _valid(p) or not _valid(q):
                errors.append(f"{label}: failed, invalid or unbalanced")
                continue
            for field, (atol, rtol) in LIMITS.items():
                if abs(q[field]-p[field]) > atol+rtol*abs(p[field]):
                    errors.append(f"{label}: {field} {q[field]:.8g} vs {p[field]:.8g}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    try:
        ref, new = (json.loads(path.read_text(encoding="utf-8"))
                    for path in (args.reference, args.candidate))
        errors = check(ref, new, quick=args.quick)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(f'{sum(len(c["points"]) for c in new["cases"])} points, {len(errors)} differences')
    for issue in errors:
        print(issue)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
