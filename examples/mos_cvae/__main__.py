"""Run the paired intrinsic MOS experiment locally. See docs/mos-cvae.md."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from .circuit import inverter_check
from .data import SIZES, generate
from .evaluate import evaluate
from .plots import export
from .train import compare, preset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="cache and runs directory")
    parser.add_argument("--profile", choices=SIZES, default="pilot")
    parser.add_argument("--seed", type=int, help="V1.1 data seed")
    parser.add_argument("--train-seed", type=int, default=17)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--inverter", action="store_true", help="one-pair DC and AC diagnostic")
    parser.add_argument("--pulse-ps", type=int, choices=(25, 50, 100), help="also run a 12 ns pulse")
    args = parser.parse_args()
    cfg = replace(preset(args.profile), train_seed=args.train_seed)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    torch.set_num_threads(1)
    data = args.root / "data"
    out = args.root / f"{cfg.profile}-{cfg.seed}-{cfg.train_seed}"
    generate(data, cfg.profile, cfg.seed)

    def report(rows):
        r = rows[-1]
        if r["epoch"] == 1 or r["epoch"] % 5 == 0:
            print(f'{r["phase"]} {r["epoch"]}  validation loss {r["val_loss"]:.5g}', flush=True)

    compare(data, out, cfg, args.device, report)
    print(json.dumps(evaluate(data, out, args.device), indent=2))
    if args.inverter or args.pulse_ps:
        inverter_check(data, out, pulse_ps=args.pulse_ps or 0)
    export(out)
    print(out.resolve())


if __name__ == "__main__":
    main()
