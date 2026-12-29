"""Compare the CPU update and full reconstruction at controlled split fractions."""

import argparse
import json
from pathlib import Path
import platform
from statistics import median

import numpy as np
import scipy

from .poisson_local import experiment


def study(base=32, repeats=3, shares=(.01,.05,.2,.5,.9)):
    if type(repeats) is not int or repeats < 1:
        raise ValueError('重複次數必須是正整數')
    report = dict(base=base, repeats=repeats, machine=platform.machine(),
                  python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, rows=[])
    for mode in ('boundary','center'):
        # Warm up once. Each sample starts from a fresh, identical uniform grid.
        experiment(base,1,mode=mode,share=.01)
        for share in shares:
            runs = [experiment(base,1,mode=mode,share=share)['steps'][1]
                    for _ in range(repeats)]
            local = median(r['local_s'] for r in runs)
            full = median(r['audit']['full_s'] for r in runs)
            report['rows'].append(dict(mode=mode, share=share, local_s=local, full_s=full,
                                       ratio=full/local, runs=runs))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', type=Path, default=Path('local-study.json'))
    args = parser.parse_args()
    result = study(args.base,args.repeats)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print('mode     marked   local(ms)   full(ms)  full/local')
    for row in result['rows']:
        print(f"{row['mode']:9s} {row['share']:5.0%} {row['local_s']*1000:10.2f}"
              f" {row['full_s']*1000:10.2f} {row['ratio']:10.2f}")
