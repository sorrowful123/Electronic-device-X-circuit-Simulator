"""Summarize the repeated DC comparison, with actual quadtree snapshots for offline use."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median

from device.local_stitch import _mask, _OFFSETS
from device.stitching import Leaf, _triangulation


def summarize(data):
    result = []
    for gate in data['gates']:
        samples = [r for r in data['runs'] if r['gate'] == gate]
        by_method = {m: [r for r in samples if r['method'] == m] for m in data['methods']}
        expected = list(range(1, data['repeats']+1))
        for method, runs in by_method.items():
            if sorted(r['repeat'] for r in runs) != expected:
                raise ValueError(f'incomplete or duplicate runs for {gate} V {method}')
        ref = by_method['L3'][0]['stages'][-1]
        times = {m: median(r['total_s'] for r in runs) for m, runs in by_method.items()}
        for method, runs in by_method.items():
            stages = runs[0]['stages']
            last = stages[-1]
            for run in runs:
                other = run['stages'][-1]
                if len(run['stages']) != len(stages) or any(
                        not isclose(other[k], last[k], rel_tol=1e-9)
                        for k in ('vertices', 'Id', 'psi_s', 'n_s')):
                    raise ValueError(f'inconsistent results for {gate} V {method}')
            row = dict(gate_V=gate, method=method, vertices=last['vertices'],
                       unknowns=last['unknowns'], rounds=len(stages)-1,
                       remaining=last['remaining'], total_s=times[method],
                       solve_s=median(r['solve_s'] for r in runs),
                       grid_s=median(r['total_s']-r['solve_s'] for r in runs),
                       min_s=min(r['total_s'] for r in runs), max_s=max(r['total_s'] for r in runs),
                       time_over_L3=times[method]/times['L3'],
                       Id_A_per_m=last['Id'], Id_pct=100*(last['Id']/ref['Id']-1),
                       psi_s_V=last['psi_s'], psi_delta_mV=1000*(last['psi_s']-ref['psi_s']),
                       n_s_per_m3=last['n_s'], n_pct=100*(last['n_s']/ref['n_s']-1))
            result.append(row)
    return result


def report(data, profiles, summary):
    diagonal = data.get('diagonal', 'uniform')
    drawings = []
    for snap in profiles:
        snap = snap.copy()
        if 'leaves' in snap:
            if snap.get('diagonal', 'uniform') != diagonal:
                raise ValueError('profile and timing files have different diagonals')
            leaves = {Leaf(level, x, y) for x, y, level in snap.pop('leaves')}
            # Show the same stitching triangles as the solve in the top 100 nm.
            snap['cells'] = [[k.x, k.y, k.level, _mask(k, leaves.__contains__)]
                             for k in sorted(leaves) if k.y*snap['pitch'] < 100*(1 << k.level)]
        drawings.append(snap)
    rows = []
    for row in summary:
        gate, method = row['gate_V'], row['method']
        runs = [r for r in data['runs'] if (r['gate'], r['method']) == (gate, method)]
        frames = sorted((s for s in drawings if (s['gate'], s['method']) == (gate, method)),
                        key=lambda s: s['step'])
        stages = runs[0]['stages']
        if len(stages) != len(frames):
            raise ValueError('need one drawing per accepted state')
        details = []
        for i, (frame, stage) in enumerate(zip(frames, stages)):
            idx = frame['x'].index(0.)
            if frame['step'] != i or frame['psi'][idx] != stage['psi_s']:
                raise ValueError('profile and timing files disagree')
            cumulative = median(sum(s['total_s'] for s in r['stages'][:i+1]) for r in runs)
            details.append(dict(stage, cumulative=cumulative, frame=frame))
        rows.append(dict(row, details=details))
    obj = dict(rows=rows, gates=data['gates'], repeats=data['repeats'], coords=_OFFSETS,
               diagonal=diagonal, templates=_triangulation('boundary', diagonal),
               rounds=data['max_rounds'])
    html = Path(__file__).with_suffix('.html.in').read_text()
    return html.replace('__DATA__', json.dumps(obj, allow_nan=False, separators=(',', ':')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('profiles', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='HTML path, also writes sibling CSV')
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    summary = summarize(data)
    args.out.write_text(report(data, json.loads(args.profiles.read_text()), summary))
    with args.out.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    main()
