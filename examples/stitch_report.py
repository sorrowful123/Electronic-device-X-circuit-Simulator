"""Build an offline inspection of actual quadtree cells and their Box solutions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .poisson_stitch import experiment, field


def frame(s, phi):
    xy = np.array(s.mesh.points)
    error = phi-field(*xy.T)[0]
    leaves = []
    for k, ids in s.triangles.items():
        h = s.tree.pitch/(1 << k.level)
        leaves.append((k.x*h, k.y*h, h, s.masks[k], ids.start, ids.stop))
    points = np.column_stack((xy, phi, error)).round(10).tolist()
    return dict(leaves=leaves, points=points, cells=s.mesh.cells)


def build(path):
    cases = []
    for load, fraction in [('dual', .1), ('vertex', .5)]:
        frames = [{} for _ in range(4)]

        def capture(step, mode, s, phi):
            frames[step][mode] = frame(s, phi)

        report = experiment(16, 3, 3, 'off', load=load, fraction=fraction,
                            audit=True, capture=capture)
        cases.append(dict(report=report, frames=frames))
    uniform = experiment(64, 0, 3, 'off')['steps'][0]['boundary']
    template = Path(__file__).with_name('stitch_report.html.in').read_text(encoding='utf8')
    data = json.dumps(dict(cases=cases, uniform=uniform), allow_nan=False, separators=(',', ':'))
    path.write_text(template.replace('__REPORT__', data), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('M5-Stitching.html'))
    build(parser.parse_args().out)
