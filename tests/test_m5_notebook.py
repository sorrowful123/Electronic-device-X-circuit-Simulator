"""Keep the standalone Colab experiment aligned with the tested implementation."""

import ast
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ColabTests(unittest.TestCase):
    def check_notebook(self, name, required):
        path = ROOT/'examples'/name
        self.assertTrue(path.is_file())
        notebook = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(notebook['metadata']['accelerator'], 'GPU')
        embedded = set()
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            self.assertEqual(cell['outputs'], [])
            self.assertIsNone(cell['execution_count'])
            source = ''.join(cell['source'])
            compile(source, '<colab>', 'exec')
            name = cell['metadata'].get('m5_source')
            if name:
                assign, = ast.parse(source).body
                target, = assign.targets
                self.assertEqual(target.value.id, 'sources')
                self.assertEqual(ast.literal_eval(target.slice), name)
                self.assertEqual(ast.literal_eval(assign.value),
                                 (ROOT/name).read_text(encoding='utf-8'), name)
                embedded.add(name)
        self.assertEqual(embedded, required)

    def test_stitching_experiment_is_self_contained(self):
        from examples.poisson_stitch import SOURCES
        self.check_notebook("M5-Stitching.ipynb", set(SOURCES))

    def test_reuse_experiment_is_self_contained(self):
        from examples.poisson_reuse import SOURCES
        self.check_notebook('M5-Krylov-Reuse.ipynb', set(SOURCES))

    def test_notebook_embeds_current_sources_and_has_no_saved_runs(self):
        self.check_notebook('M5-Poisson-Ghost.ipynb', {
            'device/mesh.py', 'device/poisson_scan.py', 'device/poisson_ghost.cu',
            'examples/poisson_cuda.py', 'examples/poisson_benchmark.py',
            'prototypes/Device-Lab-ghost.html',
        })
