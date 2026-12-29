"""Refresh the source cells of the self-contained Colab demo after code edits."""

import json
from pathlib import Path


def sync(notebook_name='M5-Poisson-Ghost.ipynb'):
    path = Path(__file__).with_name(notebook_name)
    notebook = json.loads(path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        name = cell['metadata'].get('m5_source')
        if name:
            body = (path.resolve().parents[1]/name).read_text(encoding='utf-8')
            if "'''" in body:
                raise ValueError(f"raw string delimiter in {name}")
            code = f"#@title {name}\nsources[{name!r}] = r'''{body}'''"
            cell['source'] = code.splitlines(keepends=True)
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    sync()
    sync('M5-Krylov-Reuse.ipynb')
    sync('M5-Stitching.ipynb')
