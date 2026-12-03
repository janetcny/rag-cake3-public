"""Execute retained notebooks in fresh kernels with this Python interpreter."""

import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory(prefix='rag-notebook-check-') as temp:
        root = Path(temp)
        spec = root / 'kernels' / 'rag-showcase'
        spec.mkdir(parents=True)
        (spec / 'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'RAG showcase validation', 'language': 'python',
        }))
        previous = os.environ.get('JUPYTER_PATH')
        os.environ['JUPYTER_PATH'] = str(root) + (os.pathsep + previous if previous else '')
        os.environ['JUPYTER_RUNTIME_DIR'] = str(root / 'runtime')
        try:
            for path in sorted((ROOT / 'workshops').glob('*.ipynb')):
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                NotebookClient(notebook, timeout=120, kernel_name='rag-showcase',
                               resources={'metadata': {'path': str(ROOT)}}).execute()
                print('PASS', path.name, flush=True)
        finally:
            if previous is None:
                os.environ.pop('JUPYTER_PATH', None)
            else:
                os.environ['JUPYTER_PATH'] = previous
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
