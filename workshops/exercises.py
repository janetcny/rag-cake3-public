"""Editable cell magic, isolated workers, and one guarded notebook lifetime.

Notebook authors call start_notebook() once and use its returned lesson. Do not
nest workshop() inside that lifetime. Reference cells never read worker state.
"""
import atexit
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from workshops.helpers import REPO_ROOT, workshop
from workshops.offline import CREDENTIAL_MARKERS

SOURCE_LIMIT = 65536
INPUT_LIMIT = 262144
OUTPUT_LIMIT = 32768
WORKER_SECONDS = 3
MUTATIONS = {
    'unfinished': "raise NotImplementedError('finish this exercise')\n",
    'incorrect': 'result = None\n',
    'raising': "raise RuntimeError('exercise mutation')\n",
    'syntax-invalid': 'def unfinished(\n',
}
EXPECTED = {'default': 'passed', 'unfinished': 'unfinished', 'incorrect': 'incorrect',
            'raising': 'runtime-error', 'syntax-invalid': 'syntax-error'}
_STATE = None


def child_environment(runtime, repo=REPO_ROOT):
    runtime, repo = Path(runtime).resolve(), Path(repo).resolve()
    if runtime.is_relative_to(repo):
        raise ValueError('Child runtime must be external')
    env = {k: v for k, v in os.environ.items()
           if not any(marker in k.upper() for marker in CREDENTIAL_MARKERS)}
    env.update({
        'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(repo) + os.pathsep + str(repo / 'src'),
        'WORKSHOP_REPO': str(repo), 'WORKSHOP_RUNTIME_ROOT': str(runtime),
        'TMPDIR': str(runtime), 'XDG_CACHE_HOME': str(runtime / 'cache'),
        'JUPYTER_RUNTIME_DIR': str(runtime / 'jupyter'),
        'JUPYTER_DATA_DIR': str(runtime / 'jupyter-data'),
        'JUPYTER_CONFIG_DIR': str(runtime / 'jupyter-config'),
        'IPYTHONDIR': str(runtime / 'ipython'), 'MPLCONFIGDIR': str(runtime / 'matplotlib'),
        'HF_HOME': str(runtime / 'huggingface'), 'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1', 'OMP_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
    })
    return env


@contextmanager
def _exercise_directory(runtime):
    """Clean external worker state using absolute paths under the active guard.

    TemporaryDirectory's fd-based recursive cleanup is deliberately unsupported
    by OfflineGuard. Do not weaken that guard or suppress cleanup failures.
    Workers are killed/reaped before this context exits.
    """
    directory = Path(tempfile.mkdtemp(prefix='exercise-', dir=runtime)).resolve()
    try:
        yield directory
    finally:
        def traversal_error(error):
            raise error

        for parent, directories, files in os.walk(
            directory, topdown=False, followlinks=False, onerror=traversal_error
        ):
            parent = Path(parent)
            for name in files:
                (parent / name).unlink()
            for name in directories:
                child = parent / name
                if child.is_symlink():
                    child.unlink()
                else:
                    child.rmdir()
        directory.rmdir()


def run_exercise(source, spec, runtime, timeout=WORKER_SECONDS):
    """Transport only JSON fixtures and trusted invariant text, never globals."""
    if len(source.encode('utf-8')) > SOURCE_LIMIT:
        return {'status': 'source-limit', 'output': ''}
    inputs = json.loads(json.dumps(spec['inputs']))
    if len(json.dumps(inputs).encode('utf-8')) > INPUT_LIMIT:
        return {'status': 'input-limit', 'output': ''}
    runtime = Path(runtime).resolve()
    if runtime.is_relative_to(REPO_ROOT):
        raise ValueError('Exercise runtime must be external')
    with _exercise_directory(runtime) as directory:
        payload = {'source': source, 'inputs': inputs, 'check': spec['check'], 'runtime': str(directory)}
        request = directory / 'input.json'
        response = directory / 'output.json'
        errors = directory / 'stderr.txt'
        request.write_text(json.dumps(payload), encoding='utf-8')
        # Files avoid creating writable pipe descriptors inside OfflineGuard.
        # Its exact subprocess allowance intentionally accepts only this argv.
        with request.open('rb') as incoming, response.open('wb') as outgoing, errors.open('wb') as stderr:
            process = subprocess.Popen(
                [sys.executable, '-B', str(REPO_ROOT / 'workshops/exercise_worker.py')],
                stdin=incoming, stdout=outgoing, stderr=stderr,
                cwd=str(directory), env=child_environment(directory),
            )
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
                return {'status': 'timeout', 'output': ''}
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=2)
        if process.returncode or response.stat().st_size > 131072 or errors.stat().st_size:
            raise RuntimeError('Exercise worker transport failed')
        result = json.loads(response.read_text(encoding='utf-8'))
        if not isinstance(result, dict) or not isinstance(result.get('status'), str):
            raise RuntimeError('Malformed worker acknowledgement')
        return result


def start_notebook():
    """Install guards before production imports; return the shared reference lesson.

    In automated runs the validator supplies the exact exercise specification.
    In a frontend, metadata is resolved from WORKSHOP_NOTEBOOK, or a filename
    passed to configure_frontend() before calling this function.
    """
    global _STATE
    if _STATE is not None:
        return _STATE['lesson']
    from IPython import get_ipython
    shell = get_ipython()
    if shell is None:
        raise RuntimeError('start_notebook requires an IPython kernel')
    config_path = os.environ.get('WORKSHOP_EXERCISE_SPEC')
    if config_path:
        configuration = json.loads(Path(config_path).read_text(encoding='utf-8'))
    else:
        name = os.environ.get('WORKSHOP_NOTEBOOK')
        if not name:
            raise RuntimeError('Call configure_frontend with this notebook filename first')
        manifest = json.loads((REPO_ROOT / 'workshops/course_manifest.json').read_text(encoding='utf-8'))
        matches = [entry for entry in manifest['lessons'] if entry['path'] == 'workshops/' + name]
        if len(matches) != 1 or matches[0]['status'] != 'implemented':
            raise ValueError('Notebook is not an implemented manifest entry')
        entry = matches[0]
        import nbformat
        notebook = nbformat.read(REPO_ROOT / entry['path'], as_version=4)
        cells = {cell.id: cell for cell in notebook.cells}
        configuration = {'exercises': [dict(spec, answer=cells[spec['solution']].source)
                                      for spec in entry['exercises']]}
    specs = configuration['exercises']
    if len({spec['id'] for spec in specs}) != len(specs):
        raise ValueError('Duplicate exercise identifiers')
    ports = []
    try:
        from ipykernel.connect import get_connection_file
        connection = json.loads(Path(get_connection_file()).read_text(encoding='utf-8'))
        ports = [connection[key] for key in ('shell_port', 'iopub_port', 'stdin_port', 'control_port', 'hb_port')]
    except (OSError, RuntimeError):
        pass
    context = workshop(kernel_ports=ports)
    lesson = context.__enter__()
    state = {'lesson': lesson, 'context': context, 'specs': {spec['id']: spec for spec in specs}, 'seen': set()}

    def exercise(line, cell):
        identifier = line.strip()
        # Inventory uniqueness belongs to static notebook validation. A learner
        # may edit and retry the same registered cell within this kernel.
        if identifier not in state['specs']:
            raise ValueError('Unknown exercise: ' + identifier)
        spec = state['specs'][identifier]
        # A complete answer must satisfy the same actual invariant as the learner.
        answer = run_exercise(spec['answer'], spec, lesson.root)
        if answer['status'] != 'passed':
            raise AssertionError('Reference answer failed: ' + identifier + ': ' + answer['status'])
        result = run_exercise(cell, spec, lesson.root)
        state['seen'].add(identifier)
        if result['status'] in {'guard-error', 'checker-error', 'protocol-error'}:
            raise RuntimeError('Exercise boundary failure: ' + identifier + ': ' + result['status'])
        # Feedback stays inside one JSON record; learner prints cannot impersonate
        # reference checkpoints or extra exercise acknowledgements.
        print('WORKSHOP_EXERCISE ' + json.dumps({'id': identifier, **result}, ensure_ascii=True))

    try:
        shell.register_magic_function(exercise, magic_kind='cell', magic_name='exercise')
    except BaseException:
        context.__exit__(*sys.exc_info())
        raise
    _STATE = state
    atexit.register(finish_notebook)
    return lesson


def configure_frontend(filename):
    """Call before start_notebook in a notebook's independently runnable setup."""
    if _STATE is not None:
        return
    if Path(filename).name != filename or not filename.endswith('.ipynb'):
        raise ValueError('Supply the exact notebook basename')
    os.environ['WORKSHOP_NOTEBOOK'] = filename


def finish_notebook():
    global _STATE
    if _STATE is not None:
        state, _STATE = _STATE, None
        state['context'].__exit__(None, None, None)
