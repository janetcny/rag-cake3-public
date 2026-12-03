"""Foundation contracts. Run with bytecode/cache output disabled externally."""

import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pytest

from workshops.helpers import (
    CORPUS, REPO_ROOT, TEACHING_MODEL, CapturingClient, CapturingReranker,
    CapturingRetriever, TeachingEmbedder, assert_preserved, checkpoint,
    show_source, snapshot_tree, source_excerpt, teaching_generator, workshop,
)
from workshops.offline import OfflineGuard, OfflineViolation


def test_source_path_setup_without_pythonpath(monkeypatch):
    source_root = REPO_ROOT / 'src'
    # Reproduce the supplied acceptance failure without depending on the
    # coordinator's inherited PYTHONPATH or pytest's import-path choices.
    caller_path = [entry for entry in sys.path
                   if Path(entry or os.curdir).resolve() != source_root]
    monkeypatch.setattr(sys, 'path', caller_path)
    monkeypatch.delenv('PYTHONPATH', raising=False)
    before = snapshot_tree()
    with workshop() as lesson:
        import rag_cake3
        assert sys.path[0] == str(source_root)
        assert Path(rag_cake3.__file__).resolve() == source_root / 'rag_cake3' / '__init__.py'
        assert lesson.build()['store'].count > 0
    assert sys.path is caller_path
    with pytest.raises(RuntimeError, match='source-path cleanup'):
        with workshop():
            assert sys.path[0] == str(source_root)
            raise RuntimeError('source-path cleanup')
    assert sys.path is caller_path
    assert_preserved(before)


def test_fixture_fidelity_and_scope():
    with workshop() as lesson:
        from rag_cake3.loader import load_documents, parse_head
        for relative, expected in CORPUS.items():
            assert (lesson.cfg.book_root / relative).read_text(encoding='utf-8') == expected
        docs = load_documents(lesson.cfg)
        by_path = {doc.rel_path: doc for doc in docs}
        assert len(docs) == 5
        assert not any('9999' in path or '_meta' in path or path == 'empty.md' for path in by_path)
        exp = by_path['api/2201/vector/exp.md']
        assert exp.target == '2201' and exp.section == 'api' and exp.paradigm == 'vector'
        assert exp.declared_targets == ('2201', 'other')
        assert exp.evidence_floor == 'UN' and exp.support == 'teaching-only'
        assert exp.selection_keys == ('compute.exp',) and exp.not_for == ('compute.matmul',)
        assert not exp.text.startswith('---') and '```yaml' in exp.text
        assert by_path['README.md'].kind == 'guide'
        assert by_path['api/2201/vector/add.md'].selection_keys == ('compute.add',)
        assert parse_head('```yaml\n[not, a, mapping]\n```') == {}
        assert parse_head('```yaml\nbad: [\n```') == {}


def test_vectors_are_visible_deterministic_and_nonzero():
    embedder = TeachingEmbedder()
    vectors = np.array(embedder.embed_documents(['exp input', 'unknown', '指数']))
    assert vectors.shape == (3, embedder.dimension)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    np.testing.assert_allclose(vectors[0], embedder.embed_query('exp input'))
    np.testing.assert_allclose(vectors[1], vectors[2])
    assert vectors[0, embedder.vocabulary.index('exp')] > 0
    assert embedder.name == TEACHING_MODEL
    assert embedder.document_calls == [['exp input', 'unknown', '指数']]
    assert embedder.query_calls == ['exp input']


def test_real_index_alignment_filtering_and_reopen():
    with workshop() as lesson:
        from rag_cake3.numpy_store import NumpyStore
        values = lesson.build()
        chunks, store = values['chunks'], values['store']
        assert store.path == lesson.root / 'index' / 'vectors.npz'
        assert store.path.is_file() and store.count == len(chunks) > len(values['documents'])
        assert lesson.embedder.document_calls == [[chunk.embedding_text() for chunk in chunks]]
        assert [chunk.text for chunk in chunks] == store._texts
        assert [chunk.rel_path for chunk in chunks] == [meta['rel_path'] for meta in store._metas]
        np.testing.assert_allclose(np.linalg.norm(store._vectors, axis=1), 1, atol=1e-6)
        query = 'exp input'
        q = np.array(lesson.embedder.embed_query(query), dtype=np.float32)
        order = np.argsort(-(store._vectors @ q))[:3]
        hits = store.query(query, k=3)
        assert [hit.text for hit in hits] == [store._texts[i] for i in order]
        np.testing.assert_allclose([hit.similarity for hit in hits], (store._vectors @ q)[order])
        assert store.query(query, where={'target': 'missing'}) == []
        assert all(hit.metadata['target'] == 'common' for hit in store.query(query, where={'target': 'common'}))
        reopened = NumpyStore(TeachingEmbedder(), lesson.cfg)
        assert reopened.count == store.count
        np.testing.assert_array_equal(reopened._vectors, store._vectors)
        other = TeachingEmbedder()
        other.name = 'workshop-incompatible-space'
        with pytest.raises(ValueError, match='built with'):
            NumpyStore(other, lesson.cfg)


def test_capturing_reranker_drives_production_wrapper():
    with workshop() as lesson:
        from rag_cake3.retrieval import Hit
        from rag_cake3.reranker import RerankingRetriever
        hits = [Hit('body A', {'rel_path': 'a.md', 'heading_trail': 'Alpha'}, .2),
                Hit('body B', {'rel_path': 'b.md', 'heading_trail': 'Beta'}, .3)]
        base = CapturingRetriever(hits)
        scorer = CapturingReranker([1., 9.])
        wrapper = RerankingRetriever(base, scorer, fanout=4, cfg=lesson.cfg)
        result = wrapper.query('question', k=2)
        assert base.calls == [{'text': 'question', 'k': 8, 'where': None}]
        assert scorer.calls == [('question', ['a.md\nAlpha\n\nbody A', 'b.md\nBeta\n\nbody B'])]
        assert [hit.rel_path for hit in result] == ['b.md', 'a.md']
        assert [hit.similarity for hit in result] == [1., 0.]
        with pytest.raises(ValueError, match='one teaching score'):
            scorer.score('question', ['only one'])


def test_generation_capture_and_empty_results_use_production():
    with workshop() as lesson:
        from rag_cake3.generator import SYSTEM_PROMPT, format_context
        from rag_cake3.retrieval import Hit
        hit = Hit('fixture evidence', {'rel_path': 'entry.md', 'heading_trail': 'Inputs',
                                     'target': '2201', 'evidence_floor': 'UN'}, .1)
        base = CapturingRetriever([hit, hit])
        client = CapturingClient('Fixed teaching answer [entry.md]')
        with teaching_generator(base, lesson.cfg, client) as (generator, captured):
            answer = generator.answer('How?', k=2, target='2201', max_tokens=99)
        assert captured is client
        assert answer.text == client.text and answer.sources == ['entry.md']
        assert base.calls[-1]['where'] == {'target': '2201'}
        request = client.requests[0]
        assert request['system'] == SYSTEM_PROMPT
        assert request['model'] == 'workshop-captured-response' and request['max_tokens'] == 99
        assert request['messages'] == [{'role': 'user', 'content':
            f'Excerpts:\n\n{format_context([hit, hit])}\n\n---\n\nQuestion: How?'}]
        with teaching_generator(CapturingRetriever([]), lesson.cfg) as (generator, empty_client):
            assert generator.answer('missing').hits == []
            assert empty_client.requests == []
        import anthropic
        with pytest.raises(OfflineViolation):
            anthropic.Anthropic()


def test_guards_reject_imports_models_network_and_launchers():
    with workshop() as lesson:
        import anthropic
        import dotenv
        from rag_cake3.embedder import LocalEmbedder, VoyageEmbedder
        from rag_cake3.reranker import CrossEncoderReranker
        assert dotenv.find_dotenv() == '' and dotenv.load_dotenv() is False
        for operation in (
            lambda: importlib.import_module('sentence_transformers'),
            lambda: __import__('torch_npu'),
            lambda: importlib.import_module('chromadb'),
            lambda: LocalEmbedder('not-a-real-model'),
            lambda: VoyageEmbedder(),
            lambda: CrossEncoderReranker().score('q', ['body']),
            lambda: anthropic.Anthropic(),
            lambda: subprocess.run([sys.executable, '-c', 'raise SystemExit(0)']),
            lambda: subprocess.Popen(['bash', str(REPO_ROOT / 'denied-example.sh')]),
            lambda: os.system('true'),
            lambda: socket.getaddrinfo('example.com', 443),
        ):
            with pytest.raises(OfflineViolation):
                operation()
        with socket.socket() as connection:
            with pytest.raises(OfflineViolation):
                connection.connect(('127.0.0.1', 80))
            with pytest.raises(OfflineViolation):
                connection.connect_ex(('192.0.2.1', 443))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram:
            with pytest.raises(OfflineViolation):
                datagram.sendto(b'blocked before transmission', ('127.0.0.1', 80))
        # Port policy is inspected without making a successful network call.
        guard = OfflineGuard(REPO_ROOT, lesson.root, kernel_ports=[56789])
        guard._address(('127.0.0.1', 56789))
        with pytest.raises(OfflineViolation):
            guard._address(('127.0.0.1', 80))
        with pytest.raises(OfflineViolation):
            guard._address(('192.0.2.1', 56789))


def test_config_is_scoped_and_safe(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test-only-sentinel')
    original_environment = dict(os.environ)
    with workshop() as lesson:
        from rag_cake3.config import Config, config
        assert 'ANTHROPIC_API_KEY' not in os.environ
        assert os.environ['CAKE3_ROOT'] == str(lesson.cfg.cake3_root)
        assert not config.enable_rerank and not config.enable_routing and not config.enable_optimization
        default = Config()
        assert default.cake3_root.is_relative_to(lesson.root)
        assert default.chroma_path.is_relative_to(lesson.root)
        assert default.vector_backend == 'numpy' and default.embedding_model == TEACHING_MODEL
        with pytest.raises(OfflineViolation):
            Config(cake3_root=REPO_ROOT)
        with pytest.raises(OfflineViolation):
            Config(chroma_path=REPO_ROOT / 'chroma_db')
        with pytest.raises(OfflineViolation):
            Config(vector_backend='chroma')
    assert dict(os.environ) == original_environment


@pytest.mark.parametrize('preloaded', [False, True])
@pytest.mark.parametrize('exceptional', [False, True])
def test_production_import_defaults_restored_in_fresh_process(tmp_path, preloaded, exceptional):
    # Fresh interpreters expose both dataclass-default and module-constant leaks.
    # Exercise fresh/preloaded imports and normal/exceptional cleanup separately.
    script = r'''
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

repo = Path(sys.argv[1])
base = Path(sys.argv[2])
preloaded = sys.argv[3] == 'True'
exceptional = sys.argv[4] == 'True'
sys.path.insert(0, str(repo))
from workshops.helpers import (
    TEACHING_MODEL, assert_preserved, snapshot_tree, workshop,
)
assert 'rag_cake3.config' not in sys.modules
assert 'rag_cake3.embedder' not in sys.modules
original_module = None
if preloaded:
    # Establish a caller-owned class and singleton before entering the guard.
    # Suppress dotenv here too: this regression must never read environment files.
    from unittest.mock import patch
    import dotenv
    with patch.object(dotenv, 'load_dotenv', return_value=False):
        sys.path.insert(0, str(repo / 'src'))
        try:
            original_module = importlib.import_module('rag_cake3.config')
            original_embedder = importlib.import_module('rag_cake3.embedder')
        finally:
            sys.path.pop(0)
    original_class = original_module.Config
    original_singleton = original_module.config
    original_values = vars(original_singleton).copy()
    original_init = original_class.__init__
    original_embedder_defaults = (original_embedder.DEVICE, original_embedder._BLAS_THREAD_CAP)
    original_embedder_class = original_embedder.LocalEmbedder

before = snapshot_tree()
caller_environment = dict(os.environ)
caller_path = sys.path
try:
    with workshop(base=base) as lesson:
        module = importlib.import_module('rag_cake3.config')
        retained_class = module.Config
        retained_singleton = module.config
        runtime = lesson.root
        assert 'ANTHROPIC_API_KEY' not in os.environ
        assert retained_class().embedding_model == TEACHING_MODEL
        assert retained_singleton.embedding_model == TEACHING_MODEL
        assert retained_singleton.cake3_root.is_relative_to(runtime)
        values = lesson.build()
        embedder_module = importlib.import_module('rag_cake3.embedder')
        assert embedder_module.DEVICE == 'caller-device-sentinel'
        assert embedder_module._BLAS_THREAD_CAP == '3'
        # Teaching environment values remain scoped even though the production
        # module captures caller defaults. Real model imports are still blocked.
        assert os.environ['EMBEDDING_DEVICE'] == 'cpu'
        assert os.environ['BLAS_THREAD_CAP'] == '1'
        from rag_cake3.numpy_store import NumpyStore
        assert NumpyStore.__init__.__defaults__[0] is retained_singleton
        assert values['store'].count > 0
        assert values['store'].path.is_relative_to(runtime)
        if exceptional:
            raise RuntimeError('expected cleanup transition')
except RuntimeError as error:
    assert exceptional and str(error) == 'expected cleanup transition'
else:
    assert not exceptional

assert not runtime.exists()
assert dict(os.environ) == caller_environment
assert sys.path is caller_path
assert module.Config is retained_class
assert module.config is retained_singleton
# Cached production aliases and default arguments must see restored values.
assert NumpyStore.__init__.__defaults__[0] is retained_singleton
restored = retained_class()
for instance in (restored, retained_singleton):
    assert instance.cake3_root == Path(os.environ['CAKE3_ROOT'])
    assert instance.chroma_path == Path.cwd() / '.rag-cake3' / 'chroma_db'
    assert instance.vector_backend == 'numpy'
    assert instance.embedding_model == 'caller-embedding-sentinel'
    assert instance.reranker_model == 'caller-reranker-sentinel'
    assert instance.generation_model == 'claude-opus-4-6'
    assert instance.enable_rerank is True
    assert instance.enable_routing is True
    assert instance.enable_optimization is True
    assert instance.optimization_reserve == 7
    assert not instance.cake3_root.is_relative_to(runtime)
assert vars(restored) == vars(retained_singleton)
# Inspect both dataclass metadata and the generated constructor's behavior.
assert retained_class.__dataclass_fields__['embedding_model'].default == 'caller-embedding-sentinel'
assert retained_class.__dataclass_fields__['enable_rerank'].default is True
if preloaded:
    assert module is original_module
    assert retained_class is original_class
    assert retained_singleton is original_singleton
    assert retained_class.__init__ is original_init
    assert vars(retained_singleton) == original_values
    assert embedder_module is original_embedder
    assert embedder_module.LocalEmbedder is original_embedder_class
    assert (embedder_module.DEVICE, embedder_module._BLAS_THREAD_CAP) == original_embedder_defaults
assert embedder_module.DEVICE == 'caller-device-sentinel'
assert embedder_module._BLAS_THREAD_CAP == '3'
# Exercise the actual constructor after cleanup without importing a real model.
# This double verifies device forwarding only, not model loading or quality.
model_calls = []
class ModelDouble:
    def __init__(self, name, *, device):
        model_calls.append((name, device))
    def get_sentence_embedding_dimension(self):
        return 3

with patch.dict(sys.modules, {
    'sentence_transformers': SimpleNamespace(SentenceTransformer=ModelDouble),
}):
    implicit = embedder_module.LocalEmbedder('workshop-constructor-probe', device=None)
    explicit = embedder_module.LocalEmbedder('workshop-constructor-probe', device='explicit-device')
assert model_calls == [
    ('workshop-constructor-probe', 'caller-device-sentinel'),
    ('workshop-constructor-probe', 'explicit-device'),
]
assert implicit.dimension == explicit.dimension == 3
assert dict(os.environ) == caller_environment
assert_preserved(before)
'''
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    environment.update({
        'PYTHONDONTWRITEBYTECODE': '1',
        'CAKE3_ROOT': str(tmp_path / 'caller-corpus'),
        'VECTOR_BACKEND': 'numpy',
        'EMBEDDING_MODEL': 'caller-embedding-sentinel',
        'RERANKER_MODEL': 'caller-reranker-sentinel',
        'ENABLE_RERANK': '1', 'ENABLE_ROUTING': '1',
        'ENABLE_OPTIMIZATION': '1', 'OPTIMIZATION_RESERVE': '7',
        'ANTHROPIC_API_KEY': 'test-only-sentinel',
        'TMPDIR': str(tmp_path),
        'XDG_CACHE_HOME': str(tmp_path / 'cache'),
        'JUPYTER_RUNTIME_DIR': str(tmp_path / 'jupyter'),
        'IPYTHONDIR': str(tmp_path / 'ipython'),
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1', 'BLAS_THREAD_CAP': '3',
        'EMBEDDING_DEVICE': 'caller-device-sentinel',
    })
    result = subprocess.run(
        [sys.executable, '-B', '-c', script, str(REPO_ROOT), str(tmp_path),
         str(preloaded), str(exceptional)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_whole_candidate_preserved_on_success_and_failure():
    before = snapshot_tree()
    with workshop() as lesson:
        lesson.build()
        with pytest.raises(OfflineViolation):
            (REPO_ROOT / 'workshops' / 'forbidden-runtime-output.txt').write_text('must never be written')
        with pytest.raises(OfflineViolation):
            (REPO_ROOT / 'forbidden-directory').mkdir()
    assert_preserved(before)
    with pytest.raises(RuntimeError, match='teaching failure'):
        with workshop() as lesson:
            runtime = lesson.root
            lesson.build()
            raise RuntimeError('teaching failure')
    assert not runtime.exists()
    assert_preserved(before)


def test_preservation_detector_includes_untracked_files_and_directories(tmp_path):
    candidate = tmp_path / 'fake-candidate'
    candidate.mkdir()
    original = snapshot_tree(candidate)
    (candidate / 'unexpected-empty-directory').mkdir()
    with pytest.raises(AssertionError, match='preservation failed'):
        assert_preserved(original, candidate)
    (candidate / 'unexpected.txt').write_text('untracked')
    with pytest.raises(AssertionError, match='unexpected.txt'):
        assert_preserved(original, candidate)


def test_source_and_checkpoint_contracts(capsys):
    with workshop():
        from rag_cake3.chunker import measure
        text = show_source(measure)
        assert 'src/rag_cake3/chunker.py:' in text and 'def measure' in text
        assert 'from dataclasses import dataclass' in source_excerpt('src/rag_cake3/retrieval.py', 1, 8)
        with pytest.raises(ValueError):
            source_excerpt('src/rag_cake3/chunker.py', 1, 100)
        checkpoint('foundation-reference', measure('one 二三') == 3, {'units': 3})
        line = capsys.readouterr().out.strip()
        assert json.loads(line.removeprefix('WORKSHOP_CHECKPOINT ')) == {
            'id': 'foundation-reference', 'ok': True, 'details': {'units': 3}}
        with pytest.raises(AssertionError, match='Reference checkpoint failed'):
            checkpoint('must-not-pass', False)
        assert capsys.readouterr().out == ''
