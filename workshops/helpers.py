"""Small fixtures and observation tools; production code owns the RAG stages.

No production module is imported at module scope. Enter workshop() first.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from workshops.offline import OfflineGuard

REPO_ROOT = Path(__file__).resolve().parents[1]
TEACHING_MODEL = 'workshop-toy-lexical-v1'

# Small enough to inspect completely. These are teaching documents, not copied
# cake3 guidance or claims about real hardware. HEAD is body text, unlike the
# YAML frontmatter delimited by --- at the beginning of an entry.
CORPUS = {
    'README.md': '# Teaching book\n\nRead target-specific evidence before using a recipe.\n',
    'api/2201/vector/exp.md': '''---
evidence_floor: UN
support: teaching-only
targets: ["2201", "other"]
---
# Exponential 指数

```yaml
selection_keys: [compute.exp]
not_for: [compute.matmul]
```

## Inputs
The exp example accepts a vector input. This is fixture prose, not hardware guidance.

## Formula
Compute exp on each input value.

```python
# This heading is inside a fence and must not split a chunk.
## not a section
result = "exp(input)"
```
''',
    'api/2201/vector/add.md': '''---
evidence_floor: UN
---
# Addition 加法

```yaml
selection_keys: compute.add
not_for: [compute.exp]
```

## Inputs
The add example accepts two vector inputs.

## Formula
Add the input values to produce an output vector.
''',
    'cookbook/common/normalization.md': '''# Normalization

```yaml
selection_keys: [compute.reduce, compute.div]
```

## Steps
Reduce a vector to a sum, then divide each input by that sum.
The words scale and float32 are incidental vocabulary in this fixture.

## Limits
This teaching page does not implement matrix multiplication or unsupported devices.
''',
    'databook/common/cost.md': '''# Cost and performance

## Memory
Memory traffic and buffering can limit performance. This is teaching prose.

## Schedule
Pipelining and tiling trade storage for overlap.
''',
    'api/9999/vector/exp.md': '# Out of scope\n\nDirectory target wins over claims.\n',
    '_meta/notes.md': '# Excluded bookkeeping\n',
    'empty.md': '   \n',
}


def _external_base(base=None):
    selected = Path(base or os.environ.get('WORKSHOP_RUNTIME_ROOT') or tempfile.gettempdir()).resolve()
    if selected.is_relative_to(REPO_ROOT):
        raise ValueError('Runtime base must be outside the candidate')
    selected.mkdir(parents=True, exist_ok=True)
    return selected


def write_corpus(root):
    """Write the complete fixture book under an explicitly external root."""
    root = Path(root).resolve()
    if root.is_relative_to(REPO_ROOT):
        raise ValueError('Fixture corpus must be outside the candidate')
    for relative, text in CORPUS.items():
        path = root / 'book' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
    return root / 'book'


class TeachingEmbedder:
    """Deterministic lexical toy, NOT learned semantic retrieval.

    The last coordinate is a constant fallback, so even unknown text normalizes.
    Query/document methods deliberately share the same representation here.
    """

    name = TEACHING_MODEL
    vocabulary = ('exp', 'add', 'vector', 'input', 'reduce', 'sum', 'divide',
                  'memory', 'performance', 'tiling', 'matmul')
    dimension = len(vocabulary) + 1

    def __init__(self):
        self.document_calls = []
        self.query_calls = []

    def _vector(self, text):
        import numpy as np
        words = re.findall(r'[a-z0-9_]+', text.lower())
        vector = np.array([words.count(word) for word in self.vocabulary] + [1], dtype=float)
        return (vector / np.linalg.norm(vector)).tolist()

    def embed_documents(self, texts):
        texts = list(texts)
        self.document_calls.append(texts.copy())
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        return self._vector(text)


class CapturingReranker:
    """Predetermined scores test ordering and inputs, never learned quality."""

    name = 'workshop-fixed-reranker-v1'

    def __init__(self, scores):
        self.scores = list(scores)
        self.calls = []

    def score(self, query, documents):
        documents = list(documents)
        self.calls.append((query, documents))
        if len(documents) != len(self.scores):
            raise ValueError('Supply exactly one teaching score per candidate')
        return self.scores.copy()


class CapturingRetriever:
    """A deterministic shortlist for inspecting wrapper query arguments."""

    def __init__(self, hits):
        self.hits = list(hits)
        self.calls = []

    def query(self, text, k=None, where=None):
        self.calls.append({'text': text, 'k': k, 'where': None if where is None else dict(where)})
        eligible = [hit for hit in self.hits if not where or all(
            hit.metadata.get(key) == value for key, value in where.items()
        )]
        return eligible if k is None else eligible[:k]


class CapturingClient:
    """Minimal Anthropic-shaped teaching client. Performs no HTTP requests."""

    def __init__(self, text='Teaching response only; no model was called.'):
        self.text = text
        self.requests = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **request):
        # JSON round-trip makes the capture independent of later list edits.
        self.requests.append(json.loads(json.dumps(request)))
        return SimpleNamespace(content=[
            SimpleNamespace(type='text', text=self.text),
            SimpleNamespace(type='tool_use', text='ignored non-text block'),
        ])


@contextmanager
def teaching_generator(retriever, cfg, client=None):
    """Explicit scoped double at construction; answer() remains production code."""
    import anthropic
    from rag_cake3.generator import Generator
    client = client if client is not None else CapturingClient()
    with patch.object(anthropic, 'Anthropic', return_value=client):
        yield Generator(retriever, cfg), client


@dataclass
class Workshop:
    root: Path
    cfg: object
    embedder: TeachingEmbedder

    def build(self):
        from rag_cake3.loader import load_documents
        from rag_cake3.chunker import chunk_documents
        from rag_cake3.retrieval import build_store
        documents = load_documents(self.cfg)
        chunks = chunk_documents(documents, self.cfg)
        store = build_store(chunks, self.embedder, self.cfg)
        return {'documents': documents, 'chunks': chunks, 'store': store,
                'embedder': self.embedder}


@contextmanager
def workshop(base=None, kernel_ports=()):
    """Fresh fixture/config/index lifetime, independent of every other lesson."""
    with tempfile.TemporaryDirectory(prefix='rag-cake3-lesson-', dir=_external_base(base)) as directory:
        runtime = Path(directory)
        with OfflineGuard(REPO_ROOT, runtime, kernel_ports=kernel_ports):
            from rag_cake3.config import Config
            corpus_root = runtime / 'cake3'
            write_corpus(corpus_root)
            cfg = Config(
                cake3_root=corpus_root, chroma_path=runtime / 'index' / 'chroma',
                vector_backend='numpy', collection_name='workshop-only',
                embedding_model=TEACHING_MODEL, generation_model='workshop-captured-response',
                reranker_model='workshop-fixed-reranker-v1',
                enable_rerank=False, enable_routing=False, enable_optimization=False,
                optimization_reserve=0, max_chunk_tokens=90, min_chunk_tokens=1, top_k=3,
            )
            yield Workshop(runtime, cfg, TeachingEmbedder())


def source_excerpt(relative, start=1, stop=None):
    """Return up to 80 current source lines, with repository path and line numbers."""
    path = (REPO_ROOT / relative).resolve()
    if not path.is_relative_to(REPO_ROOT) or not path.is_file():
        raise ValueError('Source must be a file inside this isolated checkout')
    lines = path.read_text(encoding='utf-8').splitlines()
    stop = min(len(lines), start + 39) if stop is None else stop
    if start < 1 or stop < start or stop > len(lines) or stop - start >= 80:
        raise ValueError('Choose an existing source range of at most 80 lines')
    label = path.relative_to(REPO_ROOT).as_posix()
    return '\n'.join(f'{label}:{i}: {lines[i - 1]}' for i in range(start, stop + 1))


def show_source(obj):
    """Inspect a short actual function/class; use excerpts for larger objects."""
    path = Path(inspect.getsourcefile(obj)).resolve()
    lines, first = inspect.getsourcelines(obj)
    return source_excerpt(path.relative_to(REPO_ROOT), first, first + len(lines) - 1)


def checkpoint(name, condition, details=None):
    """Fail reference invariants loudly; emit an acknowledgement only on success."""
    if not isinstance(name, str) or not name:
        raise ValueError('Checkpoint needs a stable nonempty name')
    if not condition:
        raise AssertionError(f'Reference checkpoint failed: {name}; {details!r}')
    print('WORKSHOP_CHECKPOINT ' + json.dumps({'id': name, 'ok': True, 'details': details}, sort_keys=True))


def snapshot_tree(root=REPO_ROOT):
    """Hash the entire candidate, including untracked files and empty directories."""
    root = Path(root).resolve()
    snapshot = {}
    for path in sorted(root.rglob('*')):
        key = path.relative_to(root).as_posix()
        if path.is_symlink():
            snapshot[key] = 'symlink:' + os.readlink(path)
        elif path.is_dir():
            snapshot[key] = 'directory'
        elif path.is_file():
            snapshot[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            snapshot[key] = 'special'
    return snapshot


def assert_preserved(before, root=REPO_ROOT):
    after = snapshot_tree(root)
    changed = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
    if changed:
        raise AssertionError(f'Candidate preservation failed: {changed}; do not delete unexpected files')
