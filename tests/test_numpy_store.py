import hashlib

import pytest

from rag_cake3.chunker import Chunk
from rag_cake3.config import Config
from rag_cake3.numpy_store import NumpyStore, build_index


class StubEmbedder:
    """Deterministic unit vectors, so cosine scores are reproducible."""

    def __init__(self, name="stub", dimension=8):
        self.name = name
        self.dimension = dimension

    def _vec(self, text):
        h = hashlib.sha256(text.encode()).digest()
        raw = [h[i] / 255.0 for i in range(self.dimension)]
        norm = sum(x * x for x in raw) ** 0.5 or 1.0
        return [x / norm for x in raw]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_chunk(index, target="2201", text=None):
    return Chunk(
        text=text or f"chunk {index}",
        rel_path=f"handbook/2201/vector/op{index}.md",
        heading_trail=("Entry", "§1"),
        target=target,
        section="handbook",
        paradigm="vector",
        kind="entry",
        evidence_floor="UN",
        index=index,
    )


@pytest.fixture
def cfg(tmp_path):
    return Config(chroma_path=tmp_path / "chroma")


def test_index_round_trip(cfg):
    store = build_index([make_chunk(i) for i in range(5)], StubEmbedder(), cfg)
    assert store.count == 5
    assert len(store.query("chunk 2", k=3)) == 3


def test_identical_text_scores_as_nearest(cfg):
    chunks = [make_chunk(i, text=f"text number {i}") for i in range(6)]
    store = build_index(chunks, StubEmbedder(), cfg)
    hit = store.query(chunks[3].embedding_text(), k=1)[0]
    assert hit.rel_path == chunks[3].rel_path
    assert hit.similarity == pytest.approx(1.0, abs=1e-5)


def test_index_persists_across_instances(cfg):
    build_index([make_chunk(i) for i in range(4)], StubEmbedder(), cfg)
    assert NumpyStore(StubEmbedder(), cfg).count == 4


def test_reopening_with_a_different_model_is_refused(cfg):
    build_index([make_chunk(0)], StubEmbedder(name="model-a"), cfg)
    with pytest.raises(ValueError, match="own vector space"):
        NumpyStore(StubEmbedder(name="model-b"), cfg)


def test_metadata_filter_restricts_results(cfg):
    chunks = [make_chunk(0), make_chunk(1, target="common")]
    store = build_index(chunks, StubEmbedder(), cfg)

    hits = store.query("anything", k=5, where={"target": "common"})
    assert len(hits) == 1
    assert hits[0].metadata["target"] == "common"


def test_filter_matching_nothing_returns_empty(cfg):
    store = build_index([make_chunk(0)], StubEmbedder(), cfg)
    assert store.query("anything", k=5, where={"target": "9999"}) == []


def test_query_on_empty_index_returns_empty(cfg):
    assert NumpyStore(StubEmbedder(), cfg).query("anything") == []
