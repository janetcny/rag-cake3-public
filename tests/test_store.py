import hashlib

import pytest

pytest.importorskip("chromadb", reason="vector store not installed")

from rag_cake3.chunker import Chunk  # noqa: E402
from rag_cake3.config import Config  # noqa: E402
from rag_cake3.store import Store, _metadata, build_index  # noqa: E402


class StubEmbedder:
    """Deterministic hash-based vectors: no model, no network, stable ordering."""

    def __init__(self, name="stub", dimension=16):
        self.name = name
        self.dimension = dimension

    def _vec(self, text):
        h = hashlib.sha256(text.encode()).digest()
        raw = [h[i % len(h)] / 255.0 for i in range(self.dimension)]
        norm = sum(x * x for x in raw) ** 0.5 or 1.0
        return [x / norm for x in raw]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_chunk(index=0, paradigm="vector", evidence_floor="UN", text="content here"):
    return Chunk(
        text=text,
        rel_path=f"handbook/2201/vector/op{index}.md",
        heading_trail=("Entry", "§1 · CONTRACT"),
        target="2201",
        section="handbook",
        paradigm=paradigm,
        kind="entry",
        evidence_floor=evidence_floor,
        index=index,
    )


def test_absent_metadata_fields_are_omitted_not_nulled():
    """Chroma rejects None, and a placeholder would match filters falsely."""
    meta = _metadata(make_chunk(paradigm=None, evidence_floor=None))
    assert "paradigm" not in meta
    assert "evidence_floor" not in meta
    assert meta["target"] == "2201"


def test_metadata_flattens_heading_trail_to_a_string():
    meta = _metadata(make_chunk())
    assert isinstance(meta["heading_trail"], str)
    assert "§1 · CONTRACT" in meta["heading_trail"]
    assert meta["depth"] == 2


@pytest.fixture
def cfg(tmp_path):
    return Config(chroma_path=tmp_path / "chroma", collection_name="test")


def test_index_round_trip(cfg):
    chunks = [make_chunk(i, text=f"chunk number {i}") for i in range(5)]
    store = build_index(chunks, StubEmbedder(), cfg)
    assert store.count == 5

    hits = store.query("chunk number 3", k=5)
    assert len(hits) == 5
    assert all(h.rel_path.startswith("handbook/2201") for h in hits)


def test_metadata_filter_restricts_results(cfg):
    chunks = [make_chunk(0), make_chunk(1)]
    object.__setattr__(chunks[1], "target", "common")
    store = build_index(chunks, StubEmbedder(), cfg)

    hits = store.query("anything", k=5, where={"target": "common"})
    assert len(hits) == 1
    assert hits[0].metadata["target"] == "common"


def test_querying_with_a_different_model_is_refused(cfg):
    build_index([make_chunk()], StubEmbedder(name="model-a"), cfg)
    with pytest.raises(ValueError, match="built with"):
        Store(StubEmbedder(name="model-b"), cfg)


def test_similarity_is_reported_as_one_minus_distance(cfg):
    store = build_index([make_chunk(0, text="exact text")], StubEmbedder(), cfg)
    hit = store.query("exact text", k=1)[0]
    assert hit.similarity == pytest.approx(1.0 - hit.distance)
