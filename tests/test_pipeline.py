import dataclasses

import pytest

pytest.importorskip("numpy")

from rag_cake3.config import Config  # noqa: E402
from rag_cake3.pipeline import build_pipeline, build_retriever  # noqa: E402
from rag_cake3.retrieval import Retriever  # noqa: E402


class StubEmbedder:
    name = "stub"
    dimension = 8

    def embed_documents(self, texts):
        return [[0.0] * self.dimension for _ in texts]

    def embed_query(self, text):
        return [0.0] * self.dimension


@pytest.fixture
def cfg(tmp_path):
    return Config(chroma_path=tmp_path / "chroma")


def test_reranking_is_on_by_default(cfg):
    """Preserve the retrieval contract and explicit coverage information."""
    pipe = build_pipeline(cfg, embedder=StubEmbedder(), rerank=None, route=None)
    assert pipe.reranking is True


def test_routing_is_off_by_default(cfg):
    """Cues are unanchored substrings and misroute the evaluation set."""
    pipe = build_pipeline(cfg, embedder=StubEmbedder())
    assert pipe.routing is False


def test_each_stage_can_be_turned_off(cfg):
    pipe = build_pipeline(cfg, embedder=StubEmbedder(), rerank=False, route=False)
    assert (pipe.reranking, pipe.routing) == (False, False)
    assert pipe.description == "embeddings"


def test_description_names_the_stack(cfg):
    pipe = build_pipeline(cfg, embedder=StubEmbedder(), rerank=False, route=False)
    assert pipe.description == "embeddings"


def test_config_flags_drive_the_default(cfg):
    off = dataclasses.replace(cfg, enable_rerank=False)
    assert build_pipeline(off, embedder=StubEmbedder()).reranking is False


def test_the_built_object_satisfies_the_retriever_protocol(cfg):
    assert isinstance(build_retriever(cfg, embedder=StubEmbedder(), rerank=False),
                      Retriever)


def test_the_embedder_is_reused_not_rebuilt(cfg):
    """Loading the model costs about 30 seconds, so callers must be able to
    hand one in and get it back."""
    emb = StubEmbedder()
    assert build_pipeline(cfg, embedder=emb, rerank=False).embedder is emb
