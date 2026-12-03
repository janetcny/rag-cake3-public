"""Persist chunk embeddings in ChromaDB and query them."""

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import chromadb

from .chunker import Chunk
from .config import Config, config
from .embedder import Embedder
from .retrieval import Hit

# Chroma stores scalars only: no None, no lists. A field that is absent is left
# out rather than written as a placeholder, so a filter on it matches only
# entries that genuinely carry it.
_ABSENT = object()


def _metadata(chunk: Chunk) -> dict[str, Any]:
    fields = {
        "rel_path": chunk.rel_path,
        "target": chunk.target,
        "section": chunk.section,
        "kind": chunk.kind,
        "paradigm": chunk.paradigm or _ABSENT,
        "evidence_floor": chunk.evidence_floor or _ABSENT,
        "heading_trail": " › ".join(chunk.heading_trail),
        "depth": len(chunk.heading_trail),
        # Must match numpy_store._metadata. When these were missing here, every
        # routed query against the Chroma backend read an empty key string and
        # returned zero results — no error, no warning, just nothing.
        "selection_keys": _delimited(chunk.selection_keys),
        "not_for": _delimited(chunk.not_for),
    }
    return {k: v for k, v in fields.items() if v is not _ABSENT}


def _delimited(keys: tuple[str, ...]) -> str:
    """Pipe-delimited so a substring test is an exact membership test:
    "|compute.matmul|" cannot match "|compute.matmul-strided|"."""
    return "|" + "|".join(keys) + "|" if keys else ""


class Store:
    def __init__(self, embedder: Embedder, cfg: Config = config):
        self.embedder = embedder
        self.cfg = cfg
        self._client = chromadb.PersistentClient(path=str(cfg.chroma_path))
        self._collection = self._client.get_or_create_collection(
            name=cfg.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": embedder.name},
        )
        self._check_model()

    def _check_model(self) -> None:
        """An index built by one model cannot be queried by another.

        Each model defines its own vector space, so mixing them yields distances
        that look valid and mean nothing.
        """
        built_with = (self._collection.metadata or {}).get("embedding_model")
        if built_with and built_with != self.embedder.name:
            raise ValueError(
                f"Collection '{self.cfg.collection_name}' was built with "
                f"'{built_with}' but '{self.embedder.name}' is loaded. "
                f"Delete {self.cfg.chroma_path} and reindex, or load the "
                f"original model."
            )

    @property
    def count(self) -> int:
        return self._collection.count()

    def add(self, chunks: Sequence[Chunk], batch_size: int = 256) -> int:
        added = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vectors = self.embedder.embed_documents(
                [c.embedding_text() for c in batch]
            )
            self._collection.add(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=vectors,
                metadatas=[_metadata(c) for c in batch],
            )
            added += len(batch)
        return added

    def query(
        self,
        text: str,
        k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[Hit]:
        result = self._collection.query(
            query_embeddings=[self.embedder.embed_query(text)],
            n_results=k or self.cfg.top_k,
            where=where,
        )
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]
        return [Hit(d, m, dist) for d, m, dist in zip(docs, metas, dists)]

    def reset(self) -> None:
        self._client.delete_collection(self.cfg.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.cfg.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.embedder.name},
        )


def build_index(
    chunks: Iterable[Chunk], embedder: Embedder, cfg: Config = config
) -> Store:
    store = Store(embedder, cfg)
    store.reset()
    store.add(list(chunks))
    return store
