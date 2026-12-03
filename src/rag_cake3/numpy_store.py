"""Exact cosine search over NumPy vectors, persisted as a single .npz file.

Exact search is a transparent reference for small corpora. Memory grows with
chunk count times embedding dimension, and each query scans the matrix.
Interchangeable with store.Store through the Retriever protocol."""

import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .chunker import Chunk
from .config import Config, config
from .embedder import Embedder
from .retrieval import Hit


def _metadata(chunk: Chunk) -> dict[str, Any]:
    return {
        "rel_path": chunk.rel_path,
        "target": chunk.target,
        "section": chunk.section,
        "kind": chunk.kind,
        "paradigm": chunk.paradigm or "",
        "evidence_floor": chunk.evidence_floor or "unstated",
        "heading_trail": " › ".join(chunk.heading_trail),
        # Pipe-delimited so a substring test is an exact membership test:
        # "|compute.matmul|" cannot match "|compute.matmul-strided|".
        "selection_keys": _delimited(chunk.selection_keys),
        "not_for": _delimited(chunk.not_for),
    }


def _delimited(keys: tuple[str, ...]) -> str:
    return "|" + "|".join(keys) + "|" if keys else ""


class NumpyStore:
    def __init__(self, embedder: Embedder, cfg: Config = config):
        self.embedder = embedder
        self.cfg = cfg
        self.path = Path(cfg.chroma_path).with_name("vectors.npz")
        self._vectors: np.ndarray = np.zeros((0, embedder.dimension), dtype=np.float32)
        self._texts: list[str] = []
        self._metas: list[dict[str, Any]] = []
        self._load()

    @property
    def count(self) -> int:
        return len(self._texts)

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = np.load(self.path, allow_pickle=False)
        built_with = str(data["model"][0])
        if built_with != self.embedder.name:
            raise ValueError(
                f"Index at {self.path} was built with '{built_with}' but "
                f"'{self.embedder.name}' is loaded. Each model defines its own "
                f"vector space; delete the file and reindex."
            )
        self._vectors = data["vectors"]
        self._texts = json.loads(str(data["texts"][0]))
        self._metas = json.loads(str(data["metas"][0]))

    def save(self) -> None:
        """Write to a temporary file and rename over the target.

        Rename is atomic within a filesystem, so a crash leaves the previous
        index intact instead of a truncated one. Building this index takes
        about an hour of CPU, and it is the only copy.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".tmp{os.getpid()}")
        try:
            np.savez_compressed(
                tmp,
                vectors=self._vectors,
                texts=np.array([json.dumps(self._texts)]),
                metas=np.array([json.dumps(self._metas)]),
                model=np.array([self.embedder.name]),
            )
            # numpy appends .npz when the name lacks it.
            written = tmp if tmp.exists() else tmp.with_suffix(tmp.suffix + ".npz")
            os.replace(written, self.path)
        finally:
            for leftover in (tmp, tmp.with_suffix(tmp.suffix + ".npz")):
                if leftover.exists():
                    leftover.unlink()

    def add(self, chunks: Sequence[Chunk]) -> int:
        """Embed every chunk in one call.

        Slicing this into groups here was costly: the embedding library sorts by
        length within a call to minimise padding, so feeding it 32 at a time let
        one long chunk pad its whole group. Passing everything at once lets it
        sort across the corpus, where chunk lengths span 50 to 3,900 units.
        """
        if not chunks:
            return 0

        vectors = self.embedder.embed_documents([c.embedding_text() for c in chunks])
        self._texts.extend(c.text for c in chunks)
        self._metas.extend(_metadata(c) for c in chunks)

        new = np.asarray(vectors, dtype=np.float32)
        self._vectors = np.vstack([self._vectors, new]) if len(self._vectors) else new
        return len(chunks)

    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        if not self.count:
            return []
        k = k or self.cfg.top_k

        q = np.asarray(self.embedder.embed_query(text), dtype=np.float32)
        # Vectors are normalised at embedding time, so the dot product is cosine.
        scores = self._vectors @ q

        eligible = np.arange(len(scores))
        if where:
            mask = np.array(
                [
                    all(self._metas[i].get(key) == val for key, val in where.items())
                    for i in eligible
                ]
            )
            eligible = eligible[mask]
            if not len(eligible):
                return []

        ranked = eligible[np.argsort(-scores[eligible])[:k]]
        return [
            Hit(self._texts[i], self._metas[i], float(1.0 - scores[i])) for i in ranked
        ]

    def reset(self) -> None:
        self._vectors = np.zeros((0, self.embedder.dimension), dtype=np.float32)
        self._texts, self._metas = [], []


def build_index(
    chunks: Iterable[Chunk], embedder: Embedder, cfg: Config = config
) -> NumpyStore:
    store = NumpyStore(embedder, cfg)
    store.reset()
    store.add(list(chunks))
    store.save()
    return store
