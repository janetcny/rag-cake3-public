"""Shared retrieval result type and the interface retrievers implement."""

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Hit:
    text: str
    metadata: dict[str, Any]
    distance: float

    @property
    def rel_path(self) -> str:
        return str(self.metadata.get("rel_path", ""))

    @property
    def heading_trail(self) -> str:
        return str(self.metadata.get("heading_trail", ""))

    @property
    def similarity(self) -> float:
        """Distance reported as similarity, for readability in output."""
        return 1.0 - self.distance


@runtime_checkable
class Retriever(Protocol):
    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]: ...


def open_store(embedder, cfg):
    """Open the vector store named by `cfg.vector_backend`."""
    if cfg.vector_backend == "chroma":
        from .store import Store

        return Store(embedder, cfg)
    from .numpy_store import NumpyStore

    return NumpyStore(embedder, cfg)


def build_store(chunks, embedder, cfg):
    if cfg.vector_backend == "chroma":
        from .store import build_index

        return build_index(chunks, embedder, cfg)
    from .numpy_store import build_index

    return build_index(chunks, embedder, cfg)
