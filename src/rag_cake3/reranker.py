"""Reorder a wide candidate set with a cross-encoder.

Retrieve fanout * k candidates, score query/document pairs, then return k.
Reranking cannot recover a relevant document absent from the candidate set."""

from dataclasses import dataclass, field
from typing import Any, Sequence

from .config import Config, config
from .retrieval import Hit, Retriever

DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"


def _rerank_text(hit: Hit) -> str:
    """The same representation that was embedded, not the bare chunk body."""
    trail = hit.heading_trail
    header = f"{hit.rel_path}\n{trail}\n\n" if trail else f"{hit.rel_path}\n\n"
    return header + hit.text


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        batch_size: int = 16,
        device: str | None = None,
    ):
        self.name = model_name
        self.batch_size = batch_size
        self._device = device
        self._loaded = None

    @property
    def _model(self):
        """Loaded on first use, not at construction.

        The weights are about 2.3 GB and take ~30 seconds to load on CPU.
        Building the retrieval stack should not pay that, so a caller can
        compose a pipeline, inspect it, or never issue a query, for free.
        """
        if self._loaded is None:
            from sentence_transformers import CrossEncoder

            from .embedder import DEVICE

            self._loaded = CrossEncoder(self.name, device=self._device or DEVICE)
        return self._loaded

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        scores = self._model.predict(
            [(query, doc) for doc in documents],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


@dataclass
class RerankingRetriever:
    """Wraps any retriever: fetch `fanout * k`, reorder, return `k`."""

    base: Retriever
    reranker: CrossEncoderReranker
    fanout: int = 4
    cfg: Config = field(default_factory=lambda: config)

    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        k = k or self.cfg.top_k
        candidates = self.base.query(text, k=k * self.fanout, where=where)
        if not candidates:
            return []

        scores = self.reranker.score(text, [_rerank_text(c) for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])[:k]

        top = scores[order[0]]
        bottom = scores[order[-1]] if len(order) > 1 else top
        span = (top - bottom) or 1.0

        return [
            Hit(
                text=candidates[i].text,
                metadata=candidates[i].metadata,
                # Cross-encoder scores are unbounded logits, so they are mapped
                # onto the 0-1 scale the other retrievers report. This is a
                # ranking aid within one result set, not a probability, and not
                # comparable across queries.
                distance=1.0 - (scores[i] - bottom) / span,
            )
            for i in order
        ]
