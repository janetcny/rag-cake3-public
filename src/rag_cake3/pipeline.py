"""Compose one configurable retrieval stack for search, generation and evaluation.

Each optional layer decorates the shared Retriever protocol."""

from dataclasses import dataclass
from typing import Any

from .config import Config, config
from .embedder import Embedder, get_embedder
from .retrieval import Hit, Retriever, open_store


@dataclass
class Pipeline:
    """A built retrieval stack and the parts it was built from.

    Holds the embedder so a caller can reuse it rather than paying the model
    load again.
    """

    retriever: Retriever
    embedder: Embedder
    cfg: Config
    reranking: bool
    routing: bool
    optimizing: bool = False
    # The unreranked store, kept so the optimization reserve can query it
    # directly — the cross-encoder degrades a generic performance query.
    store: Retriever | None = None

    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        return self.retriever.query(text, k=k, where=where)

    @property
    def description(self) -> str:
        stages = ["embeddings"]
        if self.reranking:
            stages.append("rerank")
        if self.routing:
            stages.append("route")
        if self.optimizing:
            stages.append("optimization-reserve")
        return " → ".join(stages)


def build_pipeline(
    cfg: Config = config,
    *,
    rerank: bool | None = None,
    route: bool | None = None,
    optimize: bool | None = None,
    embedder: Embedder | None = None,
) -> Pipeline:
    """Build the retrieval stack.

    `rerank` and `route` default to the configuration, which defaults reranking
    on — it is the configuration the README reports — and routing off, because
    its cue matching is unanchored substring containment and misroutes the
    project's own evaluation set ("expected" matches the cue "exp"). Pass
    route=True to opt in deliberately.

    `optimize` reserves slots for the corpus's cost and performance layer,
    which an operator query cannot reach — it is also off by default, because
    it trims the primary result to pay for the reserve and the recorded
    measurements were taken without it.
    """
    rerank = cfg.enable_rerank if rerank is None else rerank
    route = cfg.enable_routing if route is None else route
    optimize = cfg.enable_optimization if optimize is None else optimize

    embedder = embedder or get_embedder(cfg.embedding_model)
    store: Retriever = open_store(embedder, cfg)
    retriever: Retriever = store

    if rerank:
        from .reranker import CrossEncoderReranker, RerankingRetriever

        retriever = RerankingRetriever(
            base=retriever,
            reranker=CrossEncoderReranker(cfg.reranker_model),
            fanout=cfg.rerank_fanout,
            cfg=cfg,
        )

    if route:
        from .routing import RoutedRetriever

        retriever = RoutedRetriever(retriever, abstain=cfg.routing_abstains)

    # Outermost, so its reserved slots survive reranking and routing rather
    # than being scored against the operator material they are reserved from.
    if optimize:
        from .optimization import OptimizationRetriever

        retriever = OptimizationRetriever(
            retriever, reserve=cfg.optimization_reserve, opt_base=store
        )

    return Pipeline(
        retriever, embedder, cfg,
        reranking=rerank, routing=route, optimizing=optimize, store=store,
    )


def build_retriever(cfg: Config = config, **kwargs: Any) -> Retriever:
    """The retriever alone, for callers that do not need the parts."""
    return build_pipeline(cfg, **kwargs).retriever
