"""Reserve supplementary retrieval slots for performance guidance.

A fixed bilingual query offers a second retrieval intent. It must not replace
an empty primary result or erase declared coverage gaps. Evaluate this optional
heuristic on a corpus with relevant guidance before enabling it."""

from dataclasses import dataclass, field
from typing import Any

from .retrieval import Hit, Retriever

OPTIMIZATION_QUERY = (
    "性能优化：这个 kernel 慢在哪，成本模型与发射模型，流水并行与搬运开销，"
    "资源与成本预算，该交给哪个硬件单元。"
    "performance cost model, pipeline overlap, resource budget, issue model, "
    "which hardware unit should do this work"
)


def _identity(hit: Hit) -> tuple[str, str]:
    """Same identity `decompose.fuse` uses, so the two agree on duplicates."""
    return (hit.rel_path, hit.text[:80])


@dataclass
class OptimizationResult:
    """What the two queries returned, kept separate so callers can report it."""

    primary: list[Hit] = field(default_factory=list)
    optimization: list[Hit] = field(default_factory=list)

    @property
    def merged(self) -> list[Hit]:
        return self.primary + self.optimization

    @property
    def found_optimization(self) -> bool:
        return bool(self.optimization)

    @property
    def paths(self) -> list[str]:
        return [h.rel_path for h in self.optimization]


@dataclass
class OptimizationRetriever:
    """Reserve supplementary guidance within the same k-result budget.

    A dedicated second query explores an intent that the primary question may
    not express. Its usefulness depends on the corpus and needs evaluation.
    """

    base: Retriever
    reserve: int = 2
    query_text: str = OPTIMIZATION_QUERY
    opt_base: Retriever | None = None
    per_document_cap: int = 1
    # Ask for more than the reserve, because hits already returned by the
    # primary query are dropped rather than counted.
    fanout: int = 4

    def optimization_hits(
        self,
        limit: int,
        exclude: list[Hit] | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[Hit]:
        """The reserved hits alone, given a result set already in hand."""
        if limit <= 0:
            return []

        seen = {_identity(h) for h in (exclude or [])}
        per_doc: dict[str, int] = {}
        chosen: list[Hit] = []
        source = self.opt_base or self.base
        for hit in source.query(
            self.query_text, k=limit * self.fanout, where=where
        ):
            if len(chosen) >= limit:
                break
            if _identity(hit) in seen:
                continue
            if per_doc.get(hit.rel_path, 0) >= self.per_document_cap:
                continue
            seen.add(_identity(hit))
            per_doc[hit.rel_path] = per_doc.get(hit.rel_path, 0) + 1
            chosen.append(hit)
        return chosen

    def retrieve(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> OptimizationResult:
        """Both result sets, kept apart. Use this when you want the ledger."""
        k = k or 5
        if self.reserve <= 0 or k <= 1:
            return OptimizationResult(list(self.base.query(text, k=k, where=where)))

        reserve = min(self.reserve, k - 1)
        primary = list(self.base.query(text, k=k - reserve, where=where))

        if not primary:
            return OptimizationResult([], [])

        chosen = self.optimization_hits(reserve, exclude=primary, where=where)

        # Hand back any slot the optimization query could not fill, rather than
        # returning a short list. A corpus with no cost layer then behaves
        # exactly as it did before this wrapper existed.
        shortfall = reserve - len(chosen)
        if shortfall:
            primary = list(self.base.query(text, k=k - len(chosen), where=where))

        return OptimizationResult(primary, chosen)

    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """Retriever-protocol entry point. Use `retrieve` for the ledger."""
        return self.retrieve(text, k=k, where=where).merged

    def _plan_and_retrieve(self, question: str, where=None):
        """The wrapped base's plan, with the reserve added to its hits."""
        plan = self.base.plan_and_retrieve(question, where=where)
        if self.reserve > 0 and plan.fused:
            plan.fused = list(plan.fused) + self.optimization_hits(
                self.reserve, exclude=plan.fused, where=where
            )
        return plan

    def __getattr__(self, name: str) -> Any:
        """Forward the rest of the wrapped retriever's surface.

        A decorator that silently drops a capability is exactly how the
        abstention regression happened, so anything this class does not define
        reaches the base instead of disappearing.

        `plan_and_retrieve` is forwarded through `_plan_and_retrieve` only when
        the base actually has it. Defining it unconditionally would make
        `hasattr(retriever, "plan_and_retrieve")` true for a plain retriever
        too, sending callers that branch on it down a path the base cannot
        serve.
        """
        if name.startswith("_") or name == "base":
            raise AttributeError(name)
        if name == "plan_and_retrieve":
            if not hasattr(self.base, "plan_and_retrieve"):
                raise AttributeError(name)
            return self._plan_and_retrieve
        return getattr(self.base, name)
