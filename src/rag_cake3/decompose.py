"""Split composite questions into steps, retrieve per step, and fuse results.

The plan preserves a coverage ledger so missing steps remain visible."""

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Config, config
from .retrieval import Hit, Retriever
from .routing import classify

# Reciprocal Rank Fusion combines within-list ranks, not incomparable scores.
RRF_K = 60


class Coverage:
    COVERED = "covered"
    NO_ENTRY = "no-entry"      # the key exists but no entry in scope carries it
    NO_MATCH = "no-match"      # entries exist; none survived retrieval
    UNROUTED = "unrouted"      # no key was identified; ran unfiltered


@dataclass(frozen=True)
class Step:
    """One primitive operation the question depends on."""

    id: str
    text: str
    keys: tuple[str, ...] = ()
    required: bool = True


@dataclass
class StepResult:
    step: Step
    hits: list[Hit] = field(default_factory=list)
    coverage: str = Coverage.NO_MATCH

    @property
    def covered(self) -> bool:
        return self.coverage == Coverage.COVERED


@dataclass
class Plan:
    question: str
    results: list[StepResult]
    fused: list[Hit]

    @property
    def gaps(self) -> list[Step]:
        """Required steps nothing was found for."""
        return [r.step for r in self.results if r.step.required and not r.covered]

    @property
    def complete(self) -> bool:
        return not self.gaps

    def ledger(self) -> list[tuple[str, str, int]]:
        return [(r.step.id, r.coverage, len(r.hits)) for r in self.results]


class Planner(Protocol):
    def plan(self, question: str) -> list[Step]: ...


# ── deterministic planner ────────────────────────────────────────────────────

# Phrases that mark a distinct sub-operation inside a composite request. Each
# maps to the routing key its primitive lives under. Deliberately literal and
# auditable: a wrong mapping silently narrows a step to the wrong entries.
FACETS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("matmul", ("matmul", "matrix", "matrices", "矩阵乘", "gemm", "mmad"),
     "compute.matmul"),
    ("quantise", ("quant", "quantize", "quantise", "量化", "int8", "w8a8"),
     "compute.elementwise-binary"),
    ("dequantise", ("dequant", "dequantize", "反量化", "scale", "缩放", "descale"),
     "compute.elementwise-binary"),
    ("cast", ("cast", "convert", "转换", "fp16", "float16", "bf16", "bfloat16"),
     "compute.elementwise-unary"),
    ("reduce", ("reduce", "reduction", "归约", "sum", "mean", "norm", "softmax"),
     "compute.reduction"),
    ("move", ("copy", "搬运", "dma", "load", "store", "transfer", "tiling"),
     "move.bulk-copy"),
    ("activation", ("activation", "激活", "gelu", "relu", "sigmoid", "tanh",
                    "exp", "silu", "swish"),
     "compute.elementwise-unary"),
)


def _fires(terms: tuple[str, ...], text: str) -> list[str]:
    hit = []
    for t in terms:
        if re.search(r"[一-鿿]", t):
            if t in text:
                hit.append(t)
        elif re.search(rf"\b{re.escape(t)}\b", text):
            hit.append(t)
    return hit


@dataclass
class FacetPlanner:
    """Split by recognised facets, with no cap on how many fire.

    This is the degraded planner the design calls for when no model is
    available to plan with, and it is what runs today — there is no API key in
    this environment. It is deterministic and reproducible, which suits an
    experiment; a model planner would generalise better and should replace it
    behind the same `Planner` protocol.

    Its limitation is honest: it recognises the facets listed above and nothing
    else. A composite built from primitives it does not name degrades to one
    whole-question step rather than failing.
    """

    max_steps: int = 5

    def plan(self, question: str) -> list[Step]:
        text = question.lower()
        steps: list[Step] = []

        for name, terms, key in FACETS:
            fired = _fires(terms, text)
            if not fired:
                continue
            steps.append(Step(
                id=name,
                text=f"{name} {' '.join(fired[:4])}. {question}",
                keys=(key,),
                required=True,
            ))
            if len(steps) >= self.max_steps:
                break

        if not steps:
            route = classify(question)
            steps = [Step(id="whole", text=question, keys=route.keys, required=True)]
        return steps


# ── fusion ───────────────────────────────────────────────────────────────────

def _units(text: str) -> int:
    cjk = len(re.findall(r"[一-鿿]", text))
    return len(re.sub(r"[一-鿿]", " ", text).split()) + cjk


def fuse(
    results: list[StepResult],
    budget_units: int,
    per_step_cap: float = 0.4,
    per_document_cap: int = 2,
) -> list[Hit]:
    """Reciprocal-rank fusion with a reserve for every step."""
    chosen: list[Hit] = []
    spent = 0
    per_step: dict[str, int] = {}
    per_doc: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()

    def take(hit: Hit, step_id: str) -> bool:
        nonlocal spent
        ident = (hit.rel_path, hit.text[:80])
        if ident in seen:
            return False
        if per_doc.get(hit.rel_path, 0) >= per_document_cap:
            return False
        cost = _units(hit.text)
        if spent + cost > budget_units and chosen:
            return False
        seen.add(ident)
        per_doc[hit.rel_path] = per_doc.get(hit.rel_path, 0) + 1
        per_step[step_id] = per_step.get(step_id, 0) + cost
        spent += cost
        chosen.append(hit)
        return True

    # Reserve: one hit per step, before anything competes.
    for r in results:
        if r.hits:
            take(r.hits[0], r.step.id)

    # Remainder by RRF rank.
    scored: dict[tuple[str, str], tuple[float, Hit, str]] = {}
    for r in results:
        for rank, hit in enumerate(r.hits, start=1):
            key = (hit.rel_path, hit.text[:80])
            inc = 1.0 / (RRF_K + rank)
            if key in scored:
                prev, h, sid = scored[key]
                scored[key] = (prev + inc, h, sid)
            else:
                scored[key] = (inc, hit, r.step.id)

    cap_units = int(budget_units * per_step_cap)
    for _, hit, step_id in sorted(scored.values(), key=lambda t: -t[0]):
        if per_step.get(step_id, 0) >= cap_units:
            continue
        take(hit, step_id)

    return chosen


# ── the retriever ────────────────────────────────────────────────────────────

@dataclass
class DecomposingRetriever:
    """Plans, retrieves per step, fuses, and reports coverage."""

    base: Retriever
    planner: Planner = field(default_factory=FacetPlanner)
    cfg: Config = field(default_factory=lambda: config)
    per_step_k: int = 6
    budget_units: int = 7000

    def plan_and_retrieve(
        self, question: str, where: dict[str, Any] | None = None
    ) -> Plan:
        results: list[StepResult] = []
        for step in self.planner.plan(question):
            hits = self.base.query(step.text, k=self.per_step_k, where=where)
            if hits:
                coverage = Coverage.UNROUTED if not step.keys else Coverage.COVERED
            else:
                coverage = Coverage.NO_MATCH if step.keys else Coverage.UNROUTED
            results.append(StepResult(step, list(hits), coverage))

        return Plan(question, results, fuse(results, self.budget_units))

    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        """Retriever-protocol entry point. Use plan_and_retrieve for the ledger."""
        fused = self.plan_and_retrieve(text, where=where).fused
        return fused[:k] if k else fused
