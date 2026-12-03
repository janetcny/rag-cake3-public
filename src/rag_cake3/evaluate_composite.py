"""Measure required-primitive coverage and explicitly declared retrieval gaps.

Single-source hit rate can hide missing parts of a composite question. This
harness distinguishes incomplete retrieval from reported coverage gaps."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import Config, config



@dataclass
class CompositeQuestion:
    id: str
    question: str
    requires: dict[str, list[str]] = field(default_factory=dict)
    optional: dict[str, list[str]] = field(default_factory=dict)
    expect_abstention: bool = False


@dataclass
class CompositeResult:
    question: CompositeQuestion
    retrieved: list[str]
    declared_gaps: list[str]

    @property
    def covered(self) -> set[str]:
        got = set(self.retrieved)
        return {p for p, paths in self.question.requires.items() if got & set(paths)}

    @property
    def missing(self) -> set[str]:
        return set(self.question.requires) - self.covered

    @property
    def optional_covered(self) -> set[str]:
        got = set(self.retrieved)
        return {p for p, paths in self.question.optional.items() if got & set(paths)}

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def coverage(self) -> float:
        total = len(self.question.requires)
        return 1.0 if not total else len(self.covered) / total

    @property
    def silently_incomplete(self) -> bool:
        """Missing something required, and not saying so.

        A gap the system declares is a reportable answer. A gap it does not
        declare is indistinguishable from a complete one to whoever reads it.
        """
        return bool(self.missing) and not self.declared_gaps

    @property
    def abstention_correct(self) -> bool | None:
        """For questions the corpus cannot answer: did it decline?"""
        if not self.question.expect_abstention:
            return None
        return not self.retrieved or bool(self.declared_gaps)


def load_composite(path: Path) -> list[CompositeQuestion]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        CompositeQuestion(
            id=q["id"],
            question=" ".join(q["question"].split()),
            requires=q.get("requires") or {},
            optional=q.get("optional") or {},
            expect_abstention=bool(q.get("expect_abstention")),
        )
        for q in data["questions"]
    ]


def validate_composite(
    questions: list[CompositeQuestion], cfg: Config = config
) -> list[str]:
    """Gold paths that do not exist, so a typo cannot read as a miss."""
    book = cfg.book_root
    return [
        p
        for q in questions
        for group in (q.requires, q.optional)
        for paths in group.values()
        for p in paths
        if not (book / p).is_file()
    ]


def evaluate_composite(retriever: Any, questions: list[CompositeQuestion],
                       k: int = 12) -> list[CompositeResult]:
    """Score a retriever. Uses the coverage ledger when the retriever has one."""
    results = []
    for q in questions:
        gaps: list[str] = []
        if hasattr(retriever, "plan_and_retrieve"):
            plan = retriever.plan_and_retrieve(q.question)
            hits = plan.fused[:k]
            gaps = [s.id for s in plan.gaps]
        else:
            hits = retriever.query(q.question, k=k)
        results.append(CompositeResult(q, [h.rel_path for h in hits], gaps))
    return results


@dataclass
class CompositeSummary:
    n: int
    complete_rate: float
    coverage: float
    silent_incompleteness: float
    abstention_rate: float | None

    def __str__(self) -> str:
        abst = "n/a" if self.abstention_rate is None else f"{self.abstention_rate:.0%}"
        return (
            f"n={self.n}  complete={self.complete_rate:.0%}  "
            f"coverage={self.coverage:.0%}  "
            f"SILENT-INCOMPLETE={self.silent_incompleteness:.0%}  "
            f"abstained={abst}"
        )


def summarize_composite(results: list[CompositeResult]) -> CompositeSummary:
    scored = [r for r in results if not r.question.expect_abstention]
    abstain = [r for r in results if r.question.expect_abstention]
    n = len(scored) or 1
    return CompositeSummary(
        n=len(scored),
        complete_rate=sum(r.complete for r in scored) / n,
        coverage=sum(r.coverage for r in scored) / n,
        silent_incompleteness=sum(r.silently_incomplete for r in scored) / n,
        abstention_rate=(
            sum(bool(r.abstention_correct) for r in abstain) / len(abstain)
            if abstain else None
        ),
    )
