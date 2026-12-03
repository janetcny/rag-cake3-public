"""Measure retrieval quality against a curated question set.

Retrieval returns chunks; the question set names files. A chunk counts when its
source file is one the question expects, so a question is satisfied by any part
of the right document rather than one exact section.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import Config, config
from .retrieval import Retriever



@dataclass
class Question:
    id: str
    question: str
    expect: list[str]
    probes: list[str]
    paradigm: str | None


@dataclass
class Result:
    question: Question
    retrieved: list[str]
    ranks: list[int]

    @property
    def found(self) -> set[str]:
        return {p for p in self.retrieved if p in self.question.expect}

    @property
    def recall(self) -> float:
        return len(self.found) / len(self.question.expect)

    @property
    def hit(self) -> bool:
        return bool(self.found)

    @property
    def reciprocal_rank(self) -> float:
        """1/rank of the first expected file, 0 when none was retrieved."""
        return 1.0 / self.ranks[0] if self.ranks else 0.0

    @property
    def first_rank(self) -> int | None:
        return self.ranks[0] if self.ranks else None


def load_questions(path: Path) -> list[Question]:
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid question YAML: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list) or not data["questions"]:
        raise ValueError("Question file must contain a nonempty questions list")
    questions = []
    ids = set()
    for index, q in enumerate(data["questions"], 1):
        prefix = f"Question {index}"
        if not isinstance(q, dict):
            raise ValueError(f"{prefix} must be a mapping")
        for key in ("id", "question"):
            if not isinstance(q.get(key), str) or not q[key].strip():
                raise ValueError(f"{prefix}: {key} must be a nonempty string")
        if q["id"] in ids:
            raise ValueError(f"{prefix}: duplicate id {q['id']!r}")
        ids.add(q["id"])
        for key in ("expect", "probes"):
            values = q.get(key, [])
            if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError(f"{prefix}: {key} must be a list of nonempty strings")
            if key == "expect" and not values:
                raise ValueError(f"{prefix}: expect must be nonempty")
            if len(values) != len(set(values)):
                raise ValueError(f"{prefix}: duplicate {key} entries")
        paradigm = q.get("paradigm")
        if paradigm is not None and (not isinstance(paradigm, str) or not paradigm.strip()):
            raise ValueError(f"{prefix}: paradigm must be a nonempty string or null")
        questions.append(Question(q["id"], q["question"], list(q["expect"]), list(q.get("probes", [])), paradigm))
    return questions


def validate_questions(
    questions: list[Question], cfg: Config = config
) -> list[str]:
    """Return expected paths that do not exist, so a typo cannot read as a miss."""
    book = cfg.book_root
    return [
        path
        for q in questions
        for path in q.expect
        if not (book / path).is_file()
    ]


def evaluate(
    retriever: Retriever, questions: list[Question], k: int = 5
) -> list[Result]:
    results = []
    for q in questions:
        hits = retriever.query(q.question, k=k)
        retrieved = [h.rel_path for h in hits]
        ranks = [
            i for i, path in enumerate(retrieved, 1) if path in q.expect
        ]
        results.append(Result(q, retrieved, ranks))
    return results


@dataclass
class Summary:
    k: int
    n: int
    hit_rate: float
    recall: float
    mrr: float

    def __str__(self) -> str:
        return (
            f"n={self.n}  k={self.k}  "
            f"hit_rate={self.hit_rate:.0%}  "
            f"recall@{self.k}={self.recall:.0%}  "
            f"MRR={self.mrr:.3f}"
        )


def summarize(results: list[Result], k: int) -> Summary:
    n = len(results) or 1
    return Summary(
        k=k,
        n=len(results),
        hit_rate=sum(r.hit for r in results) / n,
        recall=sum(r.recall for r in results) / n,
        mrr=sum(r.reciprocal_rank for r in results) / n,
    )
