"""BM25 lexical baseline for comparison with vector retrieval.

CJK text is tokenized into character bigrams. This baseline measures lexical
matching; only a representative labeled set can establish whether learned
retrieval improves on it for a particular corpus and query distribution.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .chunker import Chunk
from .retrieval import Hit

LATIN = re.compile(r"[a-z0-9_]+")
CJK_RUN = re.compile(r"[一-鿿]+")

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Latin words plus CJK character bigrams.

    Chinese is written without spaces, so whitespace splitting would make each
    run of characters a single unmatchable term. Bigrams are the usual remedy
    and are what a competently configured lexical index would use here.
    """
    lowered = text.lower()
    tokens = LATIN.findall(lowered)
    for run in CJK_RUN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


@dataclass
class BM25Retriever:
    chunks: list[Chunk]
    _docs: list[Counter] = field(default_factory=list, repr=False)
    _lengths: list[int] = field(default_factory=list, repr=False)
    _df: Counter = field(default_factory=Counter, repr=False)
    _avg_len: float = 0.0

    def __post_init__(self) -> None:
        for chunk in self.chunks:
            terms = Counter(tokenize(chunk.embedding_text()))
            self._docs.append(terms)
            self._lengths.append(sum(terms.values()))
            self._df.update(terms.keys())
        self._avg_len = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0

    def _idf(self, term: str) -> float:
        n = len(self._docs)
        df = self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _score(self, query_terms: list[str], i: int) -> float:
        doc = self._docs[i]
        length = self._lengths[i]
        score = 0.0
        for term in query_terms:
            f = doc.get(term, 0)
            if not f:
                continue
            denom = f + K1 * (1 - B + B * length / (self._avg_len or 1))
            score += self._idf(term) * f * (K1 + 1) / denom
        return score

    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        terms = tokenize(text)
        k = k or 5

        candidates = range(len(self.chunks))
        if where:
            candidates = [
                i
                for i in candidates
                if all(getattr(self.chunks[i], key, None) == val for key, val in where.items())
            ]

        scored = sorted(
            ((self._score(terms, i), i) for i in candidates),
            key=lambda pair: pair[0],
            reverse=True,
        )[:k]

        top = scored[0][0] if scored and scored[0][0] > 0 else 1.0
        return [
            Hit(
                text=self.chunks[i].text,
                metadata={
                    "rel_path": self.chunks[i].rel_path,
                    "heading_trail": " › ".join(self.chunks[i].heading_trail),
                    "target": self.chunks[i].target,
                    "evidence_floor": self.chunks[i].evidence_floor or "unstated",
                },
                # Reported on the same 0-1 scale as cosine similarity so the two
                # retrievers read alike. BM25 scores are unbounded, so this is a
                # ranking aid and not a probability.
                distance=1.0 - (score / top if top else 0.0),
            )
            for score, i in scored
            if score > 0
        ]
