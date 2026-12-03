"""Route queries with explicit selection-key vocabulary.

Literal cue matching can miss paraphrases; routing is optional and must be
evaluated against unfiltered retrieval on the caller's own question set."""

import re
from dataclasses import dataclass
from typing import Any

from .retrieval import Hit, Retriever

# Surface cues per key. Deliberately literal: this maps a task description onto
# the vocabulary, and a wrong mapping silently narrows retrieval to the wrong
# entries, so the rules stay readable and auditable rather than clever.
KEY_CUES: dict[str, tuple[str, ...]] = {
    # The two elementwise keys differ by arity, so their cues must too. Sharing
    # "elementwise" between them routed every elementwise query to both, and a
    # query carrying both keys matches entries that disclaim one of them.
    "compute.elementwise-unary": (
        "activation", "激活", "unary", "一元", "single input", "单输入",
        "sigmoid", "gelu", "relu", "tanh", "mish", "silu", "swish",
        "exp", "exponential", "指数", "sqrt", "log", "对数", "abs", "neg",
    ),
    "compute.elementwise-binary": (
        "binary", "二元", "two input", "两个输入", "双输入",
        "add", "addition", "sub", "subtract", "mul", "multiply", "div", "divide",
        "加法", "减法", "乘法", "除法", "elementwise add", "逐元素加",
    ),
    "compute.reduction": (
        "reduce", "reduction", "归约", "sum", "求和", "mean", "均值",
        "norm", "softmax", "max over", "argmax", "argmin",
    ),
    # "matrix"/"matrices" rather than the phrase "matrix multip": word-boundary
    # matching means a cue is one word, so a multi-word cue only fires on that
    # exact order and "multiply two matrices" missed it entirely — landing on
    # the binary key, because "multiply" is a cue there.
    "compute.matmul": (
        "matmul", "matrix", "matrices", "矩阵乘", "矩阵", "gemm", "mmad",
        "contraction", "卷积", "conv",
    ),
    "move.bulk-copy": (
        "copy", "搬运", "dma", "memcpy", "global memory", "gm->ub", "load",
        "store", "transfer",
    ),
    "config.control-register": (
        "control register", "控制寄存器", "system variable", "系统变量",
        "block idx", "core index", "mask", "set mask",
    ),
}


@dataclass(frozen=True)
class Route:
    """The outcome of classifying a query."""

    keys: tuple[str, ...]
    scores: dict[str, int]

    @property
    def matched(self) -> bool:
        return bool(self.keys)


CJK_RANGE = re.compile(r"[一-鿿]")


def _cue_matches(cue: str, text: str) -> bool:
    """Whether a cue occurs in the text as a whole word.

    Plain substring containment was the original test and it was wrong in a way
    that quietly misrouted a quarter of the evaluation set: "exp" matched inside
    "expected", "add" inside "address", "sum" inside "assumptions". A query
    about why a kernel is slow was filed as an exponential.

    Latin cues are matched on word boundaries. CJK cues are matched as
    substrings, because Chinese is written without spaces and has no boundary
    to anchor to.
    """
    if CJK_RANGE.search(cue):
        return cue in text
    return re.search(rf"\b{re.escape(cue)}\b", text) is not None


def classify(query: str, min_cues: int = 1, max_keys: int = 2) -> Route:
    """Map a query onto the selection-key vocabulary by surface cues.

    Returns at most `max_keys` keys, and an empty Route when nothing matches —
    which is the abstention signal.
    """
    text = query.lower()
    scores = {
        key: sum(1 for cue in cues if _cue_matches(cue, text))
        for key, cues in KEY_CUES.items()
    }
    scores = {k: v for k, v in scores.items() if v >= min_cues}
    ranked = sorted(scores, key=lambda k: -scores[k])[:max_keys]
    return Route(tuple(ranked), scores)


@dataclass
class RoutedRetriever:
    """Filters candidates by selection key, then ranks within them."""

    base: Retriever
    abstain: bool = True

    def query(
        self, text: str, k: int | None = None, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        route = classify(text)
        if not route.matched:
            return [] if self.abstain else self.base.query(text, k=k, where=where)

        hits = self.base.query(text, k=(k or 5) * 6, where=where)
        return [h for h in hits if self._claims_any(h, route.keys)][: k or 5]

    @staticmethod
    def _claims_any(hit: Hit, keys: tuple[str, ...]) -> bool:
        """Keep a hit unless it is positively disclaimed."""
        claimed = str(hit.metadata.get("selection_keys", ""))
        refused = str(hit.metadata.get("not_for", ""))

        if not claimed:
            return not any(f"|{key}|" in refused for key in keys)

        return any(
            f"|{key}|" in claimed and f"|{key}|" not in refused for key in keys
        )
