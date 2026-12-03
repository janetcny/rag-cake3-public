"""Audit lexical mentions of mathematical primitives in a corpus.

A mention is not proof of an implementation; absence is only evidence that
this vocabulary did not occur in the indexed text. Report paths for inspection."""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import IN_SCOPE_TARGETS, Config, config

# Functions a kernel task might name in its formula. Deliberately a closed
# list: this drives an exact lexical check, and a name that is not here is
# simply not audited rather than silently guessed at.
MATH_FUNCTIONS: tuple[str, ...] = (
    "erf", "tanh", "sigmoid", "exp", "log", "sqrt", "rsqrt", "abs",
    "relu", "gelu", "silu", "swish", "mish", "softmax", "sin", "cos",
    "pow", "sign", "floor", "ceil", "round",
)

# What to build an undocumented function FROM. Only entries the corpus is
# known to carry; a suggestion pointing at another absence would be worse than
# silence. Each is checked against the corpus before being offered.
BUILDING_BLOCKS: dict[str, tuple[str, ...]] = {
    "erf": ("exp",),
    "tanh": ("exp",),
    "sigmoid": ("exp",),
    "silu": ("exp",),
    "swish": ("exp",),
    "mish": ("exp", "log"),
    "softmax": ("exp",),
}


@dataclass(frozen=True)
class Coverage:
    """Whether one function is documented in scope, and where."""

    name: str
    documents: tuple[str, ...]

    @property
    def absent(self) -> bool:
        return not self.documents

    @property
    def build_from(self) -> tuple[str, ...]:
        return BUILDING_BLOCKS.get(self.name, ()) if self.absent else ()


def required_functions(task_text: str) -> tuple[str, ...]:
    """Functions the task's own statement names.

    Matches bare names and the LaTeX the descriptions are written in —
    `\\tanh`, `\\text{erf}` — because that is how gelu's desc.md states both
    of its forms.
    """
    found = []
    low = task_text.lower()
    for fn in MATH_FUNCTIONS:
        if re.search(rf"(?:\\text\{{)?\\?\b{fn}\b", low):
            found.append(fn)
    return tuple(found)


@lru_cache(maxsize=4)
def _scope_documents(book: Path) -> tuple[tuple[str, str], ...]:
    """(relative path, lowercased text) for every in-scope document."""
    out = []
    for p in sorted(book.rglob("*.md")):
        rel = str(p.relative_to(book))
        if not any(f"/{t}/" in f"/{rel}" for t in IN_SCOPE_TARGETS):
            continue
        try:
            out.append((rel, p.read_text(errors="replace").lower()))
        except OSError:
            continue
    return tuple(out)


def audit(task_text: str, cfg: Config = config) -> list[Coverage]:
    """Which of the task's functions the corpus documents, and which it does not."""
    docs = _scope_documents(cfg.book_root)
    result = []
    for fn in required_functions(task_text):
        pat = re.compile(rf"\b{fn}\b")
        carrying = tuple(rel for rel, text in docs if pat.search(text))
        result.append(Coverage(fn, carrying))
    return result


def block_entries(coverages: list[Coverage], cfg: Config = config) -> list[str]:
    """Entries whose NAME declares a building block for an absent function."""
    wanted: list[str] = []
    for c in coverages:
        for block in c.build_from:
            if block not in wanted:
                wanted.append(block)
    if not wanted:
        return []

    out: list[str] = []
    for rel, _ in _scope_documents(cfg.book_root):
        name = Path(rel).name
        for block in wanted:
            if re.search(rf"\.{block}\.", name) and rel not in out:
                out.append(rel)
    return out


def block_hits(store, coverages, limit=2, cfg: Config = config):
    """Chunks from the building-block entries, for the reserved slots.

    Queried against the UNRERANKED store for the same reason the optimization
    reserve is: the cross-encoder reorders toward whatever looks closest to the
    question asked, and the question here is not the task. Results are then
    filtered to the entries selected by name, so nothing a similarity score
    preferred can displace them.
    """
    wanted = set(block_entries(coverages, cfg))
    if not wanted or limit <= 0:
        return []

    names = sorted({Path(p).name.split(".")[1] for p in wanted
                    if len(Path(p).name.split(".")) > 1})
    query = " ".join(names) + " " + " ".join(sorted(wanted))
    out, seen = [], set()
    for hit in store.query(query, k=limit * 8):
        if hit.rel_path not in wanted or hit.rel_path in seen:
            continue
        seen.add(hit.rel_path)
        out.append(hit)
        if len(out) >= limit:
            break
    return out


def preamble(coverages: list[Coverage], cfg: Config = config) -> str:
    """A short, checkable statement of what the corpus has for this task.

    Placed above the retrieved chunks so the gap is read before the near
    misses are. Says nothing when every function is documented — silence is
    correct there, and a banner on every task would train the reader to skip
    it.
    """
    absent = [c for c in coverages if c.absent]
    if not absent:
        return ""

    docs = _scope_documents(cfg.book_root)
    known = {rel for rel, _ in docs}
    lines = ["<!-- corpus audit: functions this task names -->",
             "> **检索到的内容不包含以下函数。** 这是对整本书的词法检查结果，"
             "不是相似度判断：",
             ">"]
    for c in absent:
        blocks = []
        for b in c.build_from:
            pat = re.compile(rf"\b{b}\b")
            if any(pat.search(text) for _, text in docs):
                blocks.append(b)
        hint = (f"；本书有 `{'`、`'.join(blocks)}`，需自行组合构造"
                if blocks else "；本书也没有可直接替代的条目")
        lines.append(f"> - **`{c.name}`** — target {IN_SCOPE_TARGETS[0]} "
                     f"范围内 0 处提及{hint}")
    present = [c for c in coverages if not c.absent]
    if present:
        lines.append(">")
        for c in present[:4]:
            lines.append(f"> - `{c.name}` — {len(c.documents)} 篇提及，"
                         f"例如 `{c.documents[0]}`")
    lines += [
        ">",
        "> 下面检索到的条目是语义上最接近的，**不等于**实现本算子所需的条目。"
        "相似度检索无法表示「没有」，所以缺口写在这里。",
        "",
    ]
    _ = known
    return "\n".join(lines)
