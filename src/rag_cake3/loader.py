"""Load cake3 book documents with their frontmatter as metadata."""

import re
from dataclasses import dataclass
from pathlib import Path

import frontmatter
import yaml

# Each handbook entry opens with one fenced yaml HEAD block carrying the routing
# vocabulary: `selection_keys` says what the entry is for, `not_for` says what it
# is explicitly not for. The vocabulary is closed (18 approved keys in
# cookbook/common/schemas.yaml) and a key exists only once an entry has earned
# it, which makes "no entry carries this key" a definite answer rather than a
# nearest match. Similarity search has no such answer, so these fields are what
# let retrieval abstain.
HEAD_BLOCK = re.compile(r"^```yaml\n(.*?)^```", re.MULTILINE | re.DOTALL)


def parse_head(body: str) -> dict:
    """Return the entry's HEAD block, or {} when it has none or it is malformed."""
    match = HEAD_BLOCK.search(body)
    if not match:
        return {}
    try:
        head = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}
    return head if isinstance(head, dict) else {}


def _key_list(head: dict, field: str) -> tuple[str, ...]:
    value = head.get(field)
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    return tuple(str(v).strip() for v in value if str(v).strip())

from .config import IN_SCOPE_TARGETS, Config, config

# Files that route the reader rather than carry an instruction. They stay in the
# corpus as navigation context. Their kind is marked so retrieval can
# distinguish them from reference entries when required.
# Inclusion does not establish evidential authority.
GUIDE_STEMS = {"README", "NAV"}

# Repository bookkeeping rather than kernel guidance.
EXCLUDED_DIRS = {"_meta"}


@dataclass(frozen=True)
class Document:
    path: Path
    rel_path: str
    text: str
    target: str
    section: str
    paradigm: str | None
    kind: str
    evidence_floor: str | None
    support: str | None
    # Targets the entry itself claims to cover, which for a target-neutral file
    # such as a databook table may be several and may differ from its location.
    declared_targets: tuple[str, ...]
    # Routing vocabulary from the HEAD block. Absent on guides and on the few
    # entries that declare none, so both default to empty.
    selection_keys: tuple[str, ...] = ()
    not_for: tuple[str, ...] = ()

    @property
    def title(self) -> str:
        for line in self.text.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return self.rel_path


def _classify(rel: Path) -> tuple[str, str, str | None]:
    """Return (section, target, paradigm) from a path under book/.

    Layout is book/<section>/<target>/[<paradigm>/]<entry>.md, with cookbook and
    databook entries often sitting directly under the section. A file with no
    directory above it is the book's own root page.
    """
    parts = rel.parts
    if len(parts) == 1:
        return "root", "common", None
    section = parts[0]
    target = parts[1] if len(parts) > 2 else "common"
    paradigm = parts[2] if len(parts) > 3 else None
    return section, target, paradigm


def load_documents(
    cfg: Config = config,
    targets: tuple[str, ...] = IN_SCOPE_TARGETS,
) -> list[Document]:
    """Read every in-scope markdown file under book/ into a Document.

    `targets` filters on the directory a file sits in, not on its frontmatter,
    because directory placement is what cake3 treats as authoritative for scope.
    """
    book = cfg.require_book()
    docs: list[Document] = []

    for path in sorted(book.rglob("*.md")):
        rel = path.relative_to(book)
        section, target, paradigm = _classify(rel)

        if target not in targets:
            continue
        if EXCLUDED_DIRS.intersection(rel.parts):
            continue

        post = frontmatter.load(path)
        if not post.content.strip():
            continue

        declared = post.get("targets")
        declared_targets = (
            tuple(str(t) for t in declared) if isinstance(declared, list) else ()
        )

        head = parse_head(post.content)

        docs.append(
            Document(
                path=path,
                rel_path=str(rel),
                text=post.content,
                target=target,
                section=section,
                paradigm=paradigm,
                kind="guide" if path.stem in GUIDE_STEMS else "entry",
                evidence_floor=post.get("evidence_floor"),
                support=post.get("support"),
                declared_targets=declared_targets,
                selection_keys=_key_list(head, "selection_keys"),
                not_for=_key_list(head, "not_for"),
            )
        )

    return docs
