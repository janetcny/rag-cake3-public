"""Split cake3 documents into retrievable chunks along their heading structure."""

import re
from dataclasses import dataclass

from .config import Config, config
from .loader import Document

FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^(#{1,6}) +(.*)$")
CJK = re.compile(r"[一-鿿]")


def measure(text: str) -> int:
    cjk = len(CJK.findall(text))
    latin = len(CJK.sub(" ", text).split())
    return latin + cjk


@dataclass(frozen=True)
class Chunk:
    text: str
    rel_path: str
    heading_trail: tuple[str, ...]
    target: str
    section: str
    paradigm: str | None
    kind: str
    evidence_floor: str | None
    index: int
    # Inherited from the entry's HEAD block; the basis for routing rather than
    # ranking. See loader.parse_head.
    selection_keys: tuple[str, ...] = ()
    not_for: tuple[str, ...] = ()

    @property
    def chunk_id(self) -> str:
        return f"{self.rel_path}#{self.index}"

    def embedding_text(self) -> str:
        """Text sent to the embedding model.

        The heading trail is prepended because a chunk lifted out of its document
        loses the terms that place it — which operation, which paradigm, which
        phase of the entry. Those headings carry most of the Chinese in the
        corpus and are what an English query has to match against.
        """
        trail = " › ".join(self.heading_trail)
        return f"{self.rel_path}\n{trail}\n\n{self.text}" if trail else self.text


def _strip_fences(lines: list[str]) -> list[bool]:
    """Mark which lines sit inside a fenced code block.

    Tracks the opening marker so that a ``` inside a ~~~ block, or a longer
    fence inside a shorter one, does not close it early.
    """
    inside = [False] * len(lines)
    marker: str | None = None
    for i, line in enumerate(lines):
        m = FENCE.match(line)
        if m:
            fence = m.group(2)
            if marker is None:
                marker = fence[0] * len(fence)
                inside[i] = True
                continue
            if fence[0] == marker[0] and len(fence) >= len(marker):
                inside[i] = True
                marker = None
                continue
        inside[i] = marker is not None
    return inside


@dataclass
class _Section:
    level: int
    heading: str
    lines: list[str]
    trail: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()

    @property
    def size(self) -> int:
        return measure(self.text)


def _split_sections(text: str, min_level: int) -> list[_Section]:
    """Cut a document at headings of `min_level` or shallower, ignoring code."""
    lines = text.splitlines()
    fenced = _strip_fences(lines)

    sections: list[_Section] = []
    trail: list[str] = []
    current = _Section(0, "", [], ())

    for i, line in enumerate(lines):
        m = None if fenced[i] else HEADING.match(line)
        if m and len(m.group(1)) <= min_level:
            if current.text:
                sections.append(current)
            level, heading = len(m.group(1)), m.group(2).strip()
            trail = trail[: level - 1]
            while len(trail) < level - 1:
                trail.append("")
            trail.append(heading)
            current = _Section(level, heading, [line], tuple(t for t in trail if t))
        else:
            current.lines.append(line)

    if current.text:
        sections.append(current)
    return sections


def _split_oversized(section: _Section, max_units: int) -> list[_Section]:
    """Break a section that exceeds the ceiling, keeping fenced blocks whole."""
    if section.size <= max_units:
        return [section]

    for deeper in (section.level + 1, section.level + 2):
        if deeper > 6:
            break
        parts = _split_sections(section.text, deeper)
        if len(parts) > 1:
            out: list[_Section] = []
            for p in parts:
                p.trail = section.trail + tuple(t for t in p.trail if t not in section.trail)
                out.extend(_split_oversized(p, max_units))
            return out

    return _split_by_blocks(section, max_units)


def _split_by_blocks(section: _Section, max_units: int) -> list[_Section]:
    """Last resort: accumulate paragraphs and whole code blocks up to the ceiling."""
    lines = section.lines
    fenced = _strip_fences(lines)

    blocks: list[list[str]] = []
    buf: list[str] = []
    for i, line in enumerate(lines):
        buf.append(line)
        at_break = not fenced[i] and not line.strip()
        closing = fenced[i] and (i + 1 >= len(lines) or not fenced[i + 1])
        if at_break or closing:
            blocks.append(buf)
            buf = []
    if buf:
        blocks.append(buf)

    out: list[_Section] = []
    cur: list[str] = []
    for block in blocks:
        candidate = cur + block
        if cur and measure("\n".join(candidate)) > max_units:
            out.append(_Section(section.level, section.heading, cur, section.trail))
            cur = list(block)
        else:
            cur = candidate
    if cur:
        out.append(_Section(section.level, section.heading, cur, section.trail))
    return out or [section]


def _merge_undersized(sections: list[_Section], min_units: int) -> list[_Section]:
    """Fold a section too small to stand alone into the one that follows it."""
    out: list[_Section] = []
    carry: _Section | None = None
    for s in sections:
        if carry is not None:
            # Keep the absorbing section's heading trail: a bare parent heading
            # folded into its first child describes less than the child does,
            # and the child's trail already names the parent.
            s = _Section(s.level, s.heading, carry.lines + s.lines, s.trail)
            carry = None
        if s.size < min_units:
            carry = s
        else:
            out.append(s)
    if carry is not None:
        if out:
            last = out[-1]
            out[-1] = _Section(last.level, last.heading, last.lines + carry.lines, last.trail)
        else:
            out.append(carry)
    return out


def chunk_document(doc: Document, cfg: Config = config) -> list[Chunk]:
    sections = _split_sections(doc.text, min_level=3)

    sized: list[_Section] = []
    for s in sections:
        sized.extend(_split_oversized(s, cfg.max_chunk_tokens))
    sized = _merge_undersized(sized, cfg.min_chunk_tokens)

    return [
        Chunk(
            text=s.text,
            rel_path=doc.rel_path,
            heading_trail=s.trail or (doc.title,),
            target=doc.target,
            section=doc.section,
            paradigm=doc.paradigm,
            kind=doc.kind,
            evidence_floor=doc.evidence_floor,
            index=i,
            selection_keys=doc.selection_keys,
            not_for=doc.not_for,
        )
        for i, s in enumerate(sized)
    ]


def chunk_documents(docs: list[Document], cfg: Config = config) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, cfg)]
