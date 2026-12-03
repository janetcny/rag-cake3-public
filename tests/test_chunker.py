import pytest

from rag_cake3.chunker import _strip_fences, chunk_document, measure
from rag_cake3.config import Config
from rag_cake3.loader import Document

CFG = Config(max_chunk_tokens=100, min_chunk_tokens=10)


def make_doc(text: str) -> Document:
    return Document(
        path=None,  # type: ignore[arg-type]
        rel_path="handbook/2201/vector/x.md",
        text=text,
        target="2201",
        section="handbook",
        paradigm="vector",
        kind="entry",
        evidence_floor="UN",
        support=None,
        declared_targets=("2201",),
    )


def test_measure_counts_cjk_characters_individually():
    assert measure("hello world") == 2
    assert measure("逐元素加法") == 5
    assert measure("add 逐元素") == 4


def test_headings_inside_code_blocks_do_not_split():
    doc = make_doc(
        "# Title\n\n## Real Section\n\n```bash\n# not a heading\n## also not\n```\n\ntail text\n"
    )
    chunks = chunk_document(doc, CFG)
    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].text


def test_fences_stay_balanced_across_chunks():
    body = "\n".join(f"line {i} of prose here" for i in range(60))
    doc = make_doc(f"# T\n\n### A\n\n{body}\n\n### B\n\n```c\nint x = 1;\n```\n")
    for c in chunk_document(doc, CFG):
        assert c.text.count("```") % 2 == 0


def test_tilde_fence_is_not_closed_by_backticks():
    lines = ["~~~", "```", "still inside", "~~~", "outside"]
    assert _strip_fences(lines) == [True, True, True, True, False]


def test_heading_trail_is_built_from_ancestors():
    doc = make_doc("# Entry\n\n## Phase\n\n### Detail\n\n" + "word " * 40)
    trail = chunk_document(doc, CFG)[-1].heading_trail
    assert trail[0] == "Entry"
    assert "Phase" in trail
    assert trail[-1] == "Detail"


def test_embedding_text_carries_path_and_trail():
    doc = make_doc("# Entry\n\n### Detail\n\n" + "word " * 40)
    chunk = chunk_document(doc, CFG)[-1]
    text = chunk.embedding_text()
    assert chunk.rel_path in text
    assert "Detail" in text


def test_undersized_sections_are_merged_away():
    doc = make_doc("# T\n\n### A\n\ntiny\n\n### B\n\n" + "word " * 40)
    assert all(measure(c.text) >= CFG.min_chunk_tokens for c in chunk_document(doc, CFG))


def test_oversized_prose_is_split_at_paragraph_breaks():
    paragraphs = "\n\n".join("word " * 40 for _ in range(10))
    doc = make_doc(f"# T\n\n### A\n\n{paragraphs}")
    chunks = chunk_document(doc, CFG)
    assert len(chunks) > 1


def test_single_oversized_code_block_is_kept_whole():
    """A fragment of a kernel listing does not compile, so it is not split."""
    code = "\n".join(f"    int v{i} = {i};" for i in range(300))
    doc = make_doc(f"# T\n\n### Listing\n\n```c\n{code}\n```\n")
    chunks = chunk_document(doc, CFG)
    assert len(chunks) == 1
    assert measure(chunks[0].text) > CFG.max_chunk_tokens


def test_chunk_ids_are_unique_within_a_document():
    doc = make_doc("# T\n\n### A\n\n" + "word " * 300 + "\n\n### B\n\n" + "word " * 300)
    ids = [c.chunk_id for c in chunk_document(doc, CFG)]
    assert len(ids) == len(set(ids))
