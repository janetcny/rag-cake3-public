from rag_cake3.baseline import BM25Retriever, tokenize
from rag_cake3.chunker import Chunk


def make_chunk(index, text, rel_path=None):
    return Chunk(
        text=text,
        rel_path=rel_path or f"handbook/2201/vector/op{index}.md",
        heading_trail=("Entry",),
        target="2201",
        section="handbook",
        paradigm="vector",
        kind="entry",
        evidence_floor="UN",
        index=index,
    )


def test_latin_tokens_are_lowercased_words():
    assert tokenize("DataCopy GM_to_UB") == ["datacopy", "gm_to_ub"]


def test_cjk_is_indexed_as_character_bigrams():
    """Chinese has no spaces, so whole runs would be unmatchable single terms."""
    assert tokenize("逐元素") == ["逐元", "元素"]


def test_single_cjk_character_survives_as_its_own_term():
    assert tokenize("加") == ["加"]


def test_mixed_script_text_yields_both_kinds_of_token():
    tokens = tokenize("AscendC::Add 逐元素加法")
    assert "ascendc" in tokens
    assert "add" in tokens
    assert "逐元" in tokens


def test_exact_term_match_ranks_first():
    chunks = [
        make_chunk(0, "documentation about matrix multiplication on the cube unit"),
        make_chunk(1, "documentation about elementwise addition on the vector unit"),
    ]
    hits = BM25Retriever(chunks).query("elementwise addition", k=2)
    assert hits[0].rel_path == chunks[1].rel_path


def test_query_sharing_no_terms_returns_nothing():
    chunks = [make_chunk(0, "矩阵乘法 在 cube 单元 上")]
    assert BM25Retriever(chunks).query("zzzz qqqq", k=5) == []


def test_metadata_filter_restricts_candidates():
    a = make_chunk(0, "elementwise addition")
    b = make_chunk(1, "elementwise addition", rel_path="cookbook/x.md")
    object.__setattr__(b, "target", "common")

    hits = BM25Retriever([a, b]).query("elementwise addition", k=5, where={"target": "common"})
    assert [h.rel_path for h in hits] == ["cookbook/x.md"]


def test_scores_are_reported_on_a_zero_to_one_scale():
    chunks = [make_chunk(0, "elementwise addition here"), make_chunk(1, "unrelated")]
    hits = BM25Retriever(chunks).query("elementwise addition", k=2)
    assert hits[0].similarity == 1.0
    assert all(0.0 <= h.similarity <= 1.0 for h in hits)
