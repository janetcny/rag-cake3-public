from rag_cake3.demo import run_demo


def test_offline_demo_uses_scoped_corpus_and_expected_sources():
    result = run_demo()
    assert result['documents'] == 3  # Excludes target 9999.
    expected = ['guide/common/addition.md', 'guide/common/normalization.md', 'guide/common/memory.md']
    assert result['runs']['BM25']['top_sources'] == expected
    assert result['runs']['lexical vectors']['top_sources'] == expected
