from rag_cake3.embedder import prefixes_for


def test_e5_models_take_asymmetric_prefixes():
    """Omitting these costs retrieval quality with no error to notice."""
    assert prefixes_for("intfloat/multilingual-e5-small") == ("query: ", "passage: ")


def test_bge_m3_takes_no_prefix():
    assert prefixes_for("BAAI/bge-m3") == ("", "")


def test_bge_english_models_prefix_the_query_only():
    query, doc = prefixes_for("BAAI/bge-large-en-v1.5")
    assert query.startswith("Represent this sentence")
    assert doc == ""


def test_unknown_models_default_to_no_prefix():
    assert prefixes_for("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") == (
        "",
        "",
    )


def test_longest_matching_family_wins():
    """bge-m3 must not pick up the bge-large-en prefix by a shorter match."""
    assert prefixes_for("BAAI/bge-m3-unsupervised") == ("", "")
