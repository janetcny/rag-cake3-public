import pytest

from rag_cake3.retrieval import Hit
from rag_cake3.routing import RoutedRetriever, classify


def hit(path, keys="", not_for=""):
    return Hit(
        text="body",
        metadata={"rel_path": path, "selection_keys": keys, "not_for": not_for},
        distance=0.3,
    )


def test_an_elementwise_activation_routes_to_unary():
    assert "compute.elementwise-unary" in classify("Gelu 激活函数 activation").keys


def test_a_matmul_query_routes_to_matmul():
    assert "compute.matmul" in classify("batch matrix multiplication 矩阵乘").keys


def test_a_task_the_corpus_does_not_cover_abstains():
    """The corpus carries no sort or histogram entries, so there is no key."""
    assert not classify("sort the array and take the top k").matched
    assert not classify("compute a histogram of values").matched


def test_classification_caps_the_number_of_keys():
    route = classify("elementwise add multiply reduce sum matmul copy dma", max_keys=2)
    assert len(route.keys) <= 2


class StubBase:
    def __init__(self, hits):
        self.hits = hits
        self.last_k = None

    def query(self, text, k=None, where=None):
        self.last_k = k
        return self.hits


def test_an_entry_claiming_a_different_key_is_dropped():
    base = StubBase([
        hit("unary.md", keys="|compute.elementwise-unary|"),
        hit("matmul.md", keys="|compute.matmul|"),
    ])
    hits = RoutedRetriever(base).query("gelu activation 激活", k=5)
    assert [h.rel_path for h in hits] == ["unary.md"]


def test_an_entry_declaring_no_keys_survives():
    """Preserve the retrieval contract and explicit coverage information."""
    base = StubBase([
        hit("unary.md", keys="|compute.elementwise-unary|"),
        hit("cookbook-page.md", keys=""),
    ])
    kept = [h.rel_path for h in RoutedRetriever(base).query("gelu 激活", k=5)]
    assert "cookbook-page.md" in kept


def test_a_keyless_entry_is_still_dropped_if_it_disclaims_the_key():
    base = StubBase([hit("x.md", keys="", not_for="|compute.matmul|")])
    assert RoutedRetriever(base).query("矩阵乘 matmul", k=5) == []


def test_routing_drops_entries_that_disclaim_the_key():
    """not_for routes away: an entry saying it is not for this is excluded."""
    base = StubBase([
        hit("a.md", keys="|compute.elementwise-unary|"),
        hit("b.md", keys="|compute.elementwise-unary|",
            not_for="|compute.elementwise-unary|"),
    ])
    hits = RoutedRetriever(base).query("gelu activation 激活", k=5)
    assert [h.rel_path for h in hits] == ["a.md"]


def test_not_for_is_checked_per_key_not_across_the_route():
    """An entry is excluded only on a key it was actually matched on.

    A query mentioning both arities routes to both elementwise keys. An entry
    claiming unary while listing binary under not_for must survive: checking
    not_for across the whole route dropped vector.exp.f16 from an `exp` query,
    which is the one entry the corpus has for it.
    """
    base = StubBase([
        hit("exp.md",
            keys="|compute.elementwise-unary|",
            not_for="|compute.elementwise-binary|"),
    ])
    route = ("compute.elementwise-unary", "compute.elementwise-binary")

    from rag_cake3.routing import RoutedRetriever as RR
    assert RR._claims_any(base.hits[0], route) is True


def test_an_entry_is_dropped_on_the_key_it_disclaims():
    from rag_cake3.routing import RoutedRetriever as RR
    h = hit("x.md", keys="|compute.matmul|", not_for="|compute.matmul|")
    assert RR._claims_any(h, ("compute.matmul",)) is False


def test_the_two_elementwise_keys_do_not_both_fire_on_one_arity():
    """Sharing a cue between the arities routed every query to both."""
    unary = classify("gelu activation 激活函数")
    assert "compute.elementwise-unary" in unary.keys
    assert "compute.elementwise-binary" not in unary.keys


def test_key_matching_is_exact_not_prefix():
    """|compute.matmul| must not match an entry keyed compute.matmul-strided."""
    base = StubBase([hit("strided.md", keys="|compute.matmul-strided|")])
    assert RoutedRetriever(base).query("矩阵乘 matmul", k=5) == []


def test_abstaining_returns_nothing_rather_than_a_guess():
    base = StubBase([hit("anything.md", keys="|compute.matmul|")])
    assert RoutedRetriever(base, abstain=True).query("sort top k", k=5) == []


def test_abstention_can_be_disabled_for_comparison():
    base = StubBase([hit("anything.md", keys="|compute.matmul|")])
    hits = RoutedRetriever(base, abstain=False).query("sort top k", k=5)
    assert [h.rel_path for h in hits] == ["anything.md"]


def test_routing_widens_the_candidate_set_before_filtering():
    """Filtering discards most of what similarity returns, so fetch more."""
    base = StubBase([])
    RoutedRetriever(base).query("gelu activation 激活", k=5)
    assert base.last_k > 5


def test_cues_match_whole_words_not_substrings():
    """Substring matching misrouted a quarter of the evaluation set.

    "exp" fired inside "expected", "sum" inside "assumptions", "add" inside
    "address" — so a question about why a kernel is slow was filed as an
    exponential operation.
    """
    assert not classify("My kernel is slower than I expected").matched
    assert not classify("What assumptions will mislead me?").matched
    assert not classify("what is the address alignment requirement").matched


def test_a_matmul_question_in_natural_word_order_routes_to_matmul():
    """The cue was the phrase "matrix multip", which never fires on
    "multiply two matrices" — the only word order a person actually uses."""
    assert "compute.matmul" in classify("How do I multiply two matrices?").keys
