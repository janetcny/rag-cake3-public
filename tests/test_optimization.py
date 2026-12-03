from rag_cake3.optimization import (
    OPTIMIZATION_QUERY,
    OptimizationRetriever,
)
from rag_cake3.retrieval import Hit


def hit(path, idx=0, text="body text here"):
    return Hit(text=f"{text} {idx}", metadata={"rel_path": path}, distance=0.1 * idx)


class FakeRetriever:
    """Answers the optimization query differently from everything else.

    Records what it was asked, because the point of this component is that a
    SECOND query gets issued — a test that only inspects the returned hits
    would pass on an implementation that never asked.
    """

    def __init__(self, operator_hits, optimization_hits):
        self.operator_hits = operator_hits
        self.optimization_hits = optimization_hits
        self.queries: list[str] = []

    def query(self, text, k=None, where=None):
        self.queries.append(text)
        pool = (self.optimization_hits if text == OPTIMIZATION_QUERY
                else self.operator_hits)
        return list(pool[: k or 5])


def operator_pool(n=12):
    return [hit("handbook/2201/vector/vector.exp.capi.f16.md", i) for i in range(n)]


def cost_pool():
    return [
        hit("cookbook/2201/cost-debug.md", 0),
        hit("cookbook/2201/cost-5_resource-cost-budget.md", 1),
        hit("cookbook/2201/cost-7_uarch-issue-model.md", 2),
    ]


# ── the second query ─────────────────────────────────────────────────────────

def test_a_second_query_is_issued_with_the_optimization_intent():
    """Preserve the retrieval contract and explicit coverage information."""
    base = FakeRetriever(operator_pool(), cost_pool())
    OptimizationRetriever(base).query("implement exp for fp16", k=8)

    assert OPTIMIZATION_QUERY in base.queries
    assert "implement exp for fp16" in base.queries


def test_the_optimization_query_does_not_mention_the_task():
    """Appending the task pulls results back toward the operator's own
    entries, which is the behaviour this exists to escape."""
    base = FakeRetriever(operator_pool(), cost_pool())
    OptimizationRetriever(base).query("implement exp for fp16", k=8)

    asked = next(q for q in base.queries if q == OPTIMIZATION_QUERY)
    assert "exp" not in asked
    assert "fp16" not in asked


# ── the budget ───────────────────────────────────────────────────────────────

def test_the_result_does_not_grow():
    """A reserve, not a bonus. Growing the result would make every comparison
    against a fixed retrieval budget invalid."""
    base = FakeRetriever(operator_pool(), cost_pool())
    hits = OptimizationRetriever(base, reserve=2).query("implement exp", k=8)
    assert len(hits) == 8


def test_the_reserve_is_filled_from_the_optimization_query():
    base = FakeRetriever(operator_pool(), cost_pool())
    result = OptimizationRetriever(base, reserve=2).retrieve("implement exp", k=8)

    assert len(result.optimization) == 2
    assert all("cost-" in p for p in result.paths)
    assert len(result.primary) == 6


def test_one_chunk_per_document_so_the_reserve_shows_breadth():
    """Two chunks of the same cost page crowd out a second, different one."""
    repeats = [hit("cookbook/2201/cost-debug.md", i) for i in range(3)]
    base = FakeRetriever(operator_pool(), repeats + cost_pool())
    result = OptimizationRetriever(base, reserve=2).retrieve("implement exp", k=8)

    assert len({p for p in result.paths}) == 2


def test_a_hit_already_returned_by_the_primary_query_is_not_counted_twice():
    shared = hit("cookbook/2201/cost-debug.md", 0)
    base = FakeRetriever([shared] + operator_pool(), [shared] + cost_pool())
    result = OptimizationRetriever(base, reserve=1).retrieve("implement exp", k=6)

    assert result.optimization[0].rel_path != shared.rel_path
    assert len(result.merged) == 6


# ── abstention ───────────────────────────────────────────────────────────────

def test_an_empty_primary_result_stays_empty():
    """The regression this check exists for. The standing query matches the"""
    base = FakeRetriever([], cost_pool())
    result = OptimizationRetriever(base, reserve=2).retrieve("sort and topk", k=12)

    assert result.merged == []
    assert result.optimization == []


def test_abstention_survives_through_the_query_protocol():
    base = FakeRetriever([], cost_pool())
    assert OptimizationRetriever(base, reserve=2).query("histogram", k=12) == []



class FakePlan:
    def __init__(self, fused, gaps):
        self.fused = fused
        self.gaps = gaps


class FakePlanningRetriever(FakeRetriever):
    def __init__(self, operator_hits, optimization_hits, gaps=()):
        super().__init__(operator_hits, optimization_hits)
        self.gaps = list(gaps)

    def plan_and_retrieve(self, question, where=None):
        return FakePlan(list(self.operator_hits), list(self.gaps))


def test_the_plan_ledger_survives_the_wrapper():
    base = FakePlanningRetriever(operator_pool(), cost_pool(), gaps=["reduce"])
    wrapped = OptimizationRetriever(base, reserve=2)

    assert hasattr(wrapped, "plan_and_retrieve")
    plan = wrapped.plan_and_retrieve("sort and topk")
    assert [g for g in plan.gaps] == ["reduce"], "declared gaps must not be lost"


def test_the_reserve_is_added_to_the_plans_hits():
    base = FakePlanningRetriever(operator_pool(4), cost_pool())
    plan = OptimizationRetriever(base, reserve=2).plan_and_retrieve("implement exp")

    assert sum("cost-" in h.rel_path for h in plan.fused) == 2


def test_a_plain_retriever_does_not_gain_a_plan():
    """Defining the method unconditionally would send callers that branch on
    hasattr down a path the base cannot serve."""
    wrapped = OptimizationRetriever(FakeRetriever(operator_pool(), cost_pool()))
    assert not hasattr(wrapped, "plan_and_retrieve")


# ── corpora with no optimization layer ───────────────────────────────────────

def test_a_corpus_with_no_cost_layer_behaves_as_it_did_before():
    """Preserve the retrieval contract and explicit coverage information."""
    base = FakeRetriever(operator_pool(), [])
    result = OptimizationRetriever(base, reserve=2).retrieve("implement exp", k=8)

    assert result.optimization == []
    assert result.found_optimization is False
    assert len(result.merged) == 8


def test_a_partially_filled_reserve_hands_the_spare_slot_back():
    base = FakeRetriever(operator_pool(), cost_pool()[:1])
    result = OptimizationRetriever(base, reserve=3).retrieve("implement exp", k=8)

    assert len(result.optimization) == 1
    assert len(result.merged) == 8


def test_reserve_zero_is_a_passthrough():
    base = FakeRetriever(operator_pool(), cost_pool())
    result = OptimizationRetriever(base, reserve=0).retrieve("implement exp", k=8)

    assert result.optimization == []
    assert OPTIMIZATION_QUERY not in base.queries


def test_the_reserve_never_consumes_the_whole_result():
    base = FakeRetriever(operator_pool(), cost_pool())
    result = OptimizationRetriever(base, reserve=5).retrieve("implement exp", k=3)

    assert result.primary, "the operator's own material must survive"
    assert len(result.merged) == 3


# ── the standing query bypasses the reranker ─────────────────────────────────

def test_the_standing_query_runs_against_opt_base_when_given():
    """The cross-encoder promotes operator pages over cost pages for a generic"""
    reranked = FakeRetriever(operator_pool(), operator_pool())
    raw = FakeRetriever(operator_pool(), cost_pool())
    result = OptimizationRetriever(
        reranked, reserve=2, opt_base=raw
    ).retrieve("implement exp", k=8)

    assert all("cost-" in p for p in result.paths)
    assert OPTIMIZATION_QUERY in raw.queries
    assert OPTIMIZATION_QUERY not in reranked.queries


def test_the_primary_query_still_goes_to_the_reranked_retriever():
    reranked = FakeRetriever(operator_pool(), operator_pool())
    raw = FakeRetriever(operator_pool(), cost_pool())
    OptimizationRetriever(reranked, reserve=2, opt_base=raw).retrieve("exp", k=8)

    assert "exp" in reranked.queries, "primary queries must use the primary retriever"
