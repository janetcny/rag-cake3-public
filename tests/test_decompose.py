import pytest

from rag_cake3.decompose import (
    Coverage,
    DecomposingRetriever,
    FacetPlanner,
    Step,
    StepResult,
    fuse,
)
from rag_cake3.retrieval import Hit


def hit(path, text="body text here", idx=0):
    return Hit(text=f"{text} {idx}", metadata={"rel_path": path}, distance=0.1 * idx)


# ── planning ─────────────────────────────────────────────────────────────────

def test_a_composite_question_splits_into_its_primitives():
    """Preserve the retrieval contract and explicit coverage information."""
    steps = FacetPlanner().plan(
        "int8 quantized matmul that dequantizes to fp16 output")
    ids = {s.id for s in steps}
    assert "matmul" in ids
    assert {"quantise", "dequantise"} & ids
    assert "cast" in ids


def test_each_step_carries_its_own_routing_key():
    steps = FacetPlanner().plan("matmul then dequantize with scale")
    by_id = {s.id: s for s in steps}
    assert by_id["matmul"].keys == ("compute.matmul",)
    assert by_id["dequantise"].keys == ("compute.elementwise-binary",)


def test_step_text_is_the_facet_not_the_whole_question():
    """Two primitives can declare the same key — cube.matmul and
    fixpipe.prequant both declare only compute.matmul — so the step TEXT is
    what separates them, not the key."""
    steps = FacetPlanner().plan("int8 quantized matmul dequantize to fp16")
    assert all(s.text != "int8 quantized matmul dequantize to fp16" for s in steps)


def test_an_unrecognised_question_degrades_to_one_step():
    steps = FacetPlanner().plan("how do I debug a hung kernel")
    assert len(steps) == 1
    assert steps[0].id == "whole"


def test_planning_is_capped():
    steps = FacetPlanner(max_steps=2).plan(
        "matmul quantize dequantize cast reduce copy activation")
    assert len(steps) <= 2


def test_planning_is_deterministic():
    q = "int8 quantized matmul dequantize to fp16"
    assert [s.id for s in FacetPlanner().plan(q)] == [
        s.id for s in FacetPlanner().plan(q)]


# ── fusion ───────────────────────────────────────────────────────────────────

def make_result(step_id, paths, key="compute.matmul"):
    step = Step(id=step_id, text=step_id, keys=(key,))
    return StepResult(step, [hit(p, idx=i) for i, p in enumerate(paths)],
                      Coverage.COVERED)


def test_every_step_is_reserved_a_slot_before_anything_competes():
    """Preserve the retrieval contract and explicit coverage information."""
    big = make_result("matmul", [f"m{i}.md" for i in range(6)])
    small = make_result("dequant", ["deq.md"])
    fused = fuse([big, small], budget_units=10_000)
    assert any(h.rel_path == "deq.md" for h in fused)


def test_one_document_cannot_fill_every_slot():
    r = make_result("matmul", ["same.md"] * 6)
    fused = fuse([r], budget_units=10_000, per_document_cap=2)
    assert sum(1 for h in fused if h.rel_path == "same.md") <= 2


def test_duplicate_chunks_across_steps_are_taken_once():
    a = make_result("matmul", ["shared.md"])
    b = make_result("cast", ["shared.md"])
    b.hits = [a.hits[0]]
    assert len(fuse([a, b], budget_units=10_000)) == 1


def test_the_budget_is_counted_in_units_not_chunks():
    """Chunk sizes span 50 to 3,900 units, so a fixed count is not a budget."""
    long_hit = Hit(text="word " * 500, metadata={"rel_path": "long.md"}, distance=0.1)
    r = StepResult(Step("s", "s"), [long_hit, hit("b.md")], Coverage.COVERED)
    assert len(fuse([r], budget_units=100)) == 1


def test_the_reserve_survives_a_budget_too_small_for_it():
    r = make_result("only", ["a.md"])
    assert len(fuse([r], budget_units=1)) == 1


# ── coverage ledger ──────────────────────────────────────────────────────────

class StubBase:
    def __init__(self, by_text=None, default=None):
        self.by_text = by_text or {}
        self.default = default if default is not None else [hit("x.md")]

    def query(self, text, k=None, where=None):
        for frag, hits in self.by_text.items():
            if frag in text:
                return hits
        return self.default


def test_a_step_that_finds_nothing_is_reported_not_hidden():
    base = StubBase(by_text={"dequant": []}, default=[hit("m.md")])
    plan = DecomposingRetriever(base).plan_and_retrieve(
        "matmul and dequantize to fp16")
    assert not plan.complete
    assert any(s.id == "dequantise" for s in plan.gaps)


def test_a_fully_covered_plan_reports_complete():
    plan = DecomposingRetriever(StubBase()).plan_and_retrieve("matmul")
    assert plan.complete
    assert plan.gaps == []


def test_the_ledger_names_every_step_and_its_state():
    plan = DecomposingRetriever(StubBase()).plan_and_retrieve(
        "matmul dequantize to fp16")
    ids = {row[0] for row in plan.ledger()}
    assert "matmul" in ids and "dequantise" in ids
    assert all(row[1] in vars(Coverage).values() for row in plan.ledger())


def test_it_satisfies_the_retriever_protocol():
    from rag_cake3.retrieval import Retriever
    assert isinstance(DecomposingRetriever(StubBase()), Retriever)
