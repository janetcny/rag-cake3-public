from rag_cake3.capability import (
    Coverage, block_entries, preamble, required_functions,
)
from rag_cake3.config import Config


def test_functions_are_read_from_the_tasks_own_latex():
    """gelu's desc.md states both forms as LaTeX; that is where the equation
    comes from, so the corpus never needs to supply it."""
    task = r"y = x \cdot \frac{1}{2}[1 + \text{erf}(x/\sqrt{2})]  \tanh(x)"
    found = required_functions(task)
    assert "erf" in found
    assert "tanh" in found


def test_an_undocumented_function_is_absent_and_names_its_building_block():
    c = Coverage("tanh", ())
    assert c.absent
    assert c.build_from == ("exp",)


def test_a_documented_function_offers_no_building_block():
    c = Coverage("exp", ("handbook/2201/vector/vector.exp.f16.md",))
    assert not c.absent
    assert c.build_from == ()


def test_the_preamble_is_silent_when_nothing_is_missing():
    """A banner on every task trains the reader to skip it."""
    assert preamble([Coverage("exp", ("a.md",))]) == ""


def test_the_preamble_states_the_gap_and_the_substitute():
    text = preamble([Coverage("tanh", ()), Coverage("exp", ("a.md",))])
    assert "tanh" in text
    assert "exp" in text, "it must say what to build from"


def test_building_blocks_are_selected_by_entry_name(tmp_path):
    """Preserve the retrieval contract and explicit coverage information."""
    cfg = Config(cake3_root=tmp_path)
    expected = "handbook/2201/vector/vector.exp.f16.md"
    for relative in (
        expected,
        "handbook/2201/vector/vector.fusecast.capi.md",
        "handbook/2201/vector/vector.relufuse.capi.f16.md",
        "handbook/2201/vector/vector.maddrelu.capi.f16.md",
        "handbook/2201/vector/mentions.md",
        "handbook/9999/vector/vector.exp.f32.md",
    ):
        path = cfg.book_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("A teaching reference that mentions exp.\n", encoding="utf-8")
    entries = block_entries([Coverage("tanh", ())], cfg)
    assert entries, "vector.exp.* must be selected for tanh"
    assert all("exp" in e for e in entries)
    assert not any("relufuse" in e or "maddrelu" in e for e in entries)
    assert entries == [expected]
