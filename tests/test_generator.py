import pytest


from rag_cake3.generator import SYSTEM_PROMPT, Answer, format_context  # noqa: E402
from rag_cake3.retrieval import Hit  # noqa: E402


def make_hit(path="handbook/2201/vector/add.md", target="2201", evidence="UN"):
    return Hit(
        text="body text",
        metadata={
            "rel_path": path,
            "target": target,
            "evidence_floor": evidence,
            "heading_trail": "Entry › §1 · CONTRACT",
        },
        distance=0.2,
    )


def test_context_labels_each_excerpt_with_target_and_evidence():
    text = format_context([make_hit()])
    assert "handbook/2201/vector/add.md" in text
    assert "target: 2201" in text
    assert "evidence: UN" in text
    assert "§1 · CONTRACT" in text


def test_context_marks_unstated_evidence_rather_than_omitting_it():
    hit = Hit(text="t", metadata={"rel_path": "p", "target": "2201"}, distance=0.1)
    assert "evidence: unstated" in format_context([hit])


def test_context_numbers_excerpts_for_citation():
    text = format_context([make_hit("a.md"), make_hit("b.md")])
    assert "[1] a.md" in text
    assert "[2] b.md" in text


def test_sources_are_deduplicated_in_order():
    answer = Answer("text", [make_hit("a.md"), make_hit("b.md"), make_hit("a.md")])
    assert answer.sources == ["a.md", "b.md"]


def test_system_prompt_forbids_carrying_facts_between_targets():
    assert "says nothing about" in SYSTEM_PROMPT


def test_system_prompt_requires_flagging_unconfirmed_evidence():
    assert "UN" in SYSTEM_PROMPT
    assert "unconfirmed" in SYSTEM_PROMPT.lower()
