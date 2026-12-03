import pytest


from rag_cake3.config import config  # noqa: E402
from rag_cake3.evaluate import (  # noqa: E402
    Question,
    Result,
    load_questions,
    summarize,
    validate_questions,
)


def make_question(expect):
    return Question(id="q", question="?", expect=expect, probes=[], paradigm=None)


def test_rank_one_scores_full_reciprocal_rank():
    r = Result(make_question(["a.md"]), ["a.md", "b.md"], [1])
    assert r.reciprocal_rank == 1.0
    assert r.first_rank == 1
    assert r.hit


def test_lower_rank_scores_proportionally():
    r = Result(make_question(["b.md"]), ["a.md", "b.md"], [2])
    assert r.reciprocal_rank == pytest.approx(0.5)


def test_a_miss_scores_zero_and_reports_no_rank():
    r = Result(make_question(["c.md"]), ["a.md", "b.md"], [])
    assert r.reciprocal_rank == 0.0
    assert r.first_rank is None
    assert not r.hit


def test_recall_is_the_share_of_expected_files_found():
    r = Result(make_question(["a.md", "b.md"]), ["a.md", "z.md"], [1])
    assert r.recall == pytest.approx(0.5)


def test_summary_averages_across_questions():
    results = [
        Result(make_question(["a.md"]), ["a.md"], [1]),
        Result(make_question(["b.md"]), ["z.md"], []),
    ]
    s = summarize(results, k=5)
    assert s.n == 2
    assert s.hit_rate == pytest.approx(0.5)
    assert s.mrr == pytest.approx(0.5)


def test_question_loader_rejects_empty_expected_sources(tmp_path):
    path = tmp_path / "questions.yaml"
    path.write_text("questions:\n  - id: empty\n    question: question\n    expect: []\n")
    with pytest.raises(ValueError, match="expect"):
        load_questions(path)


@pytest.mark.parametrize('updates', [
    {'id': None}, {'question': 42}, {'question': ' '}, {'expect': ['a.md', 'a.md']},
    {'expect': [42]}, {'expect': 'a.md'}, {'probes': None}, {'paradigm': []},
])
def test_question_loader_rejects_malformed_records(tmp_path, updates):
    import yaml
    path = tmp_path / 'questions.yaml'
    item = {'id': 'q1', 'question': 'Where?', 'expect': ['a.md']}
    item.update(updates)
    path.write_text(yaml.safe_dump({'questions': [item]}))
    with pytest.raises(ValueError):
        load_questions(path)


def test_question_loader_rejects_duplicate_ids(tmp_path):
    import yaml
    item = {'id': 'q1', 'question': 'Where?', 'expect': ['a.md']}
    path = tmp_path / 'questions.yaml'
    path.write_text(yaml.safe_dump({'questions': [item, item]}))
    with pytest.raises(ValueError, match='duplicate id'):
        load_questions(path)


def test_loaded_unique_sources_score_perfect_recall(tmp_path):
    path = tmp_path / 'questions.yaml'
    path.write_text('questions:\n- id: q1\n  question: Where?\n  expect: [a.md, b.md]\n')
    question = load_questions(path)[0]
    assert Result(question, ['a.md', 'a.md', 'b.md'], [1, 2, 3]).recall == 1
