from pathlib import Path

import pytest

from rag_cake3 import cli
from rag_cake3.config import Config


def test_index_empty_corpus_reports_without_loading_models(tmp_path, monkeypatch):
    (tmp_path / 'book').mkdir()
    monkeypatch.setattr(cli, 'config', Config(cake3_root=tmp_path))
    assert cli.main(['index']) == 1


def test_eval_missing_questions_is_a_user_error(tmp_path):
    assert cli.main(['eval', '--questions', str(tmp_path / 'missing.yaml'), '--baseline-only']) == 1


def test_negative_retrieval_count_is_rejected():
    with pytest.raises(SystemExit) as error:
        cli.main(['search', 'query', '-k', '-1'])
    assert error.value.code == 2


@pytest.mark.parametrize('content', [
    'questions: []', 'questions: [',
    'questions: [{expect: [a.md]}]',
    'questions: [{id: q, question: where, expect: [a.md, a.md]}]',
])
def test_invalid_question_files_report_clean_errors(tmp_path, capsys, content):
    path = tmp_path / 'questions.yaml'
    path.write_text(content)
    assert cli.main(['eval', '--questions', str(path), '--baseline-only']) == 1
    assert 'Traceback' not in capsys.readouterr().out
