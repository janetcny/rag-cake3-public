from pathlib import Path

import pytest

from rag_cake3.config import config
from rag_cake3.loader import _classify, load_documents

@pytest.mark.parametrize(
    "rel,expected",
    [
        ("README.md", ("root", "common", None)),
        ("handbook/2201/vector/vector.add.capi.f16.md", ("handbook", "2201", "vector")),
        ("handbook/2201/README.md", ("handbook", "2201", None)),
        ("cookbook/2201/paradigm-map.md", ("cookbook", "2201", None)),
        ("databook/DB-1-targets.md", ("databook", "common", None)),
    ],
)
def test_classify(rel, expected):
    assert _classify(Path(rel)) == expected


@pytest.fixture
def docs(tmp_path):
    from rag_cake3.config import Config
    pages = {
        "README.md": "# Guide\n\nSynthetic guide.",
        "api/2201/vector/add.md": "# Add\n\nSynthetic addition.",
        "api/9999/vector/add.md": "# Other target\n\nExcluded.",
        "databook/common/targets.md": '---\ntargets: ["2201", "9999"]\n---\n# Targets\n\nSynthetic target-neutral entry.',
        "_meta/notes.md": "# Excluded\n\nBookkeeping.",
    }
    for relative, text in pages.items():
        path = tmp_path / "book" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return load_documents(Config(cake3_root=tmp_path))


def test_only_in_scope_targets_are_loaded(docs):
    assert {d.target for d in docs} <= {"2201", "common"}


def test_multi_target_files_stay_target_neutral(docs):
    """A databook table covering both targets belongs to neither directory."""
    both = [d for d in docs if len(d.declared_targets) > 1]
    assert both, "expected files declaring several targets"
    assert all(d.target == "common" for d in both)


def test_meta_directories_are_excluded(docs):
    assert not any("_meta" in d.rel_path for d in docs)


def test_documents_carry_text_and_title(docs):
    assert all(d.text.strip() for d in docs)
    assert all(d.title for d in docs)


def test_guides_are_distinguished_from_entries(docs):
    kinds = {d.kind for d in docs}
    assert kinds == {"guide", "entry"}
    guides = {Path(d.rel_path).stem for d in docs if d.kind == "guide"}
    assert guides <= {"README", "NAV"}
