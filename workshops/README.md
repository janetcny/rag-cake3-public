# Offline retrieval workshops

Five reusable lessons are retained from the original course:

| Notebook | Focus |
|---|---|
| `00_orientation_and_python.ipynb` | Python interfaces and retrieval contracts |
| `01_loading_documents.ipynb` | Metadata and target-scoped loading |
| `03_embedding_text.ipynb` | Embedding interfaces and normalized vectors |
| `04_numpy_index_and_search.ipynb` | Persistence, filtering and exact ranking |
| `07_generation.ipynb` | Context formatting and captured generation requests |

Numbering is preserved so existing lesson identities remain recognizable. Each lesson constructs its own synthetic corpus and uses guarded teaching clients. These are mechanism demonstrations, not learned-model or hardware evaluations. Saved notebook outputs have been cleared.

From the repository root:

```bash
python -m pip install -r workshops/requirements.txt
python -m pip install jupyterlab
python -m jupyterlab
python -m pytest workshops/test_helpers.py -q
python workshops/check_notebooks.py
```

Select the same environment's kernel. Exercises run with subprocess checks and reference solutions; inspect each notebook's setup and offline restrictions before modifying it. The local code is trusted teaching code, not a sandbox for hostile programs.

Corpus-dependent historical lessons and experiment launchers are excluded from this release. See [release boundaries](../docs/design.md). Full notebooks require their execution checks; helper tests alone are not notebook acceptance.
