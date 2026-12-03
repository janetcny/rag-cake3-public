# RAG Cake3 — Evidence-aware retrieval

A Python retrieval pipeline for technical Markdown: preserve source and target metadata while chunking, compare lexical and vector retrieval, and evaluate results before adding generation.

**Showcase focus:** retrieval engineering and honest evaluation. The project separates document loading, chunking, embeddings, storage, reranking, and answer generation behind small interfaces. Optional routing and query decomposition remain experimental.

## Run the standalone demo

Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m rag_cake3.demo
python -m pytest -q
```

On Windows, activate with `.venv\Scripts\activate`. Dependency installation needs internet access; the demo itself is offline and needs no credentials, NPU, model downloads, or private corpus.

The demo creates three original teaching documents and one excluded-target document in a temporary directory, then runs the real loader, chunker, NumPy index, BM25 baseline, and evaluation code. It prints top source paths and hit-rate/recall/MRR summaries. Its hashed lexical vectors are a **test double**, not a learned embedding model: perfect scores on three intentionally simple queries are a plumbing check, not evidence of semantic retrieval quality.

## Architecture

```text
Markdown + metadata → target filter → section-aware chunks
                                      ↓
                         embed → NumPy / optional Chroma
                                      ↓
query → retrieve → optional rerank → source-attributed context
                  ↓                          ↓
           hit / recall / MRR       optional hosted generation
```

- **Chunking:** retains heading trails and complete fenced code blocks; source metadata survives retrieval.
- **Scope:** directory-based target filtering prevents mixing unrelated hardware contexts.
- **Storage:** exact NumPy search for small corpora, with atomic persistence and embedding-model identity checks; optional Chroma backend.
- **Evaluation:** BM25 includes CJK bigrams; compare configurations against expected source documents. Document-level relevance is a proxy, not proof an answer is correct.
- **Reranking:** a separate cross-encoder stage; candidate recall limits what it can recover.
- **Generation:** builds cited context for a hosted model. Unit tests and teaching clients do not establish live provider quality.

## Use your own shareable corpus

Provide `corpus/book/<section>/<target>/<entry>.md`; supported default targets are `2201` and `common`. The numeric target is a routing label, not a hardware certification. Set `CAKE3_ROOT` to the directory containing `book/`.

```bash
python -m pip install -e '.[models]'
export CAKE3_ROOT=/absolute/path/to/your/corpus
rag-cake3 index
rag-cake3 search 'how are buffers reused?' --no-rerank
```

Local embedding/reranking models download on first use and require additional memory and disk space. Defaults are BGE-M3 and BGE reranker v2 M3. Index and query must use the same embedding model. Optional extras: `[chroma]`, `[voyage]`, and `[generation]`; hosted integrations can incur charges and send selected content to their provider.

For evaluation, create a YAML file:

```yaml
questions:
  - id: buffer-reuse
    question: When can a buffer be reused?
    expect: [guide/common/buffers.md]
```

```bash
rag-cake3 eval --questions /path/to/questions.yaml --baseline-only
rag-cake3 eval --questions /path/to/questions.yaml --baseline --rerank
```

Keep API keys in your environment or an ignored `.env`. Never commit private corpora or retrieved context.

## Learn and inspect

- [Five retained offline notebook lessons](workshops/README.md): Python interfaces, document scope, embeddings, exact search, and generation contracts.
- [Design and limitations](docs/design.md): tradeoffs, test boundaries, and release provenance.
- `tests/`: unit coverage for core stages, stores, ranking wrappers, and the standalone demonstration.

## Results and limitations

The earlier project evaluated retrieval against an external private technical reference. That corpus, its excerpts, generated kernels, build artifacts, and historical reports are not part of this release tree. Historical corpus-specific percentages are intentionally not used as claims for this standalone demo.

Real embedding quality, live generation, optional Chroma integration, and downstream kernel correctness require separate evaluation in the intended environment. No benchmark improvement or NPU speedup is claimed here. The package name preserves project continuity; this repository is not an official CAKE or CANN distribution.
