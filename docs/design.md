# Design and release boundaries

The main idea is to make retrieval inspectable and measurable: retain document provenance, compare a keyword baseline with learned retrieval, then evaluate whether optional ranking and routing help.

Exact search is appropriate for small corpora and offers a simple reference implementation. It trades linear query work for predictable behavior. A learned reranker cannot recover evidence absent from its candidate set. A target filter is a correctness constraint, not merely a ranking preference.

The offline demo uses original synthetic documents and deterministic lexical vectors. It establishes component wiring and source attribution, not bilingual semantic performance. The five retained workshop lessons also use explicitly labelled teaching doubles and temporary data.

## Preparation changes

Removed private-corpus excerpts, captured prompts, generated kernel/build trees, historical experiment launchers, and corpus-specific evaluation artifacts from the candidate tree. Seven historical notebook lessons and their tightly coupled audit/manifest machinery depended on those artifacts; five reusable lessons and their helpers remain. The removed material remains in the private repository's history for its owner.

**Publication boundary:** deleting files from the current tree does not remove them from Git history. Do not make the existing history public. A public release needs a reviewed, fresh-history export of the clean candidate tree. This preparation does not change visibility or rewrite history.

## Validation scope

Core unit tests and the demo can run without model downloads or paid services. The Chroma-specific tests require the optional database dependency. Notebook tests require the lightweight workshop dependencies. Real models, service calls, and device execution are separate checks and must not be inferred from synthetic tests.
