"""Run the retrieval/evaluation path on original, synthetic teaching documents.

The lexical vectors below are deterministic test doubles, not semantic models.
No model download, private corpus, network call, or API key is needed.
"""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .baseline import BM25Retriever
from .chunker import chunk_documents
from .config import Config
from .evaluate import Question, evaluate, summarize
from .loader import load_documents
from .numpy_store import build_index

DOCUMENTS = {
    "guide/common/addition.md": "# Addition 加法\n\n## Vector inputs\nAdd two input vectors element by element. The result contains their sums. This is synthetic teaching prose, not hardware guidance.\n",
    "guide/common/normalization.md": "# Normalization 归一化\n\n## Stable scaling\nNormalize a vector by dividing each value by the vector norm. A zero norm requires an explicit policy. This is synthetic teaching prose, not hardware guidance.\n",
    "guide/common/memory.md": "# Memory 内存\n\n## Buffer reuse\nReuse a memory buffer only after its consumer has finished reading. Synchronization establishes this ordering. This is synthetic teaching prose, not hardware guidance.\n",
    "guide/9999/addition.md": "# Out-of-scope addition\n\nThis target is intentionally excluded from the demonstration.\n",
}


class LexicalDemoEmbedder:
    """Normalized hashed token counts; useful for plumbing, not model claims."""

    name = "synthetic-lexical-demo-v1"
    dimension = 256

    def embed_query(self, text):
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in re.findall(r"\w+", text.lower()):
            index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % self.dimension
            vector[index] += 1
        norm = np.linalg.norm(vector)
        return (vector / norm if norm else vector).tolist()

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def run_demo():
    with TemporaryDirectory(prefix="rag-demo-") as directory:
        root = Path(directory)
        for relative, body in DOCUMENTS.items():
            path = root / "book" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
        cfg = Config(cake3_root=root, chroma_path=root / "index" / "chroma", min_chunk_tokens=1)
        docs = load_documents(cfg)
        chunks = chunk_documents(docs, cfg)
        vector = build_index(chunks, LexicalDemoEmbedder(), cfg)
        questions = [
            Question("addition", "add input vectors", ["guide/common/addition.md"], [], None),
            Question("normalization", "normalize zero norm", ["guide/common/normalization.md"], [], None),
            Question("memory", "memory buffer consumer", ["guide/common/memory.md"], [], None),
        ]
        result = {"scope": "synthetic plumbing demonstration; not a semantic-quality benchmark", "documents": len(docs), "chunks": len(chunks), "runs": {}}
        for name, retriever in [("BM25", BM25Retriever(chunks)), ("lexical vectors", vector)]:
            scores = evaluate(retriever, questions, k=1)
            result["runs"][name] = {"summary": str(summarize(scores, 1)), "top_sources": [r.retrieved[0] if r.retrieved else None for r in scores]}
        return result


def main():
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
