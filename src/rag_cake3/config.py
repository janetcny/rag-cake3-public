"""Configuration resolved from the environment, with project defaults."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Scope retrieval to the configured technical target.
# The demo uses 2201 as its example target identifier.
# Common documents are target-neutral.
IN_SCOPE_TARGETS = ("2201", "common")


@dataclass
class Config:
    cake3_root: Path = field(
        default_factory=lambda: Path(os.getenv("CAKE3_ROOT", str(Path.cwd() / "corpus")))
    )
    chroma_path: Path = field(default_factory=lambda: Path(os.getenv("RAG_INDEX_DIR", str(Path.cwd() / ".rag-cake3"))) / "chroma_db")
    collection_name: str = "cake3"

    # "numpy" holds the vectors in one array and scores them all per query, which
    # at a few thousand chunks is exact and fast and needs no service. "chroma"
    # swaps in ChromaDB for the same interface.
    vector_backend: str = os.getenv("VECTOR_BACKEND", "numpy")

    # Local by default: the corpus is bilingual and needs cross-lingual
    # retrieval, and a keyless index is reproducible by anyone cloning this.
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    generation_model: str = "claude-opus-4-6"

    # Chunking: split on `##`, descend to `###` when a section exceeds the ceiling.
    max_chunk_tokens: int = 1200
    min_chunk_tokens: int = 50

    top_k: int = 5

    # Reranking retrieves fanout * top_k candidates and reorders them. Its
    # ceiling is the base retriever's recall at that width.
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    rerank_fanout: int = 4

    enable_rerank: bool = os.getenv("ENABLE_RERANK", "1") != "0"

    enable_routing: bool = os.getenv("ENABLE_ROUTING", "0") == "1"
    routing_abstains: bool = True

    enable_optimization: bool = os.getenv("ENABLE_OPTIMIZATION", "0") == "1"
    optimization_reserve: int = int(os.getenv("OPTIMIZATION_RESERVE", "2"))

    @property
    def book_root(self) -> Path:
        return self.cake3_root / "book"

    def require_book(self) -> Path:
        book = self.book_root
        if not book.is_dir():
            raise FileNotFoundError(
                f"Corpus book directory not found at {book}. Set CAKE3_ROOT in .env."
            )
        return book


config = Config()
