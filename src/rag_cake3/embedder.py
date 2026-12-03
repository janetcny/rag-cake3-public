"""Turn chunk text into vectors.

The corpus mixes Chinese prose with English identifiers and Ascend C source, and
queries arrive in either language, so retrieval has to work across languages
rather than merely within several. The default model is chosen on that basis.

Embedders are interchangeable: indexing and querying must use the same one, so
the collection records which model built it and `store` refuses a mismatch.
"""

import os
from typing import Protocol, Sequence, runtime_checkable

DEFAULT_MODEL = "BAAI/bge-m3"

DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

_BLAS_THREAD_CAP = os.getenv("BLAS_THREAD_CAP", "128")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, _BLAS_THREAD_CAP)

# Several model families were trained with an instruction prefix on one or both
# sides of the pair, and omitting it costs retrieval quality silently — there is
# no error, only worse results. Matched longest-prefix-first.
MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    # (query prefix, document prefix)
    "intfloat/multilingual-e5": ("query: ", "passage: "),
    "intfloat/e5": ("query: ", "passage: "),
    "BAAI/bge-large-en": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-base-en": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-small-en": ("Represent this sentence for searching relevant passages: ", ""),
    # BGE-M3 and the paraphrase-multilingual family take no prefix.
    "BAAI/bge-m3": ("", ""),
}


def prefixes_for(model_name: str) -> tuple[str, str]:
    match = max(
        (key for key in MODEL_PREFIXES if model_name.startswith(key)),
        key=len,
        default=None,
    )
    return MODEL_PREFIXES[match] if match else ("", "")


@runtime_checkable
class Embedder(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    """Sentence-transformers model running on this machine.

    Needs no API key, which keeps the index reproducible for anyone cloning the
    repository.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
        device: str | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self.query_prefix, self.doc_prefix = prefixes_for(model_name)
        self._model = SentenceTransformer(model_name, device=device or DEVICE)
        self.dimension = self._model.get_sentence_embedding_dimension()

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
        )
        return [v.tolist() for v in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


class VoyageEmbedder:
    """Voyage AI hosted embeddings. Requires VOYAGE_API_KEY."""

    def __init__(self, model_name: str = "voyage-3", batch_size: int = 64):
        import voyageai

        self.name = model_name
        self.batch_size = batch_size
        self._client = voyageai.Client()
        self.dimension = 1024

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            result = self._client.embed(batch, model=self.name, input_type=input_type)
            out.extend(result.embeddings)
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


def get_embedder(name: str = DEFAULT_MODEL) -> Embedder:
    if name.startswith("voyage"):
        return VoyageEmbedder(name)
    return LocalEmbedder(name)
