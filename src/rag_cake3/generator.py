"""Answer a question from retrieved cake3 sections using Claude."""

from dataclasses import dataclass

from .config import Config, config
from .retrieval import Hit, Retriever

SYSTEM_PROMPT = """\
You answer questions about writing Ascend NPU kernels, using excerpts from \
cake3, an evidence-tiered kernel reference.

Rules:

1. Answer only from the excerpts provided. If they do not contain enough to \
answer, say so and state what is missing. Do not fill gaps from general \
knowledge about other accelerators — CUDA habits in particular mislead here.

2. Cite the source path for every claim, as `[path]`.

3. cake3 holds that a fact established on one NPU target says nothing about \
another. Never carry a claim from one target to a question about a different \
one. If the excerpts only cover a different target than the question asks \
about, say that rather than answering.

4. Excerpts carry an evidence floor. `UN` means unconfirmed — the claim has not \
been verified on hardware. When an answer rests on unconfirmed material, say so \
in one line at the end. Do not present an unconfirmed claim as established.

5. The excerpts are partly in Chinese. Answer in the language the question was \
asked in, quoting identifiers and code verbatim.\
"""


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, 1):
        meta = hit.metadata
        header = (
            f"[{i}] {hit.rel_path}\n"
            f"    section: {hit.heading_trail}\n"
            f"    target: {meta.get('target', '?')}  "
            f"evidence: {meta.get('evidence_floor', 'unstated')}"
        )
        blocks.append(f"{header}\n\n{hit.text}")
    return "\n\n---\n\n".join(blocks)


@dataclass
class Answer:
    text: str
    hits: list[Hit]

    @property
    def sources(self) -> list[str]:
        seen: dict[str, None] = {}
        for hit in self.hits:
            seen.setdefault(hit.rel_path, None)
        return list(seen)


class Generator:
    def __init__(self, store: Retriever, cfg: Config = config):
        import anthropic

        self.store = store
        self.cfg = cfg
        self._client = anthropic.Anthropic()

    def answer(
        self,
        question: str,
        k: int | None = None,
        target: str | None = None,
        max_tokens: int = 2048,
    ) -> Answer:
        where = {"target": target} if target else None
        hits = self.store.query(question, k=k, where=where)

        if not hits:
            return Answer("Nothing in the indexed corpus matches that.", [])

        message = self._client.messages.create(
            model=self.cfg.generation_model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Excerpts:\n\n{format_context(hits)}\n\n"
                        f"---\n\nQuestion: {question}"
                    ),
                }
            ],
        )
        text = "".join(b.text for b in message.content if b.type == "text")
        return Answer(text, hits)
