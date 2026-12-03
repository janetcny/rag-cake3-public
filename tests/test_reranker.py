from rag_cake3.config import Config
from rag_cake3.retrieval import Hit
from rag_cake3.reranker import RerankingRetriever


class StubBase:
    """Returns hits in a fixed, deliberately wrong order."""

    def __init__(self, paths):
        self.paths = paths
        self.last_k = None

    def query(self, text, k=None, where=None):
        self.last_k = k
        return [
            Hit(text=f"body of {p}", metadata={"rel_path": p}, distance=0.1 * i)
            for i, p in enumerate(self.paths[: k or 5])
        ]


class StubReranker:
    """Scores by position in a target order, so the expected result is known."""

    def __init__(self, preferred):
        self.preferred = preferred
        self.name = "stub"

    def score(self, query, documents):
        """Documents arrive with their path and heading trail prepended, so
        match on containment rather than equality."""
        out = []
        for doc in documents:
            rank = next(
                (i for i, p in enumerate(self.preferred) if p in doc), None
            )
            out.append(float(len(self.preferred) - rank) if rank is not None else 0.0)
        return out


CFG = Config(top_k=3)


def test_reranking_reorders_the_candidate_set():
    base = StubBase(["a.md", "b.md", "c.md", "d.md"])
    reranker = StubReranker(["body of c.md", "body of a.md", "body of b.md"])

    hits = RerankingRetriever(base, reranker, fanout=4, cfg=CFG).query("q", k=3)
    assert [h.rel_path for h in hits] == ["c.md", "a.md", "b.md"]


def test_it_retrieves_fanout_times_k_from_the_base():
    """Reranking cannot recover what retrieval never surfaced."""
    base = StubBase([f"{i}.md" for i in range(40)])
    RerankingRetriever(base, StubReranker([]), fanout=4, cfg=CFG).query("q", k=5)
    assert base.last_k == 20


def test_it_returns_exactly_k_results():
    base = StubBase([f"{i}.md" for i in range(40)])
    hits = RerankingRetriever(base, StubReranker([]), fanout=4, cfg=CFG).query("q", k=5)
    assert len(hits) == 5


def test_empty_base_result_yields_empty_without_calling_the_model():
    class Empty:
        def query(self, text, k=None, where=None):
            return []

    class Exploding:
        name = "boom"

        def score(self, query, documents):
            raise AssertionError("should not be called")

    assert RerankingRetriever(Empty(), Exploding(), cfg=CFG).query("q") == []


def test_scores_are_normalised_to_the_reported_scale():
    base = StubBase(["a.md", "b.md", "c.md"])
    reranker = StubReranker(["body of a.md", "body of b.md", "body of c.md"])

    hits = RerankingRetriever(base, reranker, fanout=4, cfg=CFG).query("q", k=3)
    assert hits[0].similarity == 1.0
    assert all(0.0 <= h.similarity <= 1.0 for h in hits)


def test_the_reranker_scores_the_heading_trail_not_the_bare_body():
    """Scoring the body alone cost 7 points of hit rate and 0.08 MRR."""
    scored: list[str] = []

    class Capturing:
        name = "capture"

        def score(self, query, documents):
            scored.extend(documents)
            return [1.0] * len(documents)

    class WithTrail:
        def query(self, text, k=None, where=None):
            return [
                Hit(
                    text="body",
                    metadata={
                        "rel_path": "handbook/2201/vector/add.md",
                        "heading_trail": "逐元素加法 › §1 · CONTRACT",
                    },
                    distance=0.1,
                )
            ]

    RerankingRetriever(WithTrail(), Capturing(), cfg=CFG).query("q", k=1)
    assert "逐元素加法" in scored[0]
    assert "handbook/2201/vector/add.md" in scored[0]
    assert "body" in scored[0]


def test_metadata_filter_is_passed_through_to_the_base():
    class Recording(StubBase):
        def query(self, text, k=None, where=None):
            self.last_where = where
            return super().query(text, k, where)

    base = Recording(["a.md"])
    RerankingRetriever(base, StubReranker([]), cfg=CFG).query(
        "q", k=1, where={"target": "2201"}
    )
    assert base.last_where == {"target": "2201"}
