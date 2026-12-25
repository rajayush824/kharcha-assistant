"""Put search results in a better order with a slower, more careful model.

    search:  the question and each chunk become vectors separately → fast, a bit rough
    rerank:  a model reads the question and one chunk together → slow, more precise

So search picks about 20 candidates out of all the chunks, and rerank orders only those.
"""

from collections.abc import Sequence
from typing import Protocol


class HasContent(Protocol):
    """Anything with a text to read: a SearchHit, a KeywordHit or a HybridHit."""

    @property
    def content(self) -> str: ...


class Reranker(Protocol):
    """What rerank needs from a model. The tests pass a small fake instead."""

    def score(self, question: str, texts: list[str]) -> list[float]:
        """One score per text, in the same order. Bigger = answers the question better."""
        ...


def rerank(
    question: str, hits: Sequence[HasContent], reranker: Reranker, k: int
) -> list[tuple[HasContent, float]]:
    """The k hits that answer the question best, best first, with their scores.

    Scores can be negative; only their order matters. Tied hits keep the order they came
    in. No hits gives [] without asking the reranker. Raises ValueError if k is below 1.
    """
    if k < 1:
        raise ValueError(f"k must be 1 or more, got {k}")
    if not hits:
        return []

    # One call with all the texts: much faster than one call per text.
    scores = reranker.score(question, [hit.content for hit in hits])

    # strict=True: an error, not lost hits, if the model gives too few or too many scores.
    scored = list(zip(hits, scores, strict=True))

    # sorted keeps tied hits in the order they came in. Cut to k only after sorting: the
    # best hit may be the last one.
    return sorted(scored, key=lambda pair: pair[1], reverse=True)[:k]
