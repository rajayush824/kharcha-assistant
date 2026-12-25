"""Reranking search results.

Tests rerank in app/rag/rerank.py. No database and no real model needed: a fake one gives each text a score we choose.
"""

import pytest

from app.rag.rerank import rerank
from app.rag.search import HybridHit

QUESTION = "What is the TDS rate on rent?"


class FakeReranker:
    """Gives each text the score we chose, and remembers what it was asked."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, question: str, texts: list[str]) -> list[float]:
        self.calls.append((question, texts))
        return [self.scores[text] for text in texts]


def hit(page: int, content: str) -> HybridHit:
    return HybridHit("guide.pdf", page, 0, content, 0.03, vector_rank=1, keyword_rank=1)


PENALTY = hit(12, "Penalty under Section 271C")
LOTTERY = hit(5, "30% on lottery winnings")
RENT = hit(13, "10% on rent for land and buildings")


def test_the_best_answer_moves_to_the_top():
    # A real case from the TDS guide: the rent chunk is found, but not first.
    model = FakeReranker(
        {PENALTY.content: 1.5, LOTTERY.content: 0.2, RENT.content: 7.0}
    )

    result = rerank(QUESTION, [PENALTY, LOTTERY, RENT], model, k=3)

    assert result == [(RENT, 7.0), (PENALTY, 1.5), (LOTTERY, 0.2)]


def test_only_the_best_k_are_returned():
    model = FakeReranker(
        {PENALTY.content: 1.5, LOTTERY.content: 0.2, RENT.content: 7.0}
    )

    # RENT comes last in the input: cutting to k before scoring would lose it.
    assert rerank(QUESTION, [PENALTY, LOTTERY, RENT], model, k=1) == [(RENT, 7.0)]


def test_k_bigger_than_the_number_of_hits_returns_them_all():
    model = FakeReranker({PENALTY.content: 1.0, RENT.content: 2.0})

    assert len(rerank(QUESTION, [PENALTY, RENT], model, k=5)) == 2


def test_negative_scores_are_fine():
    model = FakeReranker({PENALTY.content: -9.0, LOTTERY.content: -11.0})

    result = rerank(QUESTION, [LOTTERY, PENALTY], model, k=2)

    assert result == [(PENALTY, -9.0), (LOTTERY, -11.0)]


def test_ties_keep_the_order_the_hits_came_in():
    model = FakeReranker(
        {PENALTY.content: 1.0, LOTTERY.content: 1.0, RENT.content: 1.0}
    )

    result = rerank(QUESTION, [RENT, LOTTERY, PENALTY], model, k=3)

    assert [found for found, _ in result] == [RENT, LOTTERY, PENALTY]


def test_the_model_is_asked_once_with_all_the_texts():
    # One call with 20 texts is much faster than 20 calls with one text.
    model = FakeReranker({PENALTY.content: 1.0, RENT.content: 2.0})

    rerank(QUESTION, [PENALTY, RENT], model, k=2)

    assert model.calls == [(QUESTION, [PENALTY.content, RENT.content])]


def test_no_hits_gives_nothing_and_never_asks_the_model():
    model = FakeReranker({})

    assert rerank(QUESTION, [], model, k=5) == []
    assert model.calls == []


@pytest.mark.parametrize("bad_k", [0, -1])
def test_k_below_1_is_refused(bad_k):
    model = FakeReranker({RENT.content: 1.0})

    with pytest.raises(ValueError, match="k"):
        rerank(QUESTION, [RENT], model, k=bad_k)


def test_the_hits_given_are_not_changed():
    hits = [PENALTY, RENT]
    model = FakeReranker({PENALTY.content: 1.0, RENT.content: 2.0})

    rerank(QUESTION, hits, model, k=2)

    assert hits == [PENALTY, RENT]


def test_a_model_that_skips_a_text_is_an_error_not_a_lost_hit():
    class OneScoreShort:
        def score(self, question: str, texts: list[str]) -> list[float]:
            return [1.0] * (len(texts) - 1)

    with pytest.raises(ValueError, match="shorter"):
        rerank(QUESTION, [PENALTY, RENT], OneScoreShort(), k=2)
