"""The `python -m app.rag.evals` command.

No database and no model needed: search, both small models and the LLM are fakes. The metrics
are fakes too: they have their own tests in test_rag_metrics.py.
"""

from contextlib import asynccontextmanager

import pytest

from app.rag import evals
from app.rag.eval_cases import EvalCase
from app.rag.evals import main, parse_args
from app.rag.prompt import NOT_FOUND
from app.rag.search import HybridHit
from tests.helpers import FakeModels, model_says

RENT = EvalCase("TDS on rent?", evidence=r"10% on rent", answer=(r"\b10%",))
BIRYANI = EvalCase("How do I cook biryani?")

PENALTY = HybridHit("guide.pdf", 12, 2, "Penalties", 0.03, 1, 1)
RENT_RATE = HybridHit("guide.pdf", 13, 0, "10% on rent", 0.02, 2, 2)


class FakeEngine:
    @asynccontextmanager
    async def connect(self):
        yield None

    async def dispose(self):
        pass


class FakeEmbedder:
    name = "fake"

    def embed_query(self, question):
        return [1.0]


class FakeReranker:
    """Likes the text about rent, whatever the question."""

    def score(self, question, texts):
        return [1.0 if "rent" in text else -1.0 for text in texts]


@pytest.fixture
def fakes(monkeypatch):
    """Tests change fakes.hits and fakes.replies, then read fakes.models."""

    class Fakes:
        hits: list[HybridHit]
        replies: list[str]
        models: FakeModels

    fakes = Fakes()
    fakes.hits = [PENALTY, RENT_RATE]
    fakes.replies = ["It is 10% [2].", NOT_FOUND]

    async def search(conn, query, *rest):
        return fakes.hits

    async def every_chunk(conn, model):
        return [hit.content for hit in fakes.hits]

    @asynccontextmanager
    async def fake_open_models(provider, settings):
        fakes.models = FakeModels([model_says(reply) for reply in fakes.replies])
        yield fakes.models, f"{provider}-model"

    monkeypatch.setattr(evals, "CASES", (RENT, BIRYANI))
    monkeypatch.setattr(evals, "COVERED", (RENT,))
    monkeypatch.setattr(evals, "engine", FakeEngine())
    monkeypatch.setattr(evals, "BgeEmbedder", FakeEmbedder)
    monkeypatch.setattr(evals, "CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr(evals, "all_contents", every_chunk)
    for name in ("search_chunks", "keyword_search", "hybrid_search"):
        monkeypatch.setattr(evals, name, search)
    monkeypatch.setattr(evals, "open_models", fake_open_models)
    monkeypatch.setattr(evals, "hit_rate", lambda ranks, k: float(ranks[0] <= k))
    monkeypatch.setattr(evals, "mean_reciprocal_rank", lambda ranks: 1 / ranks[0])
    return fakes


def test_only_the_search_is_measured_unless_you_ask_for_answers():
    args = parse_args([], default_provider="ollama")

    assert (args.answers, args.rerank, args.provider) == (False, False, "ollama")
    assert parse_args(["--answers", "--rerank"], "gemini").rerank is True


def test_each_search_gets_a_row_with_its_own_numbers(fakes, capsys):
    assert main([]) == 0

    printed = capsys.readouterr().out
    # The right chunk is 2nd, and the reranker moves it to the top.
    assert "| hybrid | 0% | 100% | 100% | 0.50 |" in printed
    assert "| hybrid + rerank | 100% | 100% | 100% | 1.00 |" in printed
    assert not hasattr(fakes, "models")  # no LLM was opened


def test_each_answer_is_marked_and_counted(fakes, capsys):
    assert main(["--answers"]) == 0

    printed = capsys.readouterr().out
    assert "| TDS on rent? | pass |" in printed
    assert "covered by the guide: 1 of 1 passed" in printed
    assert "not covered: 1 of 1 passed" in printed


def test_a_failed_answer_is_shown_so_you_can_read_it(fakes, capsys):
    fakes.replies = ["It is 2% [1].", "Soak the rice [1]."]

    assert main(["--answers"]) == 0

    printed = capsys.readouterr().out
    assert "| TDS on rent? | wrong |" in printed
    assert "It is 2% [1]." in printed
    assert "| How do I cook biryani? | made up |" in printed
    assert "covered by the guide: 0 of 1 passed" in printed


def test_with_rerank_the_model_gets_the_reranked_order(fakes):
    fakes.replies = ["It is 10% [1].", NOT_FOUND]

    main(["--answers", "--rerank"])

    [turn] = fakes.models.requests[0]["contents"]
    assert turn.parts[0].text.index("10% on rent") < turn.parts[0].text.index("Penalt")


def test_a_question_whose_proof_is_in_no_chunk_stops_the_run(fakes, capsys):
    # Otherwise the search would look bad when really the test is out of date.
    fakes.hits = [PENALTY]

    assert main([]) == 1
    assert "TDS on rent?" in capsys.readouterr().err
