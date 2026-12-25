"""The `python -m app.rag.ask` command: a question in, an answer with its pages out.

No database and no model needed: search, the embedder and the model are fakes.
"""

from contextlib import asynccontextmanager

import pytest

from app.agent.providers import SetupError
from app.rag import ask
from app.rag.ask import main, parse_args
from app.rag.prompt import NOT_FOUND
from app.rag.search import CANDIDATES, DEFAULT_K, HybridHit
from tests.helpers import FakeModels, model_says

PENALTY = HybridHit("guide.pdf", 12, 2, "Penalties", 0.03, 1, 1)
LOTTERY = HybridHit("guide.pdf", 5, 0, "Lotteries", 0.02, 2, 2)
RENT = HybridHit("guide.pdf", 13, 0, "10% on rent", 0.01, 3, 3)


class FakeEngine:
    """Stands in for the database: hands out a connection nobody uses."""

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
        return [3.69 if "rent" in text else -4.5 for text in texts]


def must_not_load():
    pytest.fail("this model was loaded, but nobody needed it")


@pytest.fixture
def fakes(monkeypatch):
    """Everything around the command is fake. Tests change fakes.reply and read the rest."""

    class Fakes:
        reply = "10% on rent [3]."
        asked_for: list[int]
        models: FakeModels

    fakes = Fakes()
    fakes.asked_for = []

    async def fake_hybrid_search(conn, question, query_vector, model, k):
        fakes.asked_for.append(k)
        return [PENALTY, LOTTERY, RENT]

    @asynccontextmanager
    async def fake_open_models(provider, settings):
        fakes.models = FakeModels([model_says(fakes.reply)])
        yield fakes.models, f"{provider}-model"

    monkeypatch.setattr(ask, "engine", FakeEngine())
    monkeypatch.setattr(ask, "BgeEmbedder", FakeEmbedder)
    monkeypatch.setattr(ask, "CrossEncoderReranker", must_not_load)
    monkeypatch.setattr(ask, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(ask, "open_models", fake_open_models)
    return fakes


def test_the_provider_comes_from_the_setting_unless_the_flag_says_otherwise():
    assert parse_args(["TDS", "on", "rent?"], "gemini").question == "TDS on rent?"
    assert parse_args(["hi"], "ollama").provider == "ollama"
    assert parse_args(["hi", "--provider", "gemini"], "ollama").provider == "gemini"
    assert parse_args(["hi"], "ollama").rerank is False


def test_the_answer_is_followed_by_its_real_page(fakes, capsys):
    assert main(["TDS on rent?", "--provider", "ollama"]) == 0

    printed = capsys.readouterr().out
    assert printed.index("10% on rent [3].") < printed.index("[3] guide.pdf, page 13")
    assert "page 12" not in printed  # sent to the model, but the answer didn't use it
    assert "ollama-model" in printed
    assert fakes.asked_for == [DEFAULT_K]


def test_when_there_is_no_answer_no_sources_are_listed(fakes, capsys):
    fakes.reply = NOT_FOUND

    assert main(["How do I cook biryani?"]) == 0

    printed = capsys.readouterr().out
    assert NOT_FOUND in printed
    assert "Sources" not in printed


def test_rerank_reads_20_candidates_and_the_numbers_follow_the_new_order(
    fakes, monkeypatch, capsys
):
    monkeypatch.setattr(ask, "CrossEncoderReranker", FakeReranker)
    fakes.reply = "10% on rent [1]."  # rent was 3rd; after reranking it's source 1

    assert main(["TDS on rent?", "--rerank"]) == 0

    assert fakes.asked_for == [CANDIDATES]
    assert "[1] guide.pdf, page 13" in capsys.readouterr().out


def test_a_missing_key_is_reported_before_anything_slow_loads(
    fakes, monkeypatch, capsys
):
    @asynccontextmanager
    async def no_key(provider, settings):
        raise SetupError("GEMINI_API_KEY is empty.")
        yield

    monkeypatch.setattr(ask, "open_models", no_key)
    monkeypatch.setattr(ask, "BgeEmbedder", must_not_load)

    assert main(["TDS on rent?"]) == 1
    assert "GEMINI_API_KEY is empty." in capsys.readouterr().err
