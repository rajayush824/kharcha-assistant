"""Finding chunks without freezing other requests.

Tests find_sources in app/rag/sources.py. The database, the search and the embedder are fakes.
"""

import asyncio
import threading
import time
from contextlib import asynccontextmanager

import pytest

from app.rag import sources
from app.rag.search import HybridHit
from app.rag.sources import find_sources

RENT = HybridHit("guide.pdf", 13, 0, "10% on rent", 0.03, 1, 1)
VECTOR = [1.0, 0.0]


class FakeEngine:
    """Counts the open database connections."""

    open_connections = 0

    @asynccontextmanager
    async def connect(self):
        self.open_connections += 1
        try:
            yield "the connection"
        finally:
            self.open_connections -= 1


class FakeEmbedder:
    """Takes a moment, like the real model, and remembers where it ran."""

    name = "fake-model"

    def __init__(self, engine: FakeEngine) -> None:
        self._engine = engine
        self.questions: list[str] = []
        self.thread: int | None = None
        self.connections_while_embedding: int | None = None

    def embed_query(self, question):
        self.questions.append(question)
        self.thread = threading.get_ident()
        self.connections_while_embedding = self._engine.open_connections
        time.sleep(0.1)  # blocking on purpose
        return VECTOR


@pytest.fixture
def engine(monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(sources, "engine", fake)
    return fake


@pytest.fixture
def embedder(engine):
    return FakeEmbedder(engine)


@pytest.fixture
def searches(engine, monkeypatch):
    """What hybrid_search was called with, and how many connections were open then."""
    calls = []

    async def fake_hybrid_search(conn, question, query_vector, embedding_model, k=5):
        await asyncio.sleep(0)
        calls.append(
            (conn, question, query_vector, embedding_model, k, engine.open_connections)
        )
        return [RENT]

    monkeypatch.setattr(sources, "hybrid_search", fake_hybrid_search)
    return calls


async def test_the_question_is_embedded_and_searched(embedder, searches):
    assert await find_sources("TDS on rent?", embedder) == [RENT]

    assert embedder.questions == ["TDS on rent?"]
    [(conn, question, vector, model, k, _open)] = searches
    assert (conn, question, vector) == ("the connection", "TDS on rent?", VECTOR)
    assert (model, k) == ("fake-model", 5)


async def test_embedding_runs_in_another_thread(embedder, searches):
    await find_sources("TDS on rent?", embedder)

    assert embedder.thread != threading.get_ident()


async def test_other_requests_keep_moving_while_a_question_is_embedded(
    embedder, searches
):
    ticks = 0

    async def other_requests():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.005)
            ticks += 1

    others = asyncio.create_task(other_requests())
    await find_sources("TDS on rent?", embedder)
    others.cancel()

    assert ticks >= 3  # 0 or 1 if the event loop was frozen for the whole 0.1 s


async def test_no_database_connection_is_held_while_embedding(
    embedder, searches, engine
):
    # The pool has few connections. One that waits for the CPU is one nobody else can use.
    await find_sources("TDS on rent?", embedder)

    assert embedder.connections_while_embedding == 0
    assert searches[0][-1] == 1  # open during the search
    assert engine.open_connections == 0  # and given back afterwards


async def test_an_embedder_error_is_not_hidden(embedder, searches, monkeypatch):
    def broken(question):
        raise RuntimeError("model broke")

    monkeypatch.setattr(embedder, "embed_query", broken)

    with pytest.raises(RuntimeError, match="model broke"):
        await find_sources("TDS on rent?", embedder)
    assert searches == []
