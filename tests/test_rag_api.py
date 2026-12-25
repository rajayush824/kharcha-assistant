"""POST /rag/ask: a tax question in, an answer with its pages out.

No database and no model: find_sources is replaced here (it has its own tests in
test_rag_sources.py), and the dependencies are swapped for fakes.
"""

import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from google.genai import errors as genai_errors
from httpx import ASGITransport, AsyncClient

from app.agent.router import get_models
from app.core.config import get_settings
from app.main import app
from app.rag import router
from app.rag.prompt import NOT_FOUND
from app.rag.router import get_embedder
from app.rag.search import HybridHit
from tests.helpers import FakeModels, gemini_error, make_settings, model_says

PENALTY = HybridHit("guide.pdf", 12, 2, "Penalties", 0.03, 1, 1)
RENT = HybridHit("guide.pdf", 13, 0, "10% on rent", 0.02, 2, 2)


@pytest.fixture
def use_model():
    """Answer with these scripted replies instead of a real model."""

    def use(*replies) -> FakeModels:
        fake = FakeModels(list(replies))
        app.dependency_overrides[get_models] = lambda: (fake, "test-model")
        return fake

    app.dependency_overrides[get_embedder] = lambda: "the embedder"
    yield use
    app.dependency_overrides.clear()


@pytest.fixture
def found(monkeypatch):
    """What the search finds. Tests can change the list."""
    hits = [PENALTY, RENT]

    async def fake_find_sources(question, embedder):
        assert embedder == "the embedder"
        return hits

    monkeypatch.setattr(router, "find_sources", fake_find_sources)
    return hits


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


async def test_the_answer_comes_with_the_pages_it_used(client, use_model, found):
    use_model(model_says("10% on rent for land [2]."))

    response = await client.post("/rag/ask", json={"question": "TDS on rent?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "10% on rent for land [2].",
        "sources": [{"number": 2, "filename": "guide.pdf", "page": 13}],
        "model": "test-model",
    }


async def test_no_answer_is_a_normal_reply_without_sources(client, use_model, found):
    use_model(model_says(NOT_FOUND))

    response = await client.post("/rag/ask", json={"question": "Biryani?"})

    assert response.status_code == 200
    assert (response.json()["answer"], response.json()["sources"]) == (NOT_FOUND, [])


@pytest.mark.parametrize("body", [{}, {"question": "   "}, {"question": "x" * 501}])
async def test_a_bad_question_is_refused_before_it_costs_anything(
    client, use_model, found, body
):
    fake = use_model()

    response = await client.post("/rag/ask", json=body)

    assert response.status_code == 422
    assert fake.requests == []


async def test_a_known_failure_is_a_503_that_says_what_to_do(client, use_model, found):
    use_model(gemini_error(genai_errors.ServerError, 503, "UNAVAILABLE", "overloaded"))

    response = await client.post("/rag/ask", json={"question": "TDS on rent?"})

    assert response.status_code == 503
    assert "Gemini is busy or down" in response.text


async def test_a_missing_key_is_reported_before_the_embedder_loads(client, monkeypatch):
    loaded = []
    monkeypatch.setattr(router, "BgeEmbedder", lambda: loaded.append("loaded"))
    monkeypatch.setattr(router, "_embedder", None)
    app.dependency_overrides[get_settings] = lambda: make_settings(
        llm_provider="gemini", gemini_api_key=""
    )
    try:
        response = await client.post("/rag/ask", json={"question": "TDS on rent?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.text
    assert loaded == []


# --- loading the embedder ------------------------------------------------------------------


def test_the_embedder_loads_once_even_when_the_first_requests_come_together(
    monkeypatch,
):
    loads = []

    class SlowToLoad:
        def __init__(self):
            loads.append(threading.get_ident())
            time.sleep(0.05)

    monkeypatch.setattr(router, "BgeEmbedder", SlowToLoad)
    monkeypatch.setattr(router, "_embedder", None)

    with ThreadPoolExecutor(5) as pool:
        embedders = list(pool.map(lambda _: get_embedder(), range(5)))

    assert len(loads) == 1
    assert len({id(embedder) for embedder in embedders}) == 1


def test_loading_happens_in_a_thread():
    # FastAPI runs a plain def dependency in its thread pool. As async def, loading would
    # freeze every request for about 3 seconds.
    assert not inspect.iscoroutinefunction(get_embedder)
