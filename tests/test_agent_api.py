"""Step 5 target: POST /agent/ask streams the agent's steps as Server-Sent Events.
Make these pass by writing app/agent/router.py (plus ask_stream in loop.py and providers.py).

No real model here: the get_models dependency is swapped for a FakeModels. The test client
collects the whole stream before we read it, so these tests check WHAT is sent and in which
order. That each event leaves as soon as it is ready is checked on ask_stream in
test_agent_loop.py, and by hand with curl -N.
"""
import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from google.genai import errors as genai_errors
from httpx import ASGITransport, AsyncClient, Response

from app.agent.router import UNEXPECTED, get_models
from app.core.config import get_settings
from app.core.db import get_session
from app.main import app
from tests.helpers import FakeModels, gemini_error, make_settings, model_asks_for, model_says

MODEL = "test-model"
URL = "/agent/ask"


def sse_events(response: Response) -> list[tuple[str, dict[str, Any]]]:
    """The stream as (event, data) pairs. Lines starting with ":" are comments, like keep-alive pings."""
    events = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if not line.startswith(":"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def use_session(session: Any) -> None:
    async def given_session() -> AsyncIterator[Any]:
        yield session

    app.dependency_overrides[get_session] = given_session


def use_fake_model(fake: FakeModels) -> None:
    async def fake_models() -> AsyncIterator[tuple[FakeModels, str]]:
        yield fake, MODEL

    app.dependency_overrides[get_models] = fake_models


def use_settings(**overrides: Any) -> None:
    app.dependency_overrides[get_settings] = lambda: make_settings(**overrides)


@pytest.fixture(autouse=True)
def no_database() -> Iterator[None]:
    """No database unless a test asks for one: the fake models below only ask for made-up tools."""
    use_session(None)
    yield
    app.dependency_overrides.clear()


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


async def ask(client: AsyncClient, question: str = "Where did my money go?") -> Response:
    return await client.post(URL, json={"question": question})


# --- the happy path ----------------------------------------------------------------------


async def test_tool_calls_stream_first_then_the_answer(client):
    use_fake_model(FakeModels([model_asks_for(("delete_everything", {})), model_says("Sorry, I only read spending.")]))

    response = await ask(client)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response)
    assert [name for name, _ in events] == ["tool", "answer"]
    tool = events[0][1]
    assert (tool["name"], tool["args"]) == ("delete_everything", {})
    assert "unknown tool" in tool["result"]["error"]
    assert events[1][1] == {"text": "Sorry, I only read spending.", "steps": 2, "model": MODEL}


async def test_the_question_reaches_the_model_with_outer_spaces_trimmed(client):
    fake = FakeModels([model_says("Hi!")])
    use_fake_model(fake)

    await ask(client, question="  hi there  ")

    assert fake.requests[0]["contents"][0].parts[0].text == "hi there"


async def test_an_answer_with_line_breaks_arrives_in_one_piece(client):
    use_fake_model(FakeModels([model_says("Food: ₹300.\nTransport: ₹100.")]))

    response = await ask(client)

    assert sse_events(response) == [("answer", {"text": "Food: ₹300.\nTransport: ₹100.", "steps": 1, "model": MODEL})]


# --- bad questions are refused before they cost anything -----------------------------------


@pytest.mark.parametrize(
    "body",
    [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 501}],
    ids=["missing", "empty", "only-spaces", "too-long"],
)
async def test_a_missing_blank_or_too_long_question_gets_422_and_never_reaches_the_model(client, body):
    fake = FakeModels([])
    use_fake_model(fake)

    response = await client.post(URL, json=body)

    assert response.status_code == 422
    assert fake.requests == []


async def test_a_question_of_500_characters_is_still_accepted(client):
    use_fake_model(FakeModels([model_says("Hi!")]))

    response = await ask(client, question="x" * 500)

    assert response.status_code == 200


# --- when something goes wrong -------------------------------------------------------------


async def test_a_known_failure_mid_answer_becomes_an_error_event_that_says_what_to_do(client):
    quota_used_up = gemini_error(genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED", "Quota exceeded")
    use_fake_model(FakeModels([model_asks_for(("delete_everything", {})), quota_used_up]))

    response = await ask(client)

    assert response.status_code == 200  # it went out with the first event, before the failure
    events = sse_events(response)
    assert [name for name, _ in events] == ["tool", "error"]
    assert "quota" in events[1][1]["message"]


async def test_a_bug_mid_answer_is_logged_but_its_details_never_reach_the_client(client, caplog):
    bug = RuntimeError("internal detail: SELECT * FROM transactions")
    use_fake_model(FakeModels([bug]))

    with caplog.at_level(logging.ERROR):
        response = await ask(client)

    assert sse_events(response) == [("error", {"message": UNEXPECTED})]
    assert "internal detail" not in response.text
    logged = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(logged) == 1
    assert logged[0].exc_info is not None and logged[0].exc_info[1] is bug  # with its traceback, for us


async def test_without_a_gemini_key_the_request_gets_503_before_any_streaming(client):
    use_settings(llm_provider="gemini", gemini_api_key="")

    response = await ask(client)

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


async def test_the_llm_provider_setting_picks_the_model(client):
    # The real Ollama adapter, pointed at a port where nothing listens. With no Gemini key,
    # picking Gemini by mistake would give a 503 instead of this error event.
    use_settings(llm_provider="ollama", ollama_url="http://127.0.0.1:9", gemini_api_key="")

    response = await ask(client)

    assert response.status_code == 200
    events = sse_events(response)
    assert [name for name, _ in events] == ["error"]
    assert "ollama serve" in events[0][1]["message"]


# --- the whole trip with real numbers (needs Docker) ---------------------------------------


@pytest.mark.integration
async def test_real_numbers_from_the_database_reach_the_stream(client, jan_2031_session):
    use_session(jan_2031_session)
    use_fake_model(
        FakeModels([model_asks_for(("spend_by_category", {"month": "2031-01"})), model_says("You spent ₹400.")])
    )

    response = await ask(client, question="Where did my money go in January 2031?")

    events = sse_events(response)
    assert [name for name, _ in events] == ["tool", "answer"]
    assert events[0][1]["result"]["total_spent"] == "400.00"
    assert events[1][1]["text"] == "You spent ₹400."
