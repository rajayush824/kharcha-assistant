"""Step 4a target: the Ollama adapter. Make these pass by writing app/agent/ollama_client.py.

No real Ollama here: FakeOllama stands in for the server through httpx.MockTransport.
It records every request and answers with replies shaped like Ollama's real /api/chat ones.
"""
import json
import re
from collections.abc import Callable
from datetime import date
from typing import Any

import httpx
import pytest
from google.genai import types

from app.agent.loop import ask, build_config
from app.agent.ollama_client import OllamaError, OllamaModels
from app.agent.tools import AGENT_MAX_LIMIT, TOP_MERCHANTS

TODAY = date(2026, 12, 1)
MODEL = "qwen3.5:4b"


class FakeOllama:
    """Stands in for the Ollama server: records each request, answers with scripted messages."""

    def __init__(self, *messages: dict[str, Any]) -> None:
        self._messages = list(messages)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={"model": MODEL, "message": self._messages.pop(0), "done": True})

    def body(self, index: int = 0) -> dict[str, Any]:
        """The JSON the adapter sent in request number `index`."""
        return json.loads(self.requests[index].content)


def ollama_models(handler: Callable[[httpx.Request], httpx.Response]) -> OllamaModels:
    """An OllamaModels whose HTTP requests go to `handler` instead of a real server."""
    return OllamaModels(httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://ollama.test"))


def says(text: str) -> dict[str, Any]:
    """An Ollama reply where the model answers in words."""
    return {"role": "assistant", "content": text}


def asks_for(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """An Ollama reply where the model asks for one tool. Note: arguments arrive as a dict, not a string."""
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def user_says(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


async def send(models: OllamaModels, contents: list[types.Content] | None = None) -> types.GenerateContentResponse:
    """One generate_content call, the way the agent loop makes it."""
    return await models.generate_content(
        model=MODEL, contents=contents or [user_says("hi")], config=build_config(TODAY)
    )


# --- what we send to Ollama ------------------------------------------------------


async def test_one_chat_request_with_the_rules_first_then_the_question():
    server = FakeOllama(says("Hi!"))

    await send(ollama_models(server))

    [request] = server.requests
    assert (request.method, request.url.path) == ("POST", "/api/chat")
    body = server.body()
    assert body["model"] == MODEL
    system, *rest = body["messages"]
    assert system["role"] == "system"
    assert "2026-12-01" in system["content"]  # the same rules and date Gemini gets
    assert rest == [{"role": "user", "content": "hi"}]


async def test_asks_for_one_whole_reply_without_thinking_out_loud():
    server = FakeOllama(says("Hi!"))

    await send(ollama_models(server))

    body = server.body()
    assert body["stream"] is False  # Ollama sends word by word unless told not to
    assert body["think"] is False  # qwen3.5 "thinks" first by default: slower, and the loop doesn't use it


async def test_the_three_tools_are_sent_as_plain_json_schema():
    server = FakeOllama(says("Hi!"))

    await send(ollama_models(server))

    tools = server.body()["tools"]
    assert [tool["type"] for tool in tools] == ["function"] * 3
    assert [tool["function"]["name"] for tool in tools] == ["spend_by_category", "compare_months", "top_merchants"]
    top = tools[2]["function"]
    assert top["description"] == TOP_MERCHANTS.description
    # Gemini's types write "OBJECT" and "INTEGER"; JSON Schema, which Ollama reads, uses lowercase.
    parameters = top["parameters"]
    assert parameters["type"] == "object"
    assert parameters["required"] == ["month"]
    assert parameters["properties"]["month"]["type"] == "string"
    assert parameters["properties"]["limit"]["type"] == "integer"
    assert parameters["properties"]["limit"]["maximum"] == AGENT_MAX_LIMIT


async def test_a_tool_round_in_the_history_becomes_assistant_and_tool_messages():
    history = [
        user_says("Where did my money go?"),
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(name="spend_by_category", args={"month": "2026-10"}),
                    thought_signature=b"gemini-only",  # Gemini's hidden signature: Ollama has no use for it
                ),
                types.Part(function_call=types.FunctionCall(name="top_merchants", args={"month": "2026-10"})),
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(name="spend_by_category", response={"total_spent": "400.00"}),
                types.Part.from_function_response(name="top_merchants", response={"error": "no data"}),
            ],
        ),
    ]
    server = FakeOllama(says("You spent ₹400."))

    await send(ollama_models(server), history)

    _system, question, model_turn, *tool_results = server.body()["messages"]
    assert question == {"role": "user", "content": "Where did my money go?"}
    # Gemini calls the model's side "model"; Ollama calls it "assistant".
    assert model_turn["role"] == "assistant"
    assert model_turn["tool_calls"] == [
        {"function": {"name": "spend_by_category", "arguments": {"month": "2026-10"}}},
        {"function": {"name": "top_merchants", "arguments": {"month": "2026-10"}}},
    ]
    # Gemini sends all results in ONE "user" turn; Ollama wants one "tool" message per result, in order.
    assert [(m["role"], m["tool_name"], json.loads(m["content"])) for m in tool_results] == [
        ("tool", "spend_by_category", {"total_spent": "400.00"}),
        ("tool", "top_merchants", {"error": "no data"}),
    ]


# --- what comes back from Ollama -------------------------------------------------


async def test_a_tool_call_comes_back_as_a_gemini_function_call():
    server = FakeOllama(asks_for("top_merchants", {"month": "2026-11", "limit": 3}))

    response = await send(ollama_models(server))

    assert response.candidates[0].content.role == "model"
    assert [(call.name, call.args) for call in response.function_calls] == [
        ("top_merchants", {"month": "2026-11", "limit": 3})
    ]


async def test_a_text_reply_comes_back_as_text_with_no_tool_calls():
    server = FakeOllama(says("You spent ₹400 in January."))

    response = await send(ollama_models(server))

    assert response.text == "You spent ₹400 in January."
    assert not response.function_calls


# --- when Ollama can't help: say what to do --------------------------------------


async def test_ollama_not_running_says_how_to_start_it():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with pytest.raises(OllamaError, match="ollama serve"):
        await send(ollama_models(refuse))


async def test_a_missing_model_says_how_to_download_it():
    def not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": f"model '{MODEL}' not found"})

    with pytest.raises(OllamaError, match=re.escape(f"ollama pull {MODEL}")):
        await send(ollama_models(not_found))


async def test_any_other_failure_passes_on_ollamas_own_reason():
    def out_of_memory(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model requires more system memory"})

    with pytest.raises(OllamaError, match="more system memory"):
        await send(ollama_models(out_of_memory))


async def test_a_reply_that_takes_too_long_is_an_ollama_error_too():
    def too_slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(OllamaError):
        await send(ollama_models(too_slow))


# --- the payoff: the agent loop runs on Ollama without changing a line -----------


async def test_the_agent_loop_runs_unchanged_on_ollama():
    server = FakeOllama(asks_for("spend_by_category", {"month": "October"}), says("Which year do you mean?"))

    answer = await ask(
        "Where did my money go in October?", session=None, models=ollama_models(server), model=MODEL, today=TODAY
    )

    assert answer.text == "Which year do you mean?"
    assert answer.steps == 2
    tool_message = server.body(1)["messages"][-1]
    assert tool_message["role"] == "tool"
    assert "2026-10" in json.loads(tool_message["content"])["error"]  # the tool's error reached the model
