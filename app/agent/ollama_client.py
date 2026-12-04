"""Lets the agent loop use a local model through Ollama, instead of Gemini.

The loop only speaks Gemini's types (Content, Part, FunctionCall). This adapter translates them
into Ollama's /api/chat format on the way out, and Ollama's reply back on the way in. It has the
one method the loop's ModelClient Protocol asks for, so ask() works without changing a line.

    Gemini                                  Ollama
    system_instruction                  ->  {"role": "system"}
    user turn with text                 ->  {"role": "user"}
    model turn with function calls      ->  {"role": "assistant", "tool_calls": [...]}
    user turn with N function results   ->  N messages of {"role": "tool", "tool_name": ...}
"""
import json
from typing import Any

import httpx
from google.genai import types

CHAT_PATH = "/api/chat"
# Some models (like qwen3.5) "think" out loud before they answer. The loop never reads
# that reasoning, so turning it off makes every step faster.
THINK = False

Message = dict[str, Any]


class OllamaError(RuntimeError):
    """Ollama couldn't answer. The message says what to do about it."""


def to_ollama_tools(tools: list[types.Tool] | None) -> list[Message]:
    """Gemini's tool declarations, as the JSON Schema tools Ollama expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": declaration.name,
                "description": declaration.description,
                # Gemini's own types say "OBJECT" and "STRING"; json_schema gives the standard lowercase form.
                "parameters": declaration.parameters.json_schema.model_dump(mode="json", exclude_none=True),
            },
        }
        for tool in tools or []
        for declaration in tool.function_declarations or []
    ]


def to_ollama_messages(system: str | None, contents: list[types.Content]) -> list[Message]:
    """The rules, then the whole conversation so far, as Ollama chat messages."""
    messages: list[Message] = [{"role": "system", "content": system}] if system else []
    for content in contents:
        messages = [*messages, *_messages_for(content)]
    return messages


def _messages_for(content: types.Content) -> list[Message]:
    """One Gemini turn as Ollama messages: usually one, but one per result for tool results."""
    parts = content.parts or []
    results = [part.function_response for part in parts if part.function_response]
    if results:
        # Gemini sends every tool result in ONE user turn; Ollama wants one "tool" message each, in order.
        return [
            {"role": "tool", "tool_name": result.name, "content": json.dumps(result.response, ensure_ascii=False)}
            for result in results
        ]

    text = "".join(part.text for part in parts if part.text)
    # Gemini's thought_signature is left behind on purpose: Ollama has no use for it.
    calls = [
        {"function": {"name": part.function_call.name, "arguments": part.function_call.args or {}}}
        for part in parts
        if part.function_call
    ]
    message: Message = {"role": "assistant" if content.role == "model" else "user", "content": text}
    return [{**message, "tool_calls": calls}] if calls else [message]


def from_ollama_message(message: Message) -> types.GenerateContentResponse:
    """Ollama's reply, rebuilt as the Gemini response the loop already knows how to read."""
    text = message.get("content") or ""
    calls = [_function_call_part(call["function"]) for call in message.get("tool_calls") or []]
    parts = [types.Part.from_text(text=text), *calls] if text else calls
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


def _function_call_part(function: Message) -> types.Part:
    # Ollama sends the arguments as a dict already (OpenAI sends a JSON string instead).
    return types.Part(function_call=types.FunctionCall(name=function["name"], args=function.get("arguments") or {}))


def _raise_for_error(reply: httpx.Response, model: str) -> None:
    if reply.status_code == httpx.codes.NOT_FOUND:
        raise OllamaError(f"Ollama doesn't have the model {model!r}. Download it with: ollama pull {model}")
    if reply.is_error:
        raise OllamaError(f"Ollama failed ({reply.status_code}): {_reason(reply)}")


def _reason(reply: httpx.Response) -> str:
    """Ollama's own error text, which says what went wrong (like running out of memory)."""
    try:
        return str(reply.json().get("error", reply.text))
    except ValueError:  # not JSON, for example an HTML page from some other program on that port
        return reply.text


class OllamaModels:
    """Looks like genai.Client().aio.models to the agent loop, but talks to Ollama."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        # The caller owns the client (its address, timeout and closing). Tests pass a fake one.
        self._http = http

    async def generate_content(
        self, *, model: str, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        body = {
            "model": model,
            "messages": to_ollama_messages(config.system_instruction, contents),
            "tools": to_ollama_tools(config.tools),
            "stream": False,  # one whole reply, not word by word
            "think": THINK,
        }
        try:
            reply = await self._http.post(CHAT_PATH, json=body)
        except httpx.TimeoutException as exc:  # checked first: a timeout is also a TransportError
            raise OllamaError("Ollama took too long. The first request loads the model, so try once more.") from exc
        except httpx.TransportError as exc:  # not running, or the connection dropped
            raise OllamaError(f"Can't reach Ollama ({exc}). Start it with: ollama serve") from exc

        _raise_for_error(reply, model)
        return from_ollama_message(reply.json()["message"])
