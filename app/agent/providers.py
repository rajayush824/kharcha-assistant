"""Open the model that answers the agent, and turn known failures into one plain sentence.

Shared by both ways in: the terminal (chat.py) and the HTTP endpoint (router.py).
So nothing here talks about command-line flags or status codes.
"""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from google import genai
from google.genai import errors as genai_errors

from app.agent.loop import ModelClient
from app.agent.ollama_client import OllamaError, OllamaModels
from app.core.config import Settings
from app.transactions.categoriser import NETWORK_ERRORS, gemini_http_options

OLLAMA_TIMEOUT_SECONDS = 120  # the first request loads the model into memory, which takes a while
QUOTA_EXCEEDED = 429
USE_OLLAMA = "or use Ollama instead (LLM_PROVIDER=ollama)"


class SetupError(RuntimeError):
    """A setup problem you can fix yourself, like a missing API key."""


@asynccontextmanager
async def open_models(provider: str, settings: Settings) -> AsyncIterator[tuple[ModelClient, str]]:
    """The model client for this provider and the model name to ask for. Closes the client afterwards."""
    if provider == "ollama":
        async with httpx.AsyncClient(base_url=settings.ollama_url, timeout=OLLAMA_TIMEOUT_SECONDS) as http:
            yield OllamaModels(http), settings.ollama_model
        return

    if not settings.gemini_api_key:
        raise SetupError(f"GEMINI_API_KEY is empty. Add it to .env, {USE_OLLAMA}.")
    client = genai.Client(api_key=settings.gemini_api_key, http_options=gemini_http_options())
    try:
        yield client.aio.models, settings.gemini_fast_model
    finally:
        await client.aio.aclose()


def explain_error(exc: Exception) -> str | None:
    """A known problem as one plain sentence that says what to do. None for anything unexpected."""
    if isinstance(exc, SetupError | OllamaError):
        return str(exc)  # already written for a person
    if isinstance(exc, genai_errors.ClientError) and exc.code == QUOTA_EXCEEDED:
        return f"Gemini's free-tier quota is used up (429). Wait for it to reset, {USE_OLLAMA}."
    if isinstance(exc, genai_errors.ServerError):
        return f"Gemini is busy or down right now ({exc.code}). Try again in a minute, {USE_OLLAMA}."
    if isinstance(exc, genai_errors.ClientError):
        return f"Gemini refused the request ({exc.code}): {exc.message}"  # Google's words say what's wrong
    if isinstance(exc, NETWORK_ERRORS):
        return f"Can't reach Gemini. Check your internet connection, {USE_OLLAMA}."
    if isinstance(exc, OSError):  # how a stopped Postgres shows up (connection refused)
        return "Can't reach Postgres. Start it with: docker compose up -d"
    return None  # probably a bug: the caller should let it surface with its traceback
