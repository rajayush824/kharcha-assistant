"""Ask the agent one question from the terminal.

    python -m app.agent.chat "Where did my money go in October?"
    python -m app.agent.chat --provider ollama "Did I spend more in September or October?"

Put the question in quotes: in zsh, an unquoted "?" is a filename wildcard.
The provider defaults to the LLM_PROVIDER setting (gemini unless .env says otherwise).
"""
import argparse
import asyncio
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import get_args

import httpx
from google import genai
from google.genai import errors as genai_errors
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentAnswer, ModelClient, ToolCall, ask
from app.agent.ollama_client import OllamaError, OllamaModels
from app.core.config import Provider, Settings, get_settings
from app.core.db import SessionLocal, engine
from app.transactions.categoriser import NETWORK_ERRORS, gemini_http_options

PROVIDERS = get_args(Provider)  # ("gemini", "ollama"): one list, kept in config.py
OLLAMA_TIMEOUT_SECONDS = 120  # the first request loads the model into memory, which takes a while
QUOTA_EXCEEDED = 429


class ChatError(RuntimeError):
    """A setup problem you can fix yourself, like a missing API key."""


def parse_args(argv: list[str], default_provider: str) -> argparse.Namespace:
    """The question (one or more words) and which model should answer it."""
    parser = argparse.ArgumentParser(prog="python -m app.agent.chat", description="Ask Kharcha about your spending.")
    parser.add_argument("question", nargs="+", help="your question, in quotes")
    parser.add_argument(
        "--provider", choices=PROVIDERS, default=default_provider, help=f"who answers (default: {default_provider})"
    )
    args = parser.parse_args(argv)
    return argparse.Namespace(question=" ".join(args.question), provider=args.provider)


@asynccontextmanager
async def open_models(provider: str, settings: Settings) -> AsyncIterator[tuple[ModelClient, str]]:
    """The model client for this provider and the model name to ask for. Closes the client afterwards."""
    if provider == "ollama":
        async with httpx.AsyncClient(base_url=settings.ollama_url, timeout=OLLAMA_TIMEOUT_SECONDS) as http:
            yield OllamaModels(http), settings.ollama_model
        return

    if not settings.gemini_api_key:
        raise ChatError("GEMINI_API_KEY is empty. Add it to .env, or run with --provider ollama.")
    client = genai.Client(api_key=settings.gemini_api_key, http_options=gemini_http_options())
    try:
        yield client.aio.models, settings.gemini_fast_model
    finally:
        await client.aio.aclose()


def describe(call: ToolCall) -> str:
    """One tool call as you would write it in Python, plus the error if the model got one back."""
    inputs = ", ".join(f"{name}={value!r}" for name, value in call.args.items())
    text = f"{call.name}({inputs})"
    return f"{text} -> error: {call.result['error']}" if "error" in call.result else text


async def run_chat(
    question: str, *, models: ModelClient, model: str, session: AsyncSession, today: date
) -> AgentAnswer:
    """Ask the agent, then print what it did, its answer, and how it got there."""
    start = time.perf_counter()
    answer = await ask(question, session=session, models=models, model=model, today=today)
    seconds = time.perf_counter() - start

    for call in answer.tool_calls:
        print(f"[tool] {describe(call)}")
    print(f"\n{answer.text}\n")
    print(f"({answer.steps} steps, {model}, {seconds:.1f}s)")
    return answer


def explain_error(exc: Exception) -> str | None:
    """A known problem as one plain sentence that says what to do. None for anything unexpected."""
    if isinstance(exc, ChatError | OllamaError):
        return str(exc)  # already written for a person
    if isinstance(exc, genai_errors.ClientError) and exc.code == QUOTA_EXCEEDED:
        return "Gemini's free-tier quota is used up (429). Wait for it to reset, or run with --provider ollama."
    if isinstance(exc, genai_errors.ServerError):
        return f"Gemini is busy or down right now ({exc.code}). Try again in a minute, or run with --provider ollama."
    if isinstance(exc, genai_errors.ClientError):
        return f"Gemini refused the request ({exc.code}): {exc.message}"  # Google's words say what's wrong
    if isinstance(exc, NETWORK_ERRORS):
        return "Can't reach Gemini. Check your internet connection, or run with --provider ollama."
    if isinstance(exc, OSError):  # how a stopped Postgres shows up (connection refused)
        return "Can't reach Postgres. Start it with: docker compose up -d"
    return None  # probably a bug: let it crash with its traceback so it gets fixed


async def _chat(question: str, provider: str, settings: Settings) -> None:
    try:
        async with open_models(provider, settings) as (models, model), SessionLocal() as session:
            await run_chat(question, models=models, model=model, session=session, today=date.today())
    finally:
        await engine.dispose()  # close the database pool before the event loop ends


def main(argv: list[str] | None = None) -> int:
    """Run the command. Returns the exit code: 0 for an answer, 1 for a known problem."""
    settings = get_settings()
    # `is None`, not `or`: an empty list is a real (empty) command line, and should be refused.
    args = parse_args(sys.argv[1:] if argv is None else argv, settings.llm_provider)
    try:
        asyncio.run(_chat(args.question, args.provider, settings))
    except Exception as exc:
        message = explain_error(exc)
        if message is None:
            raise
        print(message, file=sys.stderr)  # stderr, so it never mixes with an answer you save to a file
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
