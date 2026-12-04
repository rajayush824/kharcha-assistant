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
from datetime import date
from typing import get_args

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentAnswer, ModelClient, ToolCall, ask
from app.agent.providers import explain_error, open_models
from app.core.config import Provider, Settings, get_settings
from app.core.db import SessionLocal, engine

PROVIDERS = get_args(Provider)  # ("gemini", "ollama"): one list, kept in config.py


def parse_args(argv: list[str], default_provider: str) -> argparse.Namespace:
    """The question (one or more words) and which model should answer it."""
    parser = argparse.ArgumentParser(prog="python -m app.agent.chat", description="Ask Kharcha about your spending.")
    parser.add_argument("question", nargs="+", help="your question, in quotes")
    parser.add_argument(
        "--provider", choices=PROVIDERS, default=default_provider, help=f"who answers (default: {default_provider})"
    )
    args = parser.parse_args(argv)
    return argparse.Namespace(question=" ".join(args.question), provider=args.provider)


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
