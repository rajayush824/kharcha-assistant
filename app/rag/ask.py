"""Ask the loaded documents a question, and get an answer with its pages.

    search → numbered sources → the model → check the sources → answer + pages

Try it: python -m app.rag.ask "When must Form 16A be issued?"
        python -m app.rag.ask "What is the TDS rate on rent?" --provider ollama --rerank

The provider defaults to the LLM_PROVIDER setting (gemini unless .env says otherwise).
"""

import argparse
import asyncio
import sys
import time
from typing import get_args

from app.agent.providers import explain_error, open_models
from app.core.config import Provider, Settings, get_settings
from app.core.db import engine
from app.rag.answer import RagAnswer, answer_question
from app.rag.cross_encoder import CrossEncoderReranker
from app.rag.embedder import BgeEmbedder
from app.rag.rerank import rerank
from app.rag.search import CANDIDATES, DEFAULT_K, HybridHit, hybrid_search


def parse_args(argv: list[str], default_provider: str) -> argparse.Namespace:
    """The question (one or more words), who answers it, and whether to rerank."""
    parser = argparse.ArgumentParser(
        prog="python -m app.rag.ask",
        description="Ask the loaded documents a question.",
    )
    parser.add_argument("question", nargs="+", help="your question, in quotes")
    parser.add_argument(
        "--provider",
        choices=get_args(Provider),
        default=default_provider,
        help=f"who answers (default: {default_provider})",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=f"let a slower model pick the best {DEFAULT_K} of {CANDIDATES} chunks",
    )
    args = parser.parse_args(argv)
    return argparse.Namespace(
        question=" ".join(args.question), provider=args.provider, rerank=args.rerank
    )


async def find_sources(question: str, use_reranker: bool) -> list[HybridHit]:
    """The chunks to answer from, best first."""
    embedder = BgeEmbedder()
    reranker = CrossEncoderReranker() if use_reranker else None
    async with engine.connect() as conn:
        hits = await hybrid_search(
            conn,
            question,
            embedder.embed_query(question),
            embedder.name,
            CANDIDATES if reranker else DEFAULT_K,
        )
    if reranker is None:
        return hits
    return [hit for hit, _ in rerank(question, hits, reranker, DEFAULT_K)]


def show(answer: RagAnswer) -> None:
    """The answer, then the pages it used. No answer, no pages."""
    print(f"\n{answer.text}")
    if answer.citations:
        print("\nSources:")
    for citation in answer.citations:
        print(f"  [{citation.number}] {citation.filename}, page {citation.page}")


async def _ask(
    question: str, provider: str, use_reranker: bool, settings: Settings
) -> None:
    try:
        # Opened first: a missing API key should fail now, not after loading the embedder.
        async with open_models(provider, settings) as (models, model):
            sources = await find_sources(question, use_reranker)
            start = time.perf_counter()
            answer = await answer_question(
                question, sources, models=models, model=model
            )
            seconds = time.perf_counter() - start
    finally:
        await engine.dispose()

    show(answer)
    print(f"\n({len(sources)} chunks read, {model}, {seconds:.1f}s to answer)")


def main(argv: list[str] | None = None) -> int:
    """Run the command. Returns the exit code: 0 for a reply, 1 for a known problem."""
    settings = get_settings()
    args = parse_args(sys.argv[1:] if argv is None else argv, settings.llm_provider)
    try:
        asyncio.run(_ask(args.question, args.provider, args.rerank, settings))
    except Exception as exc:
        message = explain_error(exc)
        if message is None:
            raise  # probably a bug: show the whole traceback
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
