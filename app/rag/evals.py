"""Test the RAG on every question in eval_cases.py.

    python -m app.rag.evals                                  the search only (about 15 seconds)
    python -m app.rag.evals --answers --provider ollama      also the answers (a few minutes)
    python -m app.rag.evals --answers --rerank               the same, with the reranker on

The tables are Markdown, so they can go straight into the README.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from typing import get_args

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.agent.loop import ModelClient
from app.agent.providers import explain_error, open_models
from app.core.config import Provider, get_settings
from app.core.db import engine
from app.rag.answer import answer_question
from app.rag.cross_encoder import CrossEncoderReranker
from app.rag.embedder import BgeEmbedder, Embedder
from app.rag.eval_cases import CASES, COVERED, EvalCase
from app.rag.grading import Verdict, first_right_rank, grade, matches
from app.rag.metrics import hit_rate, mean_reciprocal_rank
from app.rag.prompt import Source
from app.rag.rerank import Reranker, rerank
from app.rag.search import (
    CANDIDATES,
    DEFAULT_K,
    hybrid_search,
    keyword_search,
    search_chunks,
)

HYBRID, RERANKED = "hybrid", "hybrid + rerank"

ALL_CONTENTS = text(
    "SELECT c.content FROM rag_chunks AS c"
    " JOIN rag_documents AS d ON d.id = c.document_id"
    " WHERE d.embedding_model = :model"
)


class OutOfDate(Exception):
    """A question's proof is in no chunk, so its result would mean nothing."""


def parse_args(argv: list[str], default_provider: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m app.rag.evals", description="Test the search and the answers."
    )
    parser.add_argument(
        "--answers", action="store_true", help="also ask the model every question"
    )
    parser.add_argument(
        "--rerank", action="store_true", help="give the model the reranked chunks"
    )
    parser.add_argument(
        "--provider",
        choices=get_args(Provider),
        default=default_provider,
        help=f"who answers (default: {default_provider})",
    )
    return parser.parse_args(argv)


async def all_contents(conn: AsyncConnection, embedding_model: str) -> list[str]:
    """The text of every loaded chunk."""
    return list(await conn.scalars(ALL_CONTENTS, {"model": embedding_model}))


def check_cases(cases: Sequence[EvalCase], contents: Sequence[str]) -> None:
    """Every answer must be provable from some chunk. Raises OutOfDate if one isn't.

    New chunking can cut a proof in half. Without this check, the search would get the
    blame.
    """
    lost = [
        case.question
        for case in cases
        if not any(matches(case.evidence, content) for content in contents)
    ]
    if lost:
        raise OutOfDate(
            "No loaded chunk proves the answer to: "
            + "; ".join(lost)
            + ". Is the guide"
            " loaded? If you changed the chunking, fix the evidence in eval_cases.py."
        )


async def search_every_way(
    conn: AsyncConnection, question: str, embedder: Embedder, reranker: Reranker
) -> dict[str, Sequence[Source]]:
    """The best 20 chunks from each kind of search."""
    vector, model = embedder.embed_query(question), embedder.name
    hybrid = await hybrid_search(conn, question, vector, model, CANDIDATES)
    return {
        "keyword": await keyword_search(conn, question, model, CANDIDATES),
        "vector": await search_chunks(conn, vector, model, CANDIDATES),
        HYBRID: hybrid,
        RERANKED: [hit for hit, _ in rerank(question, hybrid, reranker, CANDIDATES)],
    }


def show_search(ranks: dict[str, list[int | None]]) -> None:
    """One row per search. Top 20 is the best the reranker could ever do."""
    print(f"| Search | Top 1 | Top {DEFAULT_K} | Top {CANDIDATES} | MRR |")
    print("|---|---|---|---|---|")
    for name, found in ranks.items():
        shares = [f"{hit_rate(found, k):.0%}" for k in (1, DEFAULT_K, CANDIDATES)]
        print(f"| {name} | {' | '.join(shares)} | {mean_reciprocal_rank(found):.2f} |")


async def mark_answers(
    sources: dict[EvalCase, Sequence[Source]], models: ModelClient, model: str
) -> None:
    """Ask every question, and show each result as soon as it is known."""
    passed: list[EvalCase] = []
    print(f"\n| Question ({model}) | Result |\n|---|---|")
    failed: list[str] = []
    for case, chunks in sources.items():
        answer = await answer_question(
            case.question, chunks, models=models, model=model
        )
        verdict = grade(case, answer, chunks)
        print(f"| {case.question} | {verdict} |", flush=True)
        if verdict is Verdict.PASS:
            passed.append(case)
        else:
            failed.append(f"- {case.question} ({verdict})\n  {answer.text}")

    covered = [case for case in sources if case.is_covered]
    right = sum(case.is_covered for case in passed)
    print(f"\ncovered by the guide: {right} of {len(covered)} passed")
    print(f"not covered: {len(passed) - right} of {len(sources) - len(covered)} passed")
    if failed:
        print("\nRead these yourself:\n" + "\n".join(failed))


async def _run(args: argparse.Namespace) -> None:
    embedder, reranker = BgeEmbedder(), CrossEncoderReranker()
    try:
        async with engine.connect() as conn:
            check_cases(COVERED, await all_contents(conn, embedder.name))
            results = {
                case: await search_every_way(conn, case.question, embedder, reranker)
                for case in CASES
            }
    finally:
        await engine.dispose()

    names = next(iter(results.values()))
    show_search(
        {
            name: [first_right_rank(case, results[case][name]) for case in COVERED]
            for name in names
        }
    )
    if not args.answers:
        return

    chosen = RERANKED if args.rerank else HYBRID
    sources = {case: found[chosen][:DEFAULT_K] for case, found in results.items()}
    async with open_models(args.provider, get_settings()) as (models, model):
        await mark_answers(sources, models, model)


def main(argv: list[str] | None = None) -> int:
    """Run the command. Returns the exit code: 0 if it ran, 1 for a known problem."""
    args = parse_args(
        sys.argv[1:] if argv is None else argv, get_settings().llm_provider
    )
    try:
        asyncio.run(_run(args))
    except OutOfDate as exc:
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:
        message = explain_error(exc)
        if message is None:
            raise  # probably a bug: show the whole traceback
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
