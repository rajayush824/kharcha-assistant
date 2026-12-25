"""Find the chunks that best fit a question.

    vector search:  question → 384 numbers (the same model as the chunks) → the k nearest
    keyword search: question → its words → the k chunks that best match those words
    hybrid search:  run both, then merge the two lists by place (RRF) → the best k
    --rerank:       take the 20 best of any of these, let a slower model pick the best k

Try it: python -m app.rag.search "When must Form 16A be issued?"
        python -m app.rag.search "TDS on rent" --mode keyword
        python -m app.rag.search "What is the TDS rate on rent?" --rerank
"""

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass

from pgvector import Vector
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.db import engine
from app.rag.cross_encoder import CrossEncoderReranker
from app.rag.embedder import DIMENSIONS, EMBEDDING_MODEL, BgeEmbedder
from app.rag.fusion import fuse_rrf
from app.rag.rerank import rerank

DEFAULT_K = 5
MAX_K = 20  # more chunks = a bigger, slower, costlier prompt
# How many chunks each search hands to the merge, and how many the reranker reads. More
# than k, because the best merged chunk can be 6th in one list and 8th in the other.
CANDIDATES = MAX_K
MODES = ("hybrid", "vector", "keyword")  # the first one is the command's default
PREVIEW_CHARACTERS = 100  # how much of each chunk the command prints

# The retrieval query. <=> is cosine distance: 0 = same direction, smaller = closer.
# The values come in as bound parameters (:query, :model, :k), never pasted into the text.
SEARCH_CHUNKS = text(
    "SELECT d.filename, c.page, c.chunk_index, c.content,"
    " c.embedding <=> CAST(:query AS vector) AS distance"
    " FROM rag_chunks AS c"
    " JOIN rag_documents AS d ON d.id = c.document_id"
    " WHERE d.embedding_model = :model"
    " ORDER BY distance"
    " LIMIT :k"
)

# The HNSW index hands over only its ~40 nearest chunks, and WHERE runs after that. If
# the filter keeps few of them, fewer than k come back, even none.
# Iterative scan (pgvector 0.8+) makes the index keep going until k chunks pass the
# filter, still nearest first. LOCAL = for this transaction only.
ITERATIVE_SCAN = text("SET LOCAL hnsw.iterative_scan = strict_order")

# Keyword search. Step 1 (q): the question's own words, stemmed the same way
# as the chunks, joined with OR (|). OR, not AND: a question has words like "happens" or
# "give" that no chunk contains, and AND would need every one of them.
# Step 2: chunks with at least one of the words (the GIN index finds them), best first.
# ts_rank_cd scores how many of the words a chunk has and how close together they are.
KEYWORD_SEARCH = text(
    "WITH q AS ("
    " SELECT to_tsquery('simple', string_agg(quote_literal(word), ' | ')) AS query"
    " FROM unnest(tsvector_to_array(to_tsvector('english', :question))) AS word"
    ")"
    " SELECT d.filename, c.page, c.chunk_index, c.content,"
    " ts_rank_cd(c.content_tsv, q.query) AS score"
    " FROM rag_chunks AS c"
    " JOIN q ON c.content_tsv @@ q.query"
    " JOIN rag_documents AS d ON d.id = c.document_id"
    " WHERE d.embedding_model = :model"
    " ORDER BY score DESC, c.id"
    " LIMIT :k"
)


@dataclass(frozen=True)
class SearchHit:
    """One chunk found for a question, with what an answer needs to cite it."""

    filename: str
    page: int
    chunk_index: int
    content: str
    distance: float  # cosine distance: 0 = same direction, smaller = closer


@dataclass(frozen=True)
class KeywordHit:
    """One chunk found by its words. The score is only for ordering: bigger = better."""

    filename: str
    page: int
    chunk_index: int
    content: str
    score: float


@dataclass(frozen=True)
class HybridHit:
    """One chunk from the merged list, with its place in each search (None = not found)."""

    filename: str
    page: int
    chunk_index: int
    content: str
    score: float  # RRF: 1/(60 + place), added over the two searches; bigger = better
    vector_rank: int | None
    keyword_rank: int | None


async def search_chunks(
    conn: AsyncConnection,
    query_vector: list[float],
    embedding_model: str,
    k: int = DEFAULT_K,
) -> list[SearchHit]:
    """The k chunks closest to the question, nearest first.

    Only chunks made by embedding_model are searched: vectors from two models can't be
    compared. Raises ValueError if k is outside 1..MAX_K or the vector is the wrong size.
    """
    # Check everything first, before doing any work.
    if k < 1 or k > MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
    if len(query_vector) != DIMENSIONS:
        raise ValueError(
            f"query_vector must have {DIMENSIONS} numbers, got {len(query_vector)}"
        )

    await conn.execute(ITERATIVE_SCAN)
    rows = await conn.execute(
        SEARCH_CHUNKS,
        {
            "query": Vector(query_vector).to_text(),  # '[0.1,0.2,...]'
            "model": embedding_model,
            "k": k,
        },
    )
    return [
        SearchHit(
            filename=row.filename,
            page=row.page,
            chunk_index=row.chunk_index,
            content=row.content,
            distance=row.distance,
        )
        for row in rows
    ]


async def keyword_search(
    conn: AsyncConnection,
    question: str,
    embedding_model: str,
    k: int = DEFAULT_K,
) -> list[KeywordHit]:
    """The k chunks that best match the question's words, best first.

    Searches the same chunks as search_chunks (made by embedding_model), so the two
    lists can be merged. A question with no searchable words ("What is the?") finds
    nothing. Raises ValueError if k is outside 1..MAX_K.
    """
    if k < 1 or k > MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")

    rows = await conn.execute(
        KEYWORD_SEARCH, {"question": question, "model": embedding_model, "k": k}
    )
    return [
        KeywordHit(
            filename=row.filename,
            page=row.page,
            chunk_index=row.chunk_index,
            content=row.content,
            score=row.score,
        )
        for row in rows
    ]


def _position(hit: SearchHit | KeywordHit | HybridHit) -> tuple[str, int, int]:
    """What makes a chunk that chunk, so the same one is recognised in both lists."""
    return (hit.filename, hit.page, hit.chunk_index)


async def hybrid_search(
    conn: AsyncConnection,
    question: str,
    query_vector: list[float],
    embedding_model: str,
    k: int = DEFAULT_K,
) -> list[HybridHit]:
    """The k best chunks after merging vector and keyword search with RRF.

    query_vector is the question's own vector. If the keyword search finds nothing, the
    vector order is kept. Raises ValueError if k is outside 1..MAX_K.
    """
    if k < 1 or k > MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")

    # One after the other: a database connection runs one query at a time.
    vector_hits = await search_chunks(conn, query_vector, embedding_model, CANDIDATES)
    keyword_hits = await keyword_search(conn, question, embedding_model, CANDIDATES)

    vector_ranks = {_position(hit): r for r, hit in enumerate(vector_hits, start=1)}
    keyword_ranks = {_position(hit): r for r, hit in enumerate(keyword_hits, start=1)}
    contents = {_position(hit): hit.content for hit in [*vector_hits, *keyword_hits]}

    merged = fuse_rrf([list(vector_ranks), list(keyword_ranks)])
    return [
        HybridHit(
            *position,
            content=contents[position],
            score=score,
            vector_rank=vector_ranks.get(position),
            keyword_rank=keyword_ranks.get(position),
        )
        for position, score in merged[:k]
    ]


def parse_args(argv: list[str]) -> argparse.Namespace:
    """The question (one or more words), how many chunks to show, and which search."""
    parser = argparse.ArgumentParser(
        prog="python -m app.rag.search",
        description="Find the chunks of the loaded documents that best fit a question.",
    )
    parser.add_argument("question", nargs="+", help="your question, in quotes")
    parser.add_argument(
        "-k", type=int, default=DEFAULT_K, help=f"how many chunks, 1 to {MAX_K}"
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default=MODES[0],
        help="vector = by meaning, keyword = by words, hybrid = both merged (default)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=f"let a slower, more careful model pick the best k of {CANDIDATES} chunks",
    )
    args = parser.parse_args(argv)
    # The searches check k too, but only after the model has loaded (several seconds).
    # Checking here makes a bad -k fail at once.
    if args.k < 1 or args.k > MAX_K:
        parser.error(f"-k must be between 1 and {MAX_K}, got {args.k}")
    return argparse.Namespace(
        question=" ".join(args.question), k=args.k, mode=args.mode, rerank=args.rerank
    )


def describe(hit: SearchHit | KeywordHit | HybridHit) -> str:
    """Why a hit is where it is. The three numbers are different units: don't compare."""
    if isinstance(hit, SearchHit):
        return f"distance {hit.distance:.3f}"
    if isinstance(hit, KeywordHit):
        return f"word score {hit.score:.3f}"
    vector = f"#{hit.vector_rank}" if hit.vector_rank else "-"
    keyword = f"#{hit.keyword_rank}" if hit.keyword_rank else "-"
    return f"score {hit.score:.4f} (vector {vector}, keyword {keyword})"


async def _find(
    question: str, k: int, mode: str, embedder: BgeEmbedder | None
) -> list[SearchHit] | list[KeywordHit] | list[HybridHit]:
    """Run the chosen search. embedder is None for keyword search, which has no vector."""
    query_vector = embedder.embed_query(question) if embedder else []
    try:
        async with engine.connect() as conn:
            if mode == "keyword":
                return await keyword_search(conn, question, EMBEDDING_MODEL, k)
            if mode == "vector":
                return await search_chunks(conn, query_vector, EMBEDDING_MODEL, k)
            return await hybrid_search(conn, question, query_vector, EMBEDDING_MODEL, k)
    finally:
        await engine.dispose()


async def _search(question: str, k: int, mode: str, use_reranker: bool) -> None:
    # Several seconds; a web app would load them once at startup. Load only what's needed.
    embedder = None if mode == "keyword" else BgeEmbedder()
    reranker = CrossEncoderReranker() if use_reranker else None

    start = time.perf_counter()
    # The reranker can only pick from what it's given, so give it more than k.
    hits = await _find(question, CANDIDATES if reranker else k, mode, embedder)
    if reranker:
        places = {_position(hit): place for place, hit in enumerate(hits, start=1)}
        results = [
            (hit, f"rerank score {score:.2f} (was #{places[_position(hit)]})")
            for hit, score in rerank(question, hits, reranker, k)
        ]
    else:
        results = [(hit, describe(hit)) for hit in hits]
    milliseconds = (time.perf_counter() - start) * 1000

    for rank, (hit, reason) in enumerate(results, start=1):
        preview = " ".join(hit.content.split())[:PREVIEW_CHARACTERS]
        print(f"{rank}. {hit.filename} p{hit.page}.{hit.chunk_index}  {reason}")
        print(f"   {preview}…")
    steps = f"{mode} search + rerank" if reranker else f"{mode} search"
    print(
        f"\n({len(results)} chunks, {steps}, {milliseconds:.0f} ms without loading the model)"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        asyncio.run(_search(args.question, args.k, args.mode, args.rerank))
    except ValueError as exc:  # the search refused its input
        print(exc, file=sys.stderr)
        return 1
    except OSError as exc:
        print(
            f"Could not reach Postgres ({exc}). Is Docker running?"
            " Try: docker compose up -d",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
