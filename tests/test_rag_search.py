"""Searching the chunks with a question's vector.

Tests search_chunks in app/rag/search.py. They need Postgres (docker compose up -d) and undo everything they write.
"""

import math

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.rag.chunking import PageChunk
from app.rag.embedder import DIMENSIONS
from app.rag.ingest import DocumentInfo, PreparedChunk, replace_document
from app.rag.search import MAX_K, search_chunks

pytestmark = pytest.mark.integration

# The real TDS chunks in your database were made by bge, so these tests never see them.
MODEL = "fake-model"

# Most tests check the query's logic, so they use exact search (every row is checked),
# not the HNSW index. HNSW is approximate, and the rows other tests roll back stay in it
# until a VACUUM: enough of them can hide new rows from a search.
EXACT_SEARCH = text("SET LOCAL enable_indexscan = off")


async def vacuum_chunks() -> None:
    """Clear the dead index entries left by rolled-back tests (see EXACT_SEARCH).

    VACUUM can't run inside a transaction, so it gets a connection of its own.
    """
    engine = create_async_engine(
        get_settings().database_url, poolclass=NullPool, isolation_level="AUTOCOMMIT"
    )
    try:
        async with engine.connect() as conn:
            await conn.execute(text("VACUUM rag_chunks"))
    finally:
        await engine.dispose()


def vector(*values: float) -> list[float]:
    """384 numbers that start with these values (the rest are 0), scaled to length 1."""
    length = math.sqrt(sum(v * v for v in values))
    return [v / length for v in values] + [0.0] * (DIMENSIONS - len(values))


def chunk(page: int, text: str, embedding: list[float]) -> PreparedChunk:
    return PreparedChunk(PageChunk(page=page, index=0, text=text), 3, embedding)


async def save(
    conn: AsyncConnection, filename: str, model: str, chunks: list[PreparedChunk]
) -> None:
    document = DocumentInfo(filename, sha256="a" * 64, pages=10, embedding_model=model)
    await replace_document(conn, document, chunks)


@pytest.fixture
async def guide(db_conn: AsyncConnection) -> AsyncConnection:
    """guide.pdf: 3 chunks whose vectors point 0°, 45° and 90° away from vector(1, 0)."""
    await save(
        db_conn,
        "guide.pdf",
        MODEL,
        [
            chunk(1, "Form 16A rules", vector(1, 0)),
            chunk(2, "TDS on rent", vector(1, 1)),
            chunk(3, "TDS on salary", vector(0, 1)),
        ],
    )
    await db_conn.execute(EXACT_SEARCH)
    return db_conn


async def test_the_nearest_chunk_comes_first_with_what_a_citation_needs(guide):
    hits = await search_chunks(guide, vector(1, 0), MODEL, k=1)

    assert len(hits) == 1
    hit = hits[0]
    assert (hit.filename, hit.page, hit.chunk_index, hit.content) == (
        "guide.pdf",
        1,
        0,
        "Form 16A rules",
    )
    assert hit.distance == pytest.approx(0, abs=1e-6)


async def test_results_are_nearest_first_with_cosine_distances(guide):
    hits = await search_chunks(guide, vector(1, 0), MODEL, k=3)

    assert [hit.page for hit in hits] == [1, 2, 3]
    # Cosine distance = 1 - cos(angle): 0° → 0, 45° → 0.293, 90° → 1.
    # The wrong operator gives other numbers: <-> (straight line) gives 0, 0.765, 1.414.
    expected = [0, 1 - math.cos(math.radians(45)), 1]
    assert [hit.distance for hit in hits] == pytest.approx(expected, abs=1e-6)


async def test_k_is_the_most_chunks_returned(guide):
    assert len(await search_chunks(guide, vector(1, 0), MODEL, k=2)) == 2


async def test_asking_for_more_chunks_than_there_are_returns_them_all(guide):
    assert len(await search_chunks(guide, vector(1, 0), MODEL)) == 3  # default k is 5


async def test_chunks_made_by_another_model_are_never_returned(guide):
    # Same numbers, other model: vectors from different models can't be compared.
    await save(guide, "other.pdf", "other-model", [chunk(1, "x", vector(1, 0))])

    hits = await search_chunks(guide, vector(1, 0), MODEL, k=5)

    assert {hit.filename for hit in hits} == {"guide.pdf"}


async def test_a_filter_that_keeps_few_chunks_still_gets_k_when_hnsw_is_used(db_conn):
    # HNSW hands over only its ~40 nearest chunks, and the model filter runs after that.
    # Here 60 chunks of another model are all nearer to the question than ours, so
    # without iterative scan the filter would throw all 40 away and return nothing.
    await vacuum_chunks()  # start from a clean index, like a well-kept production table
    await save(
        db_conn,
        "decoys.pdf",
        "other-model",
        # distances 0.0001 to 0.14
        [chunk(page, "decoy", vector(1, page / 100)) for page in range(1, 61)],
    )
    await save(
        db_conn,
        "guide.pdf",
        MODEL,
        # distances 0.90, 0.80, 0.71: page 3 is nearest
        [chunk(page, "ours", vector(page / 10, 1)) for page in range(1, 4)],
    )
    # Make Postgres use the HNSW index, as it would on a big table.
    await db_conn.execute(text("SET LOCAL enable_seqscan = off"))
    await db_conn.execute(text("SET LOCAL enable_sort = off"))

    hits = await search_chunks(db_conn, vector(1, 0), MODEL, k=3)

    assert [hit.page for hit in hits] == [3, 2, 1]


async def test_no_chunks_for_this_model_gives_an_empty_list(db_conn):
    assert await search_chunks(db_conn, vector(1, 0), "never-used-model") == []


@pytest.mark.parametrize("k", [0, -1, MAX_K + 1])
async def test_k_outside_1_to_max_k_is_refused(db_conn, k):
    with pytest.raises(ValueError):
        await search_chunks(db_conn, vector(1, 0), MODEL, k=k)


async def test_a_vector_of_the_wrong_size_is_refused(db_conn):
    with pytest.raises(ValueError):
        await search_chunks(db_conn, [1.0, 0.0], MODEL)  # 2 numbers, not 384
