"""Keyword search over the chunks.

Needs Postgres (docker compose up -d); everything written is rolled back.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.rag.chunking import PageChunk
from app.rag.embedder import DIMENSIONS
from app.rag.ingest import DocumentInfo, PreparedChunk, replace_document
from app.rag.search import MAX_K, keyword_search

pytestmark = pytest.mark.integration

# The real TDS chunks were made by bge, so these tests never see them.
MODEL = "fake-model"
ANY_VECTOR = [1.0] + [0.0] * (DIMENSIONS - 1)  # keyword search ignores the vectors


def chunk(page: int, text: str) -> PreparedChunk:
    return PreparedChunk(PageChunk(page=page, index=0, text=text), 10, ANY_VECTOR)


async def save(
    conn: AsyncConnection, filename: str, model: str, chunks: list[PreparedChunk]
) -> None:
    document = DocumentInfo(filename, sha256="a" * 64, pages=10, embedding_model=model)
    await replace_document(conn, document, chunks)


@pytest.fixture
async def guide(db_conn: AsyncConnection) -> AsyncConnection:
    """guide.pdf: every chunk says "TDS"; only one says "rent", only one "salary"."""
    await save(
        db_conn,
        "guide.pdf",
        MODEL,
        [
            chunk(1, "Form 16A must be issued within 15 days by the deductor."),
            chunk(2, "TDS at 10% on rent for land and buildings."),
            chunk(3, "TDS on salary is deducted by the employer."),
            chunk(4, "TDS deposited late attracts interest."),
        ],
    )
    return db_conn


async def test_the_chunk_with_the_rare_word_comes_first(guide):
    hits = await keyword_search(guide, "What is the TDS rate on rent?", MODEL)

    first = hits[0]
    assert (first.filename, first.page, first.chunk_index) == ("guide.pdf", 2, 0)
    assert first.content == "TDS at 10% on rent for land and buildings."
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits), reverse=True
    )


async def test_a_chunk_needs_only_one_of_the_question_words(guide):
    # No chunk says "happens", "give" or "slip": with AND this would find nothing.
    hits = await keyword_search(
        guide, "What happens if I don't give my salary slip?", MODEL
    )

    assert [hit.page for hit in hits] == [3]


async def test_words_match_by_their_stem(guide):
    renting = await keyword_search(guide, "Renting", MODEL)
    salaries = await keyword_search(guide, "Salaries", MODEL)

    assert [hit.page for hit in renting] == [2]
    assert [hit.page for hit in salaries] == [3]


async def test_chunks_without_any_of_the_words_are_left_out(guide):
    assert await keyword_search(guide, "GST on restaurant food", MODEL) == []


@pytest.mark.parametrize("question", ["What is the?", "", "   "])
async def test_a_question_with_no_searchable_words_finds_nothing(guide, question):
    assert await keyword_search(guide, question, MODEL) == []


async def test_odd_characters_in_the_question_are_just_text(guide):
    hits = await keyword_search(
        guide, "194-IA's rule: (TDS) on rent!? & | ! <-> ' \" :*", MODEL
    )

    assert hits[0].page == 2


async def test_sql_in_the_question_is_never_run(guide):
    hits = await keyword_search(guide, "rent'; DROP TABLE rag_chunks; --", MODEL)

    assert [hit.page for hit in hits] == [2]
    still_there = await guide.execute(text("SELECT count(*) FROM rag_chunks"))
    assert still_there.scalar_one() > 0


async def test_chunks_made_by_another_model_are_never_returned(guide):
    await save(guide, "other.pdf", "other-model", [chunk(1, "Rent rent rent.")])

    hits = await keyword_search(guide, "rent", MODEL)

    assert [(hit.filename, hit.page) for hit in hits] == [("guide.pdf", 2)]


async def test_k_is_the_most_chunks_returned(guide):
    hits = await keyword_search(guide, "TDS", MODEL, k=2)

    assert len(hits) == 2


@pytest.mark.parametrize("k", [0, -1, MAX_K + 1])
async def test_k_outside_1_to_max_k_is_refused(guide, k):
    with pytest.raises(ValueError, match="k must be between"):
        await keyword_search(guide, "rent", MODEL, k=k)
