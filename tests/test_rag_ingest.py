"""Loading a document into pgvector.

A fake embedder stands in for the real model, so these run in milliseconds.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection

from app.rag.chunking import PageChunk
from app.rag.embedder import DIMENSIONS
from app.rag.ingest import (
    ChunkTooLongError,
    DocumentInfo,
    NoTextError,
    PreparedChunk,
    is_loaded,
    prepare_chunks,
    replace_document,
)

FOOTER = "Downloaded/Printed from www.incometaxindia.gov.in Page 1 of 44"


def unit_vector(position: int) -> list[float]:
    """384 numbers, all 0 except a 1 at one position: easy to tell apart."""
    return [1.0 if i == position else 0.0 for i in range(DIMENSIONS)]


class FakeEmbedder:
    """Counts tokens as words × tokens_per_word; gives the n-th text the n-th unit vector."""

    name = "fake-model"

    def __init__(self, tokens_per_word: int = 1) -> None:
        self.tokens_per_word = tokens_per_word
        self.embedded: list[str] = []

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(t.split()) * self.tokens_per_word for t in texts]

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [unit_vector(i) for i in range(len(texts))]


# --- prepare_chunks: clean, chunk, check, embed --------------


def test_chunks_are_cleaned_and_keep_their_page_numbers():
    pages = [f"Certiﬁcate rules\n{FOOTER}", f"TDS rates\n{FOOTER}"]

    prepared = prepare_chunks(pages, FakeEmbedder(), size=200, overlap=40)

    assert [p.chunk for p in prepared] == [
        PageChunk(page=1, index=0, text="Certificate rules"),
        PageChunk(page=2, index=0, text="TDS rates"),
    ]
    assert [p.token_count for p in prepared] == [2, 2]
    assert prepared[1].embedding == unit_vector(1)


def test_a_chunk_over_512_tokens_stops_everything_and_names_its_page():
    embedder = FakeEmbedder(tokens_per_word=3)  # 200 words → 600 "tokens"
    pages = ["short page", " ".join(["194DA"] * 200)]

    with pytest.raises(ChunkTooLongError, match="page 2, chunk 0 has 600 tokens"):
        prepare_chunks(pages, embedder, size=200, overlap=40)
    assert embedder.embedded == []  # checked before the slow embedding step


def test_a_pdf_with_no_text_is_refused():
    with pytest.raises(NoTextError):
        prepare_chunks(["", f"\n{FOOTER}\n"], FakeEmbedder())


# --- saving: needs Postgres (docker compose up -d) ------------------------------

DOCUMENT = DocumentInfo(
    "guide.pdf", sha256="a" * 64, pages=2, embedding_model="fake-model"
)
CHUNKS = [
    PreparedChunk(PageChunk(page=1, index=0, text="Form 16A rules"), 3, unit_vector(0)),
    PreparedChunk(PageChunk(page=2, index=0, text="TDS on rent"), 3, unit_vector(1)),
]
COUNT_CHUNKS = text(
    "SELECT count(*) FROM rag_chunks c"
    " JOIN rag_documents d ON d.id = c.document_id WHERE d.filename = 'guide.pdf'"
)


@pytest.mark.integration
async def test_the_document_and_its_chunks_are_saved_and_searchable(
    db_conn: AsyncConnection,
):
    await replace_document(db_conn, DOCUMENT, CHUNKS)

    assert (await db_conn.execute(COUNT_CHUNKS)).scalar_one() == 2
    # Exact search, not the approximate HNSW index (see tests/test_rag_search.py).
    await db_conn.execute(text("SET LOCAL enable_indexscan = off"))
    # The nearest chunk to "the second unit vector" is page 2's chunk, at distance 0.
    nearest = (
        await db_conn.execute(
            text(
                "SELECT page, content, embedding <=> CAST(:query AS vector) AS distance"
                " FROM rag_chunks ORDER BY distance LIMIT 1"
            ),
            {"query": str(unit_vector(1))},
        )
    ).one()
    assert (nearest.page, nearest.content, nearest.distance) == (2, "TDS on rent", 0)


@pytest.mark.integration
async def test_saving_again_replaces_the_chunks_instead_of_adding_copies(
    db_conn: AsyncConnection,
):
    await replace_document(db_conn, DOCUMENT, CHUNKS)
    await replace_document(db_conn, DOCUMENT, CHUNKS[:1])

    assert (await db_conn.execute(COUNT_CHUNKS)).scalar_one() == 1


@pytest.mark.integration
async def test_is_loaded_only_for_the_same_file_and_the_same_model(
    db_conn: AsyncConnection,
):
    await replace_document(db_conn, DOCUMENT, CHUNKS)

    assert await is_loaded(db_conn, "guide.pdf", "a" * 64, "fake-model")
    assert not await is_loaded(
        db_conn, "guide.pdf", "b" * 64, "fake-model"
    )  # file changed
    assert not await is_loaded(
        db_conn, "guide.pdf", "a" * 64, "other-model"
    )  # model changed
    assert not await is_loaded(
        db_conn, "other.pdf", "a" * 64, "fake-model"
    )  # never loaded


@pytest.mark.integration
async def test_the_database_itself_refuses_a_chunk_over_512_tokens(
    db_conn: AsyncConnection,
):
    too_long = PreparedChunk(PageChunk(page=1, index=0, text="x"), 513, unit_vector(0))

    with pytest.raises(IntegrityError, match="rag_chunk_fits_model"):
        await replace_document(db_conn, DOCUMENT, [too_long])
