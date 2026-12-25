"""Load a PDF into pgvector so it can be searched. Safe to run again.

    fingerprint → read → clean → chunk each page → count tokens → embed → save

The same file with the same model is skipped. A changed file replaces the old chunks
in one transaction, so a failure never leaves half a document or two copies.

Run it with: python -m app.rag.ingest data/rag/tds-guide.pdf
"""

import asyncio
import hashlib
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pgvector import Vector
from pypdf.errors import PdfReadError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.db import engine
from app.rag.chunking import PageChunk, chunk_pages
from app.rag.embedder import EMBEDDING_MODEL, MAX_TOKENS, BgeEmbedder, Embedder
from app.rag.pdf_text import clean_page, read_pages

logger = logging.getLogger(__name__)

# Measured on the TDS guide: 200/40 peaks at 394 tokens; 300/50 reached 519.
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

FIND_DOCUMENT = text(
    "SELECT sha256, embedding_model FROM rag_documents WHERE filename = :filename"
)
# ON DELETE CASCADE removes the document's chunks too.
DELETE_DOCUMENT = text("DELETE FROM rag_documents WHERE filename = :filename")
INSERT_DOCUMENT = text(
    "INSERT INTO rag_documents (filename, sha256, pages, embedding_model)"
    " VALUES (:filename, :sha256, :pages, :embedding_model) RETURNING id"
)
# The vector travels as text like '[0.1,0.2,...]' and Postgres turns it into a vector.
INSERT_CHUNK = text(
    "INSERT INTO rag_chunks"
    " (document_id, page, chunk_index, content, token_count, embedding)"
    " VALUES (:document_id, :page, :chunk_index, :content, :token_count,"
    " CAST(:embedding AS vector))"
)


class IngestError(Exception):
    """The document can't be loaded as it is. Nothing was saved."""


class ChunkTooLongError(IngestError):
    """A chunk has more tokens than the model reads: the rest would be cut off silently."""


class NoTextError(IngestError):
    """No text at all, for example a scanned PDF (it would need OCR)."""


@dataclass(frozen=True)
class PreparedChunk:
    """A chunk ready to save: where it came from, its size and its vector."""

    chunk: PageChunk
    token_count: int
    embedding: list[float]


@dataclass(frozen=True)
class DocumentInfo:
    filename: str
    sha256: str
    pages: int
    embedding_model: str


@dataclass(frozen=True)
class IngestResult:
    filename: str
    chunks: int
    skipped: bool  # True when this exact file was already loaded with this model


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_chunks(
    pages: Sequence[str],
    embedder: Embedder,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[PreparedChunk]:
    """Clean and chunk every page, check each chunk fits the model, then embed them all."""
    chunks = chunk_pages([clean_page(page) for page in pages], size, overlap)
    if not chunks:
        raise NoTextError("no text found in the PDF (scanned pages would need OCR)")

    texts = [chunk.text for chunk in chunks]
    token_counts = embedder.count_tokens(texts)
    for chunk, count in zip(chunks, token_counts, strict=True):
        if count > MAX_TOKENS:
            raise ChunkTooLongError(
                f"page {chunk.page}, chunk {chunk.index} has {count} tokens, but the"
                f" model reads only {MAX_TOKENS}. Use a smaller chunk size."
            )

    vectors = embedder.embed(texts)
    return [
        PreparedChunk(chunk, count, vector)
        for chunk, count, vector in zip(chunks, token_counts, vectors, strict=True)
    ]


async def is_loaded(
    conn: AsyncConnection, filename: str, sha256: str, embedding_model: str
) -> bool:
    """True if this exact file was already loaded with this model."""
    row = (await conn.execute(FIND_DOCUMENT, {"filename": filename})).first()
    return row is not None and (row.sha256, row.embedding_model) == (
        sha256,
        embedding_model,
    )


async def replace_document(
    conn: AsyncConnection, document: DocumentInfo, chunks: Sequence[PreparedChunk]
) -> None:
    """Swap the document's old chunks for these ones.

    Does not commit: the caller wraps this in one transaction, so if anything fails,
    the old chunks are still there.
    """
    await conn.execute(DELETE_DOCUMENT, {"filename": document.filename})
    document_id = (
        await conn.execute(
            INSERT_DOCUMENT,
            {
                "filename": document.filename,
                "sha256": document.sha256,
                "pages": document.pages,
                "embedding_model": document.embedding_model,
            },
        )
    ).scalar_one()
    await conn.execute(
        INSERT_CHUNK,
        [
            {
                "document_id": document_id,
                "page": prepared.chunk.page,
                "chunk_index": prepared.chunk.index,
                "content": prepared.chunk.text,
                "token_count": prepared.token_count,
                "embedding": Vector(prepared.embedding).to_text(),
            }
            for prepared in chunks
        ],
    )


async def ingest_file(
    path: Path, load_embedder: Callable[[], Embedder] = BgeEmbedder
) -> IngestResult:
    sha256 = file_sha256(path)
    try:
        async with engine.connect() as conn:
            if await is_loaded(conn, path.name, sha256, EMBEDDING_MODEL):
                return IngestResult(path.name, chunks=0, skipped=True)

        pages = read_pages(path)
        embedder = load_embedder()  # several seconds, so only when there is work
        prepared = prepare_chunks(pages, embedder)
        document = DocumentInfo(path.name, sha256, len(pages), embedder.name)
        async with (
            engine.begin() as conn
        ):  # one transaction: commits at the end, or undoes all
            await replace_document(conn, document, prepared)
    finally:
        await engine.dispose()
    return IngestResult(path.name, chunks=len(prepared), skipped=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        logger.error("Usage: python -m app.rag.ingest <document.pdf>")
        return 2
    path = Path(args[0])
    if not path.is_file():
        logger.error("File not found: %s", path)
        return 1
    try:
        result = asyncio.run(ingest_file(path))
    except IngestError as exc:
        logger.error("Nothing was saved. %s", exc)
        return 1
    except PdfReadError as exc:
        logger.error("Nothing was saved. Could not read the PDF: %s", exc)
        return 1
    except OSError as exc:
        logger.error(
            "Could not reach Postgres (%s). Is Docker running?"
            " Try: docker compose up -d",
            exc,
        )
        return 1
    if result.skipped:
        logger.info("%s is already loaded (same file, same model).", result.filename)
    else:
        logger.info("Loaded %s: %d chunks saved.", result.filename, result.chunks)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
