"""The RAG tables: one row per document, one row per chunk.

Alembic reads these classes (see alembic/env.py). The ingest writes to them with plain
SQL, like the transaction import does.
"""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.rag.embedder import DIMENSIONS, MAX_TOKENS


class RagDocument(Base):
    """One source document, like the TDS guide."""

    __tablename__ = "rag_documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), unique=True)
    # Fingerprint of the file: the same file again means there is nothing to do.
    sha256: Mapped[str] = mapped_column(String(64))
    pages: Mapped[int]
    # Vectors from different models can't be compared, so remember which one made them.
    embedding_model: Mapped[str] = mapped_column(String(100))
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class RagChunk(Base):
    """One chunk of one page, with its vector."""

    __tablename__ = "rag_chunks"
    __table_args__ = (
        # Postgres itself refuses a second copy of the same chunk.
        UniqueConstraint(
            "document_id", "page", "chunk_index", name="rag_chunk_position"
        ),
        CheckConstraint("page >= 1", name="rag_chunk_page_from_1"),
        # The ingest refuses longer chunks; this is the database's own safety net.
        CheckConstraint(f"token_count <= {MAX_TOKENS}", name="rag_chunk_fits_model"),
        # HNSW index for cosine distance (<=>). The operator class must match the
        # operator, or Postgres won't use the index.
        Index(
            "ix_rag_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # GIN index for keyword search: from each word to the chunks containing it.
        Index("ix_rag_chunks_content_tsv", "content_tsv", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # Deleting a document deletes its chunks too (that's how a re-ingest replaces them).
    document_id: Mapped[int] = mapped_column(
        ForeignKey("rag_documents.id", ondelete="CASCADE")
    )
    page: Mapped[int]  # from 1, like the PDF viewer: for "see page 7"
    chunk_index: Mapped[int]  # position within its page, from 0
    content: Mapped[str] = mapped_column(Text)  # the words the LLM will read
    token_count: Mapped[int]
    embedding: Mapped[list[float]] = mapped_column(Vector(DIMENSIONS))
    # The chunk's words for keyword search: lower-cased, stemmed
    # ("rates" -> "rate"), common words like "the" dropped. Postgres fills it in.
    content_tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', content)", persisted=True)
    )
