"""add keyword search to rag chunks

Revision ID: a8472b5a6335
Revises: 40dc2a9a8bb2
Create Date: 2026-12-18 17:05:37.327931

Written by hand. Adds the words of each chunk, ready for keyword
search, as a column Postgres fills in by itself, plus a GIN index on it.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a8472b5a6335"
down_revision: str | Sequence[str] | None = "40dc2a9a8bb2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # GENERATED ... STORED: Postgres works it out from content on every insert or
    # update, and for the chunks already saved, so the ingest needs no change.
    # 'english' must be written out: without it to_tsvector depends on a server
    # setting, and Postgres refuses that in a generated column.
    op.add_column(
        "rag_chunks",
        sa.Column(
            "content_tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', content)", persisted=True),
            nullable=False,
        ),
    )
    # GIN = an index from each word to the chunks that contain it (like the index at
    # the back of a book).
    op.create_index(
        "ix_rag_chunks_content_tsv",
        "rag_chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_rag_chunks_content_tsv", table_name="rag_chunks")
    op.drop_column("rag_chunks", "content_tsv")
