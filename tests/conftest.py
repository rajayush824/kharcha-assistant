"""Test setup shared by every test file.

If there is no .env (for example on a fresh clone), fill in dummy settings so
the app can still be imported. With a .env, tests use its real database, and
database tests undo everything they write (see the db_conn fixture).
Real environment variables always win.
"""
import os
from pathlib import Path

if not Path(".env").exists():
    os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5433/test")
    os.environ.setdefault("REDIS_URL", "redis://localhost:6380/0")

from collections.abc import AsyncIterator  # noqa: E402  (settings above must come first)

import pytest  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine  # noqa: E402
from sqlalchemy.pool import NullPool  # noqa: E402

from app.core.config import get_settings  # noqa: E402


@pytest.fixture
async def db_conn() -> AsyncIterator[AsyncConnection]:
    """A connection inside a transaction that is always rolled back, so nothing is kept.

    Skips the test if Postgres isn't running.
    """
    engine = create_async_engine(get_settings().database_url, poolclass=NullPool)
    try:
        conn = await engine.connect()
    except OSError:
        await engine.dispose()
        pytest.skip("Postgres is not running (docker compose up -d)")
    transaction = await conn.begin()
    try:
        yield conn
    finally:
        await transaction.rollback()
        await conn.close()
        await engine.dispose()
