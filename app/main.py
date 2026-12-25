"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response, status
from sqlalchemy import text

from app.agent.router import router as agent_router
from app.core.db import engine
from app.core.redis import redis_client
from app.rag.router import router as rag_router
from app.transactions.router import router as spend_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    await redis_client.aclose()
    await engine.dispose()


app = FastAPI(title="Kharcha Assistan", lifespan=lifespan)
app.include_router(spend_router)
app.include_router(agent_router)
app.include_router(rag_router)


@app.get("/health/live")
async def live() -> dict[str, str]:
    """Liveness: the process is up. Touches no dependencies."""
    return {"status": "ok"}


@app.get("/health/ready")
async def ready(response: Response) -> dict[str, str]:
    """Readiness: Postgres and Redis both answer. Returns 503 if either is down."""
    checks = {"postgres": "ok", "redis": "ok"}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("Postgres readiness check failed: %r", exc)
        checks["postgres"] = f"down: {type(exc).__name__}"
    try:
        await redis_client.ping()
    except Exception as exc:
        logger.warning("Redis readiness check failed: %r", exc)
        checks["redis"] = f"down: {type(exc).__name__}"
    if any(value != "ok" for value in checks.values()):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return checks
