"""Fill in categories the keyword rules left empty, using Gemini + a Redis cache.

Only rows with no category are touched, so a category set by a rule or by you
is never overwritten. Gemini is asked once per merchant, not once per row.
Safe to run again: merchants already categorised are not selected.

Run it with: python -m app.transactions.categorise_unknown
"""
import asyncio
import logging
import sys
from collections import Counter
from dataclasses import dataclass

from google import genai
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.config import get_settings
from app.core.db import engine
from app.core.redis import redis_client
from app.transactions.categoriser import (
    CategoryCache,
    CategoryGuesser,
    GeminiCategoryGuesser,
    GuessAuthError,
    MerchantCategoryCache,
    gemini_http_options,
    resolve_categories,
)

logger = logging.getLogger(__name__)

CATEGORY_SOURCE_AI = "ai"

UNKNOWN_MERCHANTS = text(
    """
    SELECT merchant, MIN(description) AS example
    FROM transactions
    WHERE category_id IS NULL
    GROUP BY merchant
    ORDER BY merchant
    """
)
SELECT_CATEGORIES = text("SELECT name, id FROM categories")
# "AND category_id IS NULL" again, so a row someone categorised meanwhile is left alone.
SET_CATEGORY = text(
    """
    UPDATE transactions
    SET category_id = :category_id, category_source = :source
    WHERE merchant = :merchant AND category_id IS NULL
    """
)


@dataclass(frozen=True)
class Summary:
    merchants: int
    from_cache: int
    from_ai: int
    unsure: int
    failed: int
    rows_updated: int


async def categorise_unknown(
    conn: AsyncConnection, guesser: CategoryGuesser, cache: CategoryCache
) -> Summary:
    """Categorise every merchant that still has empty rows. The caller commits."""
    merchants = [(merchant, example) for merchant, example in await conn.execute(UNKNOWN_MERCHANTS)]
    category_ids = {name: category_id for name, category_id in await conn.execute(SELECT_CATEGORIES)}
    # Cache first, then ONE request to the AI for everything not cached.
    results = await resolve_categories(merchants, guesser, cache)
    sources = Counter(result.source for result in results.values())
    rows_updated = 0
    for merchant, result in results.items():
        if result.category is None:
            logger.info("%-20s → left empty (%s)", merchant, result.source)
            continue
        updated = await conn.execute(
            SET_CATEGORY,
            {
                "category_id": category_ids[result.category],
                "source": CATEGORY_SOURCE_AI,
                "merchant": merchant,
            },
        )
        rows_updated += updated.rowcount
        logger.info("%-20s → %s (%s)", merchant, result.category, result.source)
    return Summary(
        merchants=len(merchants),
        from_cache=sources["cache"],
        from_ai=sources["llm"],
        unsure=sources["unsure"],
        failed=sources["failed"],
        rows_updated=rows_updated,
    )


async def run() -> Summary:
    settings = get_settings()
    client = genai.Client(api_key=settings.gemini_api_key, http_options=gemini_http_options())
    guesser = GeminiCategoryGuesser(client, model=settings.gemini_fast_model)
    cache = MerchantCategoryCache(redis_client)
    try:
        async with engine.begin() as conn:  # one transaction: all updates, or none
            return await categorise_unknown(conn, guesser, cache)
    finally:
        await client.aio.aclose()
        await redis_client.aclose()
        await engine.dispose()


def main() -> int:
    if not get_settings().gemini_api_key:
        logger.error("GEMINI_API_KEY is empty. Create a key in Google AI Studio and add it to .env.")
        return 1
    try:
        summary = asyncio.run(run())
    except GuessAuthError:
        logger.error("Gemini rejected the API key. Check GEMINI_API_KEY in .env. Nothing was changed.")
        return 1
    except (OSError, RedisConnectionError) as exc:  # Postgres raises OSError; Redis its own error
        logger.error("Could not reach Postgres or Redis (%s). Try: docker compose up -d", exc)
        return 1
    logger.info(
        "Merchants: %d (cache %d, Gemini %d, unsure %d, failed %d). Rows updated: %d.",
        summary.merchants,
        summary.from_cache,
        summary.from_ai,
        summary.unsure,
        summary.failed,
        summary.rows_updated,
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Hide the libraries' chatter ("HTTP Request: POST ...", "AFC is enabled ...");
    # their warnings and errors still show.
    for noisy_library in ("httpx", "httpx2", "google_genai"):
        logging.getLogger(noisy_library).setLevel(logging.WARNING)
    sys.exit(main())
