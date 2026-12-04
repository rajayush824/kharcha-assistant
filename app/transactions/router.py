"""Spending endpoints. They check the inputs, then call spend_queries for the numbers.

  GET /spend/by-category?month=2026-10       total per category for one month
  GET /spend/compare?month_a=2026-09&month_b=2026-10
                                             both months side by side, with the change
  GET /spend/top-merchants?month=2026-10&limit=5
"""
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.transactions import spend_queries
from app.transactions.schemas import (
    ByCategoryResponse,
    CompareResponse,
    TopMerchantsResponse,
)

router = APIRouter(prefix="/spend", tags=["spend"])

MAX_LIMIT = 50
DEFAULT_LIMIT = 5


SessionDep = Annotated[AsyncSession, Depends(get_session)]


def month_query(description: str) -> object:
    return Query(pattern=spend_queries.MONTH_PATTERN, description=description, examples=["2026-10"])


@router.get("/by-category", response_model=ByCategoryResponse)
async def spend_by_category(
    session: SessionDep,
    month: Annotated[str, month_query("Month as YYYY-MM")],
) -> ByCategoryResponse:
    """Money out per category for one month, biggest first."""
    return await spend_queries.spend_by_category(session, month)


@router.get("/compare", response_model=CompareResponse)
async def compare_months(
    session: SessionDep,
    month_a: Annotated[str, month_query("The earlier month, YYYY-MM")],
    month_b: Annotated[str, month_query("The later month, YYYY-MM")],
) -> CompareResponse:
    """Two months side by side per category, biggest rise first."""
    return await spend_queries.compare_months(session, month_a, month_b)


@router.get("/top-merchants", response_model=TopMerchantsResponse)
async def top_merchants(
    session: SessionDep,
    month: Annotated[str, month_query("Month as YYYY-MM")],
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT, description="How many merchants")] = DEFAULT_LIMIT,
) -> TopMerchantsResponse:
    """The merchants you paid the most in one month, with each one's share of the total."""
    return await spend_queries.top_merchants(session, month, limit)
