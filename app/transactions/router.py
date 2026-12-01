"""Spending endpoints. The SQL is written by hand.

  GET /spend/by-category?month=2026-10       total per category for one month
  GET /spend/compare?month_a=2026-09&month_b=2026-10
                                             both months side by side, with the change
  GET /spend/top-merchants?month=2026-10&limit=5

Every query filters months with a date range (>= the 1st, < the 1st of the next
month), never date_trunc(txn_date), so Postgres can use ix_transactions_date_category.
Only money out counts as spending (amount < 0); the sign is flipped for display.
"""
from datetime import date
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.transactions.schemas import (
    ByCategoryResponse,
    CategoryChange,
    CategorySpend,
    CompareResponse,
    MerchantSpend,
    TopMerchantsResponse,
)

router = APIRouter(prefix="/spend", tags=["spend"])

UNCATEGORISED = "Uncategorised"
ZERO = Decimal("0.00")
ONE_DECIMAL = Decimal("0.1")
DECEMBER = 12
MAX_LIMIT = 50
DEFAULT_LIMIT = 5
MONTH_PATTERN = r"^(19|20)\d{2}-(0[1-9]|1[0-2])$"  # 2026-10; years 1900-2099

SessionDep = Annotated[AsyncSession, Depends(get_session)]


def month_query(description: str) -> object:
    return Query(pattern=MONTH_PATTERN, description=description, examples=["2026-10"])


BY_CATEGORY = text(
    """
    SELECT COALESCE(c.name, :uncategorised) AS category,
           -SUM(t.amount)                   AS spent,
           COUNT(*)                         AS payments
    FROM transactions t
    LEFT JOIN categories c ON c.id = t.category_id   -- LEFT keeps uncategorised rows
    WHERE t.txn_date >= :start AND t.txn_date < :end
      AND t.amount < 0
    GROUP BY c.name
    ORDER BY spent DESC, category
    """
)

COMPARE = text(
    """
    SELECT COALESCE(c.name, :uncategorised) AS category,
           -- 0.00, not 0, so an empty month still looks like money: "0.00"
           -COALESCE(SUM(t.amount) FILTER (WHERE t.txn_date >= :a_start AND t.txn_date < :a_end), 0.00)
               AS month_a,
           -COALESCE(SUM(t.amount) FILTER (WHERE t.txn_date >= :b_start AND t.txn_date < :b_end), 0.00)
               AS month_b
    FROM transactions t
    LEFT JOIN categories c ON c.id = t.category_id
    WHERE t.amount < 0
      AND (   (t.txn_date >= :a_start AND t.txn_date < :a_end)
           OR (t.txn_date >= :b_start AND t.txn_date < :b_end))
    GROUP BY c.name
    """
)

# SUM(SUM(amount)) OVER () is a window function: the month's grand total, written
# next to every merchant row without squashing the rows. It runs before LIMIT,
# so the share is out of all spending, not just the top few.
TOP_MERCHANTS = text(
    """
    SELECT merchant,
           -SUM(amount)                                          AS spent,
           COUNT(*)                                              AS payments,
           ROUND(100 * SUM(amount) / SUM(SUM(amount)) OVER (), 1) AS share_pct
    FROM transactions
    WHERE txn_date >= :start AND txn_date < :end
      AND amount < 0
    GROUP BY merchant
    ORDER BY spent DESC, merchant
    LIMIT :limit
    """
)


def month_range(month: str) -> tuple[date, date]:
    """'2026-10' -> (2026-10-01, 2026-11-01). The end date is not included."""
    year, month_number = (int(part) for part in month.split("-"))
    start = date(year, month_number, 1)
    end = date(year + 1, 1, 1) if month_number == DECEMBER else date(year, month_number + 1, 1)
    return start, end


def percent_change(before: Decimal, after: Decimal) -> Decimal | None:
    if before == 0:
        return None  # can't divide by zero: "new this month" has no percentage
    return ((after - before) / before * 100).quantize(ONE_DECIMAL)


@router.get("/by-category", response_model=ByCategoryResponse)
async def spend_by_category(
    session: SessionDep,
    month: Annotated[str, month_query("Month as YYYY-MM")],
) -> ByCategoryResponse:
    """Money out per category for one month, biggest first."""
    start, end = month_range(month)
    result = await session.execute(
        BY_CATEGORY, {"start": start, "end": end, "uncategorised": UNCATEGORISED}
    )
    categories = [CategorySpend(**row) for row in result.mappings()]
    return ByCategoryResponse(
        month=month,
        total_spent=sum((item.spent for item in categories), ZERO),
        categories=categories,
    )


@router.get("/compare", response_model=CompareResponse)
async def compare_months(
    session: SessionDep,
    month_a: Annotated[str, month_query("The earlier month, YYYY-MM")],
    month_b: Annotated[str, month_query("The later month, YYYY-MM")],
) -> CompareResponse:
    """Two months side by side per category, biggest rise first."""
    a_start, a_end = month_range(month_a)
    b_start, b_end = month_range(month_b)
    result = await session.execute(
        COMPARE,
        {
            "a_start": a_start,
            "a_end": a_end,
            "b_start": b_start,
            "b_end": b_end,
            "uncategorised": UNCATEGORISED,
        },
    )
    changes = [
        CategoryChange(
            category=row["category"],
            month_a=row["month_a"],
            month_b=row["month_b"],
            change=row["month_b"] - row["month_a"],
            change_pct=percent_change(row["month_a"], row["month_b"]),
        )
        for row in result.mappings()
    ]
    return CompareResponse(
        month_a=month_a,
        month_b=month_b,
        total_a=sum((item.month_a for item in changes), ZERO),
        total_b=sum((item.month_b for item in changes), ZERO),
        categories=sorted(changes, key=lambda item: (-item.change, item.category)),
    )


@router.get("/top-merchants", response_model=TopMerchantsResponse)
async def top_merchants(
    session: SessionDep,
    month: Annotated[str, month_query("Month as YYYY-MM")],
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT, description="How many merchants")] = DEFAULT_LIMIT,
) -> TopMerchantsResponse:
    """The merchants you paid the most in one month, with each one's share of the total."""
    start, end = month_range(month)
    result = await session.execute(TOP_MERCHANTS, {"start": start, "end": end, "limit": limit})
    return TopMerchantsResponse(
        month=month,
        merchants=[MerchantSpend(**row) for row in result.mappings()],
    )
