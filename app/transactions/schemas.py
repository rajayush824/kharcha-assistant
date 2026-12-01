"""The shapes of the /spend JSON replies.

FastAPI uses these to build the reply and the /docs page. Money is Decimal,
which goes out as text like "500.00", so nothing gets rounded on the way.
"""
from decimal import Decimal

from pydantic import BaseModel


class CategorySpend(BaseModel):
    category: str
    spent: Decimal
    payments: int


class ByCategoryResponse(BaseModel):
    month: str
    total_spent: Decimal
    categories: list[CategorySpend]


class CategoryChange(BaseModel):
    category: str
    month_a: Decimal
    month_b: Decimal
    change: Decimal
    change_pct: Decimal | None  # None when month A was 0: can't divide by zero


class CompareResponse(BaseModel):
    month_a: str
    month_b: str
    total_a: Decimal
    total_b: Decimal
    categories: list[CategoryChange]


class MerchantSpend(BaseModel):
    merchant: str
    spent: Decimal
    payments: int
    share_pct: Decimal  # share of ALL money out that month


class TopMerchantsResponse(BaseModel):
    month: str
    merchants: list[MerchantSpend]
