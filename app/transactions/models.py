"""The tables: categories and transactions.

Each class below is one table in Postgres. Alembic reads these classes and
writes the CREATE TABLE steps for us (see alembic/env.py).
"""
from datetime import date
from decimal import Decimal

from sqlalchemy import CheckConstraint, ForeignKey, Index, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base

# The fixed list the import (and later the AI) picks from.
# The import adds any that are missing, so this list is the single source of truth.
DEFAULT_CATEGORIES: tuple[str, ...] = (
    "Food",
    "Groceries",
    "Transport",
    "Shopping",
    "Bills",
    "Rent",
    "EMI",
    "Investment",
    "Salary",
    "Health",
    "Entertainment",
    "Transfers",
)


class Category(Base):
    """A spending category, like Food or Transport."""

    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(50), unique=True)


class Transaction(Base):
    """One line from a bank statement."""

    __tablename__ = "transactions"
    __table_args__ = (
        # 0 would be neither money in nor money out.
        CheckConstraint("amount <> 0", name="amount_not_zero"),
        # Who set the category: a keyword rule, the AI, or the user by hand (or empty).
        CheckConstraint(
            "category_source IN ('rule', 'ai', 'user')",
            name="category_source_allowed",
        ),
        # Fast "spend per category for one month": jump to the dates first, then the category.
        Index("ix_transactions_date_category", "txn_date", "category_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    txn_date: Mapped[date]
    # Exactly as the bank wrote it, e.g. "UPI/DR/345864938384/SWIGGY/YESB".
    description: Mapped[str] = mapped_column(Text)
    # The clean name pulled out of the description, e.g. "SWIGGY".
    merchant: Mapped[str] = mapped_column(String(100))
    # Exact money. Negative = money out, positive = money in.
    amount: Mapped[Decimal] = mapped_column(Numeric(12, 2))
    # Empty until a rule, the AI or the user sets it.
    category_id: Mapped[int | None] = mapped_column(ForeignKey("categories.id"))
    category_source: Mapped[str | None] = mapped_column(String(10))
    # Hash of date + description + amount + occurrence number.
    # UNIQUE means Postgres itself refuses a second copy of the same row.
    fingerprint: Mapped[str] = mapped_column(String(64), unique=True)
