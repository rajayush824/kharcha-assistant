"""Load a bank-statement CSV into Postgres. Safe to run twice.

Each row gets a signed amount, a clean merchant name, a category from simple
keyword rules (unknown merchants stay empty for the AI in Weekend 2), and a
fingerprint. Rows are saved with INSERT ... ON CONFLICT DO NOTHING, so a row
that is already in the database is skipped instead of saved twice.

Run it with: python -m app.transactions.ingest data/sample_transactions.csv
"""
import asyncio
import csv
import hashlib
import logging
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.db import engine
from app.transactions.models import DEFAULT_CATEGORIES

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = ("date", "description", "withdrawal", "deposit")
FIRST_DATA_LINE = 2  # line 1 of the file is the header
CENTS = Decimal("0.01")
MERCHANT_MAX_LENGTH = 100  # matches String(100) in models.py
POS_MERCHANT_POSITION = 2  # POS/<ref>/AMAZON PAY INDIA
DEFAULT_MERCHANT_POSITION = 3  # UPI/DR/<ref>/SWIGGY/YESB
CATEGORY_SOURCE_RULE = "rule"

# Checked in order; the first keyword found in the description wins.
# Some merchants are left out on purpose: the AI categorises them in Weekend 2.
KEYWORD_RULES: tuple[tuple[str, str], ...] = (
    ("SALARY", "Salary"),
    ("SWIGGY", "Food"),
    ("ZOMATO", "Food"),
    ("BLINKIT", "Groceries"),
    ("GENERAL STORE", "Groceries"),
    ("UBER", "Transport"),
    ("OLA CABS", "Transport"),
    ("AMAZON", "Shopping"),
    ("ELECTRICITY", "Bills"),
    ("JIO", "Bills"),
    ("RENT", "Rent"),
    ("LOAN EMI", "EMI"),
    ("ZERODHA", "Investment"),
    ("SIP", "Investment"),
    ("CULTFIT", "Health"),
)

# \b means "word edge", so RENT matches "RENT" but not "TORRENT".
_RULE_PATTERNS = tuple(
    (re.compile(rf"\b{re.escape(keyword)}\b"), category) for keyword, category in KEYWORD_RULES
)

INSERT_CATEGORY = text("INSERT INTO categories (name) VALUES (:name) ON CONFLICT (name) DO NOTHING")
SELECT_CATEGORIES = text("SELECT name, id FROM categories")
COUNT_TRANSACTIONS = text("SELECT count(*) FROM transactions")
INSERT_TRANSACTION = text(
    """
    INSERT INTO transactions
        (txn_date, description, merchant, amount, category_id, category_source, fingerprint)
    VALUES
        (:txn_date, :description, :merchant, :amount, :category_id, :category_source, :fingerprint)
    ON CONFLICT (fingerprint) DO NOTHING
    """
)


class StatementError(ValueError):
    """The file can't be imported as it is. The message says which line and why."""


@dataclass(frozen=True)
class ParsedRow:
    """One CSV line, cleaned up and ready to save."""

    txn_date: date
    description: str
    merchant: str
    amount: Decimal
    category: str | None
    fingerprint: str


@dataclass(frozen=True)
class ImportResult:
    read: int
    inserted: int

    @property
    def skipped(self) -> int:
        return self.read - self.inserted


# --- Step 1-4: turn one CSV line into a clean row (no database needed) ----


def parse_date(raw: str) -> date:
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        raise ValueError(f"date must look like 2026-05-01, got {raw!r}") from None


def parse_amount(withdrawal: str, deposit: str) -> Decimal:
    """Money out becomes negative, money in positive. Exactly one must be filled."""
    withdrawal, deposit = withdrawal.strip(), deposit.strip()
    if bool(withdrawal) == bool(deposit):
        raise ValueError("exactly one of withdrawal or deposit must be filled")
    raw = withdrawal or deposit
    try:
        value = Decimal(raw.replace(",", ""))  # "1,23,456.50" -> 123456.50
    except InvalidOperation:
        raise ValueError(f"amount is not a number: {raw!r}") from None
    if not value.is_finite() or value <= 0:
        raise ValueError(f"amount must be more than 0, got {raw!r}")
    value = value.quantize(CENTS)
    return -value if withdrawal else value


def extract_merchant(description: str) -> str:
    """UPI/DR/<ref>/SWIGGY/YESB -> SWIGGY. Unknown shapes keep the whole text."""
    parts = [part.strip() for part in description.split("/")]
    position = POS_MERCHANT_POSITION if parts[0] == "POS" else DEFAULT_MERCHANT_POSITION
    if len(parts) > position and parts[position]:
        return parts[position][:MERCHANT_MAX_LENGTH]
    return description.strip()[:MERCHANT_MAX_LENGTH]


def categorise(description: str) -> str | None:
    """The category from the first matching keyword, or None if no rule knows it."""
    upper = description.upper()
    for pattern, category in _RULE_PATTERNS:
        if pattern.search(upper):
            return category
    return None


def make_fingerprint(txn_date: date, description: str, amount: Decimal, occurrence: int) -> str:
    """A 64-character code built only from the row's content.

    `occurrence` is 1 for the first identical row in the file, 2 for the second,
    and so on, so two real, identical payments on one day are both kept.
    """
    key = f"{txn_date.isoformat()}|{description}|{amount:.2f}|{occurrence}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _parse_line(raw: Mapping[str, str | None]) -> tuple[date, str, Decimal]:
    description = " ".join((raw.get("description") or "").split())  # tidy extra spaces
    if not description:
        raise ValueError("description is empty")
    txn_date = parse_date(raw.get("date") or "")
    amount = parse_amount(raw.get("withdrawal") or "", raw.get("deposit") or "")
    return txn_date, description, amount


def build_rows(csv_rows: Iterable[Mapping[str, str | None]]) -> list[ParsedRow]:
    """Clean up every line. Stops at the first broken line and names it."""
    seen: Counter[tuple[date, str, Decimal]] = Counter()
    rows: list[ParsedRow] = []
    for line_number, raw in enumerate(csv_rows, start=FIRST_DATA_LINE):
        try:
            txn_date, description, amount = _parse_line(raw)
        except ValueError as exc:
            raise StatementError(f"line {line_number}: {exc}") from None
        seen[(txn_date, description, amount)] += 1
        rows.append(
            ParsedRow(
                txn_date=txn_date,
                description=description,
                merchant=extract_merchant(description),
                amount=amount,
                category=categorise(description),
                fingerprint=make_fingerprint(
                    txn_date, description, amount, seen[(txn_date, description, amount)]
                ),
            )
        )
    return rows


def read_csv(path: Path) -> list[ParsedRow]:
    # utf-8-sig also handles the invisible marker Excel adds to the start of CSV files.
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = set(EXPECTED_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise StatementError(
                f"missing columns {sorted(missing)}; expected {', '.join(EXPECTED_COLUMNS)}"
            )
        return build_rows(reader)


# --- Step 5: save (the caller decides when to commit) ---------------------


async def save(conn: AsyncConnection, rows: Sequence[ParsedRow]) -> int:
    """Save the rows, skipping any already in the database. Returns how many were new.

    Does not commit: the caller wraps this in one transaction, so either every
    row is saved or none are.
    """
    await conn.execute(INSERT_CATEGORY, [{"name": name} for name in DEFAULT_CATEGORIES])
    category_ids = {name: category_id for name, category_id in await conn.execute(SELECT_CATEGORIES)}
    if not rows:
        return 0

    before = (await conn.execute(COUNT_TRANSACTIONS)).scalar_one()
    await conn.execute(
        INSERT_TRANSACTION,
        [
            {
                "txn_date": row.txn_date,
                "description": row.description,
                "merchant": row.merchant,
                "amount": row.amount,
                # [] not .get(): a rule naming a missing category should fail loudly.
                "category_id": category_ids[row.category] if row.category else None,
                "category_source": CATEGORY_SOURCE_RULE if row.category else None,
                "fingerprint": row.fingerprint,
            }
            for row in rows
        ],
    )
    after = (await conn.execute(COUNT_TRANSACTIONS)).scalar_one()
    return after - before


async def import_file(path: Path) -> ImportResult:
    rows = read_csv(path)
    try:
        async with engine.begin() as conn:  # one transaction: commits at the end, or undoes all
            inserted = await save(conn, rows)
    finally:
        await engine.dispose()
    return ImportResult(read=len(rows), inserted=inserted)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        logger.error("Usage: python -m app.transactions.ingest <statement.csv>")
        return 2
    path = Path(args[0])
    if not path.is_file():
        logger.error("File not found: %s", path)
        return 1
    try:
        result = asyncio.run(import_file(path))
    except StatementError as exc:
        logger.error("Nothing was imported. %s", exc)
        return 1
    except OSError as exc:
        logger.error("Could not reach Postgres (%s). Is Docker running? Try: docker compose up -d", exc)
        return 1
    logger.info(
        "Read %d rows. Inserted %d, skipped %d (already saved).",
        result.read,
        result.inserted,
        result.skipped,
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
