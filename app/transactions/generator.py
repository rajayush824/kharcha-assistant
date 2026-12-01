"""Sample bank-statement generator for the public demo.

Writes data/sample_transactions.csv in the shape of a typical Indian bank
statement export: date, description, withdrawal, deposit. The same seed always
produces the same file, so anyone who clones the repo gets the same demo.

The data has patterns worth asking about: summer electricity bills, a
festival-season shopping spike in October, and a few merchants your keyword
rules won't know (those are for the LLM in Weekend 2).

Run it with: python -m app.transactions.generator
"""
import csv
import logging
import random
from datetime import date, timedelta
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)

SEED = 42
START = date(2026, 5, 1)
MONTHS = 6
OUT_FILE = Path("data/sample_transactions.csv")
FESTIVE_MONTH = 10
FESTIVE_BOOST = 3.0
REF_MIN, REF_MAX = 10**11, 10**12 - 1


class DailySpend(NamedTuple):
    template: str
    min_amount: int
    max_amount: int
    chance: float  # probability of one such payment on any given day
    festive: bool = False  # more likely during FESTIVE_MONTH


class MonthlyEntry(NamedTuple):
    day: int
    template: str
    amount: int
    is_credit: bool = False


class Row(NamedTuple):
    txn_date: date
    description: str
    withdrawal: int | None
    deposit: int | None


DAILY_SPENDS: tuple[DailySpend, ...] = (
    DailySpend("UPI/DR/{ref}/SWIGGY/YESB", 180, 650, 0.25),
    DailySpend("UPI/DR/{ref}/ZOMATO/HDFC", 200, 700, 0.15),
    DailySpend("UPI/DR/{ref}/BLINKIT/ICIC", 150, 1200, 0.20, festive=True),
    DailySpend("UPI/DR/{ref}/UBER INDIA/AXIS", 120, 450, 0.20),
    DailySpend("UPI/DR/{ref}/OLA CABS/SBIN", 100, 400, 0.10),
    DailySpend("POS/{ref}/AMAZON PAY INDIA", 300, 4000, 0.06, festive=True),
    DailySpend("UPI/DR/{ref}/SHARMA GENERAL STORE/PYTM", 50, 600, 0.30),
    # Less common merchants that simple keyword rules are likely to miss
    DailySpend("UPI/DR/{ref}/APOLLO PHARMACY/HDFC", 120, 900, 0.03),
    DailySpend("UPI/DR/{ref}/BOOKMYSHOW/ICIC", 250, 800, 0.03, festive=True),
    DailySpend("POS/{ref}/DECATHLON SPORTS", 500, 3500, 0.015),
    DailySpend("UPI/DR/{ref}/MOHIT KUMAR/OKAXIS", 200, 2000, 0.04),
)

MONTHLY_ENTRIES: tuple[MonthlyEntry, ...] = (
    MonthlyEntry(1, "NEFT/CR/{ref}/ACME TECH PVT LTD/SALARY", 95000, is_credit=True),
    MonthlyEntry(3, "UPI/DR/{ref}/RENT/R K VERMA", 22000),
    MonthlyEntry(5, "ACH/DR/{ref}/HDFC BANK LOAN EMI", 8500),
    MonthlyEntry(7, "ACH/DR/{ref}/ZERODHA MF SIP", 5000),
    MonthlyEntry(12, "UPI/DR/{ref}/CULTFIT MEMBERSHIP/YESB", 1499),
    MonthlyEntry(15, "UPI/DR/{ref}/JIO PREPAID RECHARGE", 299),
)

# Electricity costs more in the summer months, so seasonal questions have real answers.
ELECTRICITY_DAY = 10
ELECTRICITY_TEMPLATE = "BBPS/DR/{ref}/ELECTRICITY BILL PAYMENT"
ELECTRICITY_BY_MONTH = {5: 2600, 6: 2900, 7: 2400, 8: 1700, 9: 1500, 10: 1300}


def _ref(rng: random.Random) -> str:
    """A 12-digit reference number, like the UPI reference on real statements."""
    return str(rng.randint(REF_MIN, REF_MAX))


def _months_after(start: date, months: int) -> date:
    index = start.month - 1 + months
    return date(start.year + index // 12, index % 12 + 1, 1)


def _row(txn_date: date, description: str, amount: int, is_credit: bool) -> Row:
    if is_credit:
        return Row(txn_date, description, None, amount)
    return Row(txn_date, description, amount, None)


def _rows_for_day(day: date, rng: random.Random) -> list[Row]:
    rows = [
        _row(day, entry.template.format(ref=_ref(rng)), entry.amount, entry.is_credit)
        for entry in MONTHLY_ENTRIES
        if entry.day == day.day
    ]
    if day.day == ELECTRICITY_DAY and day.month in ELECTRICITY_BY_MONTH:
        bill = ELECTRICITY_BY_MONTH[day.month]
        rows.append(_row(day, ELECTRICITY_TEMPLATE.format(ref=_ref(rng)), bill, False))
    for spend in DAILY_SPENDS:
        boost = FESTIVE_BOOST if spend.festive and day.month == FESTIVE_MONTH else 1.0
        if rng.random() < spend.chance * boost:
            amount = rng.randint(spend.min_amount, spend.max_amount)
            rows.append(_row(day, spend.template.format(ref=_ref(rng)), amount, False))
    return rows


def generate(seed: int = SEED, start: date = START, months: int = MONTHS) -> list[Row]:
    """Every transaction from `start` for `months` months, oldest first."""
    rng = random.Random(seed)
    end = _months_after(start, months)
    rows: list[Row] = []
    day = start
    while day < end:
        rows.extend(_rows_for_day(day, rng))
        day += timedelta(days=1)
    return rows


def write_csv(rows: list[Row], out_file: Path = OUT_FILE) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "description", "withdrawal", "deposit"])
        for row in rows:
            writer.writerow(
                [row.txn_date.isoformat(), row.description, row.withdrawal or "", row.deposit or ""]
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = generate()
    write_csv(rows)
    logger.info("Wrote %d transactions to %s", len(rows), OUT_FILE)


if __name__ == "__main__":
    main()
