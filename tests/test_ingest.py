from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import text

from app.transactions.ingest import (
    KEYWORD_RULES,
    StatementError,
    build_rows,
    categorise,
    extract_merchant,
    parse_amount,
    read_csv,
    save,
)
from app.transactions.models import DEFAULT_CATEGORIES
from tests.helpers import csv_row

SAMPLE_CSV = Path("data/sample_transactions.csv")


# --- amount ---------------------------------------------------------------


def test_withdrawal_becomes_a_negative_amount():
    assert parse_amount("320", "") == Decimal("-320.00")


def test_deposit_becomes_a_positive_amount():
    assert parse_amount("", "95000") == Decimal("95000.00")


def test_indian_style_commas_are_accepted():
    assert parse_amount("1,23,456.50", "") == Decimal("-123456.50")


@pytest.mark.parametrize(
    ("withdrawal", "deposit"),
    [("320", "100"), ("", ""), ("abc", ""), ("0", ""), ("-5", "")],
    ids=["both-filled", "neither-filled", "not-a-number", "zero", "negative"],
)
def test_broken_amounts_are_rejected(withdrawal, deposit):
    with pytest.raises(ValueError):
        parse_amount(withdrawal, deposit)


# --- merchant -------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "merchant"),
    [
        ("UPI/DR/345864938384/SWIGGY/YESB", "SWIGGY"),
        ("POS/123456789012/AMAZON PAY INDIA", "AMAZON PAY INDIA"),
        ("NEFT/CR/223005401501/ACME TECH PVT LTD/SALARY", "ACME TECH PVT LTD"),
        ("CASH WITHDRAWAL ATM", "CASH WITHDRAWAL ATM"),
    ],
    ids=["upi", "pos", "neft", "unknown-shape-keeps-whole-text"],
)
def test_merchant_is_pulled_out_of_the_description(description, merchant):
    assert extract_merchant(description) == merchant


# --- category -------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "category"),
    [
        ("UPI/DR/345864938384/SWIGGY/YESB", "Food"),
        ("NEFT/CR/223005401501/ACME TECH PVT LTD/SALARY", "Salary"),
        ("ACH/DR/111111111111/ZERODHA MF SIP", "Investment"),
        ("UPI/DR/111111111111/APOLLO PHARMACY/HDFC", None),
        ("BBPS/DR/111111111111/TORRENT POWER", None),
    ],
    ids=["keyword", "keyword-not-in-merchant-slot", "investment", "unknown-left-for-ai", "whole-words-only"],
)
def test_keyword_rules_set_the_category(description, category):
    assert categorise(description) == category


def test_every_rule_points_to_a_real_category():
    assert {category for _, category in KEYWORD_RULES} <= set(DEFAULT_CATEGORIES)


# --- fingerprints and rows ------------------------------------------------


def test_two_identical_payments_on_one_day_are_both_kept():
    chai = csv_row("2026-05-01", "UPI/DR/CHAI POINT/YESB", withdrawal="40")

    rows = build_rows([chai, chai])

    assert len(rows) == 2
    assert rows[0].fingerprint != rows[1].fingerprint


def test_the_same_file_always_gives_the_same_fingerprints():
    statement = [
        csv_row("2026-05-01", "UPI/DR/345864938384/SWIGGY/YESB", withdrawal="320"),
        csv_row("2026-05-01", "NEFT/CR/223005401501/ACME TECH PVT LTD/SALARY", deposit="95000"),
    ]

    first = [row.fingerprint for row in build_rows(statement)]
    second = [row.fingerprint for row in build_rows(statement)]

    assert first == second
    assert all(len(fingerprint) == 64 for fingerprint in first)


def test_a_broken_row_stops_the_import_and_names_the_line():
    statement = [
        csv_row("2026-05-01", "UPI/DR/1/SWIGGY/YESB", withdrawal="320"),
        csv_row("2026-05-01", "UPI/DR/2/ZOMATO/HDFC", withdrawal="250", deposit="250"),
    ]

    # Line 1 of the file is the header, so the second data row is line 3.
    with pytest.raises(StatementError, match="line 3"):
        build_rows(statement)


def test_the_sample_statement_parses_and_leaves_unknown_merchants_for_the_ai():
    rows = read_csv(SAMPLE_CSV)

    uncategorised = {row.merchant for row in rows if row.category is None}

    assert len(rows) == 321
    assert uncategorised == {"APOLLO PHARMACY", "BOOKMYSHOW", "DECATHLON SPORTS", "MOHIT KUMAR"}


def test_a_file_with_missing_columns_is_rejected(tmp_path):
    bad_file = tmp_path / "statement.csv"
    bad_file.write_text("date,description,amount\n2026-05-01,SWIGGY,320\n", encoding="utf-8")

    with pytest.raises(StatementError, match="missing columns"):
        read_csv(bad_file)


# --- saving (needs Postgres; db_conn lives in conftest.py) ----------------


@pytest.mark.integration
async def test_importing_the_same_rows_twice_adds_nothing_the_second_time(db_conn):
    rows = build_rows(
        [
            csv_row("2026-05-01", "UPI/DR/TEST-ONLY-1/SWIGGY/YESB", withdrawal="320"),
            csv_row("2026-05-01", "UPI/DR/TEST-ONLY-2/MOHIT KUMAR/OKAXIS", withdrawal="500"),
        ]
    )

    first_run = await save(db_conn, rows)
    second_run = await save(db_conn, rows)

    assert first_run == 2
    assert second_run == 0


@pytest.mark.integration
async def test_saved_rows_get_their_category_and_source(db_conn):
    rows = build_rows(
        [
            csv_row("2026-05-01", "UPI/DR/TEST-ONLY-3/SWIGGY/YESB", withdrawal="320"),
            csv_row("2026-05-01", "UPI/DR/TEST-ONLY-4/MOHIT KUMAR/OKAXIS", withdrawal="500"),
        ]
    )

    await save(db_conn, rows)
    saved = await db_conn.execute(
        text(
            "SELECT t.merchant, t.amount, c.name, t.category_source "
            "FROM transactions t LEFT JOIN categories c ON c.id = t.category_id "
            "WHERE t.description LIKE '%TEST-ONLY-%' ORDER BY t.merchant"
        )
    )

    assert saved.all() == [
        ("MOHIT KUMAR", Decimal("-500.00"), None, None),
        ("SWIGGY", Decimal("-320.00"), "Food", "rule"),
    ]
