from collections.abc import AsyncIterator
from datetime import date

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.core.db import get_session
from app.main import app
from app.transactions.ingest import build_rows, save
from app.transactions.spend_queries import month_range
from tests.helpers import csv_row

# Made-up months far from the 2026 sample, so the numbers below are exact.
TEST_STATEMENT = [
    csv_row("2031-01-01", "NEFT/CR/TEST-ONLY-0/ACME TECH PVT LTD/SALARY", deposit="1000"),  # money in: ignored
    csv_row("2031-01-05", "UPI/DR/TEST-ONLY-1/SWIGGY/YESB", withdrawal="300"),
    csv_row("2031-01-06", "UPI/DR/TEST-ONLY-2/SWIGGY/YESB", withdrawal="200"),
    csv_row("2031-01-07", "UPI/DR/TEST-ONLY-3/UBER INDIA/AXIS", withdrawal="100"),
    csv_row("2031-01-08", "UPI/DR/TEST-ONLY-4/MOHIT KUMAR/OKAXIS", withdrawal="50"),  # no rule: uncategorised
    csv_row("2031-02-05", "UPI/DR/TEST-ONLY-5/SWIGGY/YESB", withdrawal="800"),
    csv_row("2031-02-06", "POS/TEST-ONLY-6/AMAZON PAY INDIA", withdrawal="400"),
]


# --- month → date range (no database needed) -------------------------------


def test_a_month_runs_from_the_1st_up_to_the_1st_of_the_next_month():
    assert month_range("2026-10") == (date(2026, 10, 1), date(2026, 11, 1))


def test_december_ends_on_the_1st_of_january_next_year():
    assert month_range("2026-12") == (date(2026, 12, 1), date(2027, 1, 1))


# --- bad input is refused before any SQL runs -------------------------------


@pytest.fixture
async def plain_client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.mark.parametrize(
    "url",
    [
        "/spend/by-category",
        "/spend/by-category?month=Oct",
        "/spend/by-category?month=2026-13",
        "/spend/compare?month_a=2026-09",
        "/spend/top-merchants?month=2026-10&limit=0",
        "/spend/top-merchants?month=2026-10&limit=51",
    ],
    ids=["month-missing", "month-not-yyyy-mm", "month-13", "second-month-missing", "limit-0", "limit-51"],
)
async def test_bad_input_gets_422(plain_client, url):
    response = await plain_client.get(url)

    assert response.status_code == 422


# --- the three endpoints, against the test statement (needs Postgres) -------


@pytest.fixture
async def client(db_conn: AsyncConnection) -> AsyncIterator[AsyncClient]:
    """An API client whose database session lives inside the rolled-back test transaction."""
    await save(db_conn, build_rows(TEST_STATEMENT))

    async def session_in_test_transaction() -> AsyncIterator[AsyncSession]:
        async with AsyncSession(bind=db_conn, join_transaction_mode="create_savepoint") as session:
            yield session

    app.dependency_overrides[get_session] = session_in_test_transaction
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
            yield api
    finally:
        app.dependency_overrides.clear()


@pytest.mark.integration
async def test_spend_by_category_totals_money_out_per_category(client):
    response = await client.get("/spend/by-category", params={"month": "2031-01"})

    assert response.status_code == 200
    assert response.json() == {
        "month": "2031-01",
        "total_spent": "650.00",
        "categories": [
            {"category": "Food", "spent": "500.00", "payments": 2},
            {"category": "Transport", "spent": "100.00", "payments": 1},
            {"category": "Uncategorised", "spent": "50.00", "payments": 1},
        ],
    }


@pytest.mark.integration
async def test_a_month_with_no_spending_returns_an_empty_list(client):
    response = await client.get("/spend/by-category", params={"month": "2031-06"})

    assert response.status_code == 200
    assert response.json() == {"month": "2031-06", "total_spent": "0.00", "categories": []}


@pytest.mark.integration
async def test_compare_shows_both_months_and_the_change_biggest_rise_first(client):
    response = await client.get("/spend/compare", params={"month_a": "2031-01", "month_b": "2031-02"})

    assert response.status_code == 200
    assert response.json() == {
        "month_a": "2031-01",
        "month_b": "2031-02",
        "total_a": "650.00",
        "total_b": "1200.00",
        "categories": [
            # Shopping had nothing in month A, so there is no percentage.
            {"category": "Shopping", "month_a": "0.00", "month_b": "400.00", "change": "400.00", "change_pct": None},
            {"category": "Food", "month_a": "500.00", "month_b": "800.00", "change": "300.00", "change_pct": "60.0"},
            {
                "category": "Uncategorised",
                "month_a": "50.00",
                "month_b": "0.00",
                "change": "-50.00",
                "change_pct": "-100.0",
            },
            {
                "category": "Transport",
                "month_a": "100.00",
                "month_b": "0.00",
                "change": "-100.00",
                "change_pct": "-100.0",
            },
        ],
    }


@pytest.mark.integration
async def test_top_merchants_are_ranked_with_their_share_of_the_month(client):
    response = await client.get("/spend/top-merchants", params={"month": "2031-01", "limit": 2})

    assert response.status_code == 200
    assert response.json() == {
        "month": "2031-01",
        "merchants": [
            # The share is out of ALL spending that month (650), not just the top 2.
            {"merchant": "SWIGGY", "spent": "500.00", "payments": 2, "share_pct": "76.9"},
            {"merchant": "UBER INDIA", "spent": "100.00", "payments": 1, "share_pct": "15.4"},
        ],
    }
