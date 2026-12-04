"""The agent's 3 tools: what Gemini is told about them, and how they handle good and bad requests."""
import pytest

from app.agent.tools import TOOLS, run_tool

# --- what Gemini is told -----------------------------------------------------


def test_gemini_is_told_about_exactly_the_three_spend_tools():
    names = {declaration.name for declaration in TOOLS.function_declarations}

    assert names == {"spend_by_category", "compare_months", "top_merchants"}


def test_every_tool_explains_itself_and_says_which_inputs_it_needs():
    for declaration in TOOLS.function_declarations:
        # Gemini picks a tool by reading its description, so it must say when to use it.
        assert len(declaration.description) > 40, declaration.name
        assert declaration.parameters.required, declaration.name


# --- bad requests come back as an error message, never a crash ---------------
# No database is needed: these are rejected before any SQL runs, so session=None.


@pytest.mark.parametrize(
    ("name", "args", "error_mentions"),
    [
        ("delete_everything", {}, "unknown tool"),
        ("spend_by_category", {"month": "October"}, "2026-10"),
        ("spend_by_category", {}, "2026-10"),
        ("compare_months", {"month_a": "2026-09"}, "2026-10"),
        ("top_merchants", {"month": "2026-10", "limit": 0}, "limit"),
        ("top_merchants", {"month": "2026-10", "limit": 99}, "limit"),
        ("top_merchants", {"month": "2026-10", "limit": 2.5}, "limit"),
    ],
    ids=[
        "made-up-tool",
        "month-in-words",
        "month-missing",
        "second-month-missing",
        "limit-0",
        "limit-too-big",
        "limit-not-whole",
    ],
)
async def test_bad_requests_come_back_as_an_error_the_model_can_read(name, args, error_mentions):
    result = await run_tool(None, name, args)

    assert error_mentions in result["error"]


# --- real answers (needs Docker; jan_2031_session is in conftest.py) ------------


@pytest.mark.integration
async def test_a_tool_returns_plain_json_with_money_as_text(jan_2031_session):
    result = await run_tool(jan_2031_session, "spend_by_category", {"month": "2031-01"})

    assert result == {
        "month": "2031-01",
        "total_spent": "400.00",
        "categories": [
            {"category": "Food", "spent": "300.00", "payments": 1},
            {"category": "Transport", "spent": "100.00", "payments": 1},
        ],
    }


@pytest.mark.integration
async def test_a_whole_number_sent_as_1_point_0_is_accepted(jan_2031_session):
    # Gemini sends numbers as JSON numbers, so a limit of 1 can arrive as 1.0.
    result = await run_tool(jan_2031_session, "top_merchants", {"month": "2031-01", "limit": 1.0})

    assert result["merchants"] == [{"merchant": "SWIGGY", "spent": "300.00", "payments": 1, "share_pct": "75.0"}]


@pytest.mark.integration
async def test_limit_is_optional_and_defaults_to_5(jan_2031_session):
    result = await run_tool(jan_2031_session, "top_merchants", {"month": "2031-01"})

    assert len(result["merchants"]) == 2  # only 2 merchants exist, fewer than the default 5
