"""The 3 tools the agent may ask for. They only read data, through spend_queries.

Never trust what the model sends: bad input comes back as {"error": "..."} so the
model can read it and try again, instead of the program crashing.
"""
import re
from typing import Any

from google.genai import types
from sqlalchemy.ext.asyncio import AsyncSession

from app.transactions import spend_queries

AGENT_MAX_LIMIT = 10  # smaller results = fewer tokens sent back to the model
DEFAULT_LIMIT = 5

MONTH_INPUT = types.Schema(type=types.Type.STRING, description="A month as YYYY-MM, for example 2026-10")

SPEND_BY_CATEGORY = types.FunctionDeclaration(
    name="spend_by_category",
    description=(
        "Total money spent per category in one month, biggest first. Use it for questions like "
        "'where did my money go in October' or 'how much did I spend on food'."
    ),
    parameters=types.Schema(type=types.Type.OBJECT, properties={"month": MONTH_INPUT}, required=["month"]),
)

COMPARE_MONTHS = types.FunctionDeclaration(
    name="compare_months",
    description=(
        "Compare two months side by side per category, biggest rise first. Use it for questions like "
        "'why was October higher than September' or 'what changed'."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "month_a": MONTH_INPUT,
            "month_b": MONTH_INPUT,
        },
        required=["month_a", "month_b"],
    ),
)

TOP_MERCHANTS = types.FunctionDeclaration(
    name="top_merchants",
    description=(
        "The merchants you paid the most in one month, with each one's share of the total. Use it for questions like "
        "'who did I pay the most in October' or 'what was my biggest expense'."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "month": MONTH_INPUT,
            "limit": types.Schema(
                type=types.Type.INTEGER,
                description=f"How many merchants to return, between 1 and {AGENT_MAX_LIMIT}.",
                minimum=1,
                maximum=AGENT_MAX_LIMIT,
            ),
        },
        required=["month"],
    ),
)

TOOLS = types.Tool(function_declarations=[SPEND_BY_CATEGORY, COMPARE_MONTHS, TOP_MERCHANTS])


class ToolInputError(ValueError):
    """The model sent a bad input. The message is sent back to it."""


def _month(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not re.fullmatch(spend_queries.MONTH_PATTERN, value):
        raise ToolInputError(f"{key} must be a month like 2026-10, got {value!r}")
    return value


def _limit(args: dict[str, Any]) -> int:
    value = args.get("limit")
    if value is None:
        return DEFAULT_LIMIT  # limit is optional
    # JSON has only one kind of number, so a limit of 1 can arrive as 1.0
    number = int(value) if isinstance(value, float) and value.is_integer() else value
    # In Python True counts as the int 1, so a bool is ruled out on purpose
    if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= AGENT_MAX_LIMIT:
        raise ToolInputError(f"limit must be a whole number from 1 to {AGENT_MAX_LIMIT}, got {value!r}")
    return number


async def run_tool(session: AsyncSession, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run the tool the model asked for. Bad requests come back as {"error": ...}."""
    try:
        if name == "spend_by_category":
            result = await spend_queries.spend_by_category(session, _month(args, "month"))
        elif name == "compare_months":
            result = await spend_queries.compare_months(session, _month(args, "month_a"), _month(args, "month_b"))
        elif name == "top_merchants":
            result = await spend_queries.top_merchants(session, _month(args, "month"), _limit(args))
        else:
            return {"error": f"unknown tool {name!r}; use spend_by_category, compare_months or top_merchants"}
    except ToolInputError as exc:
        return {"error": str(exc)}
    return result.model_dump(mode="json")  # Decimal → "300.00": plain JSON, safe to send to Gemini
