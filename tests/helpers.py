"""Small helpers shared by the test files."""
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types


def csv_row(date: str, description: str, withdrawal: str = "", deposit: str = "") -> dict[str, str]:
    """One statement line, shaped like a row from csv.DictReader."""
    return {"date": date, "description": description, "withdrawal": withdrawal, "deposit": deposit}


def gemini_error(error_class: type[genai_errors.APIError], code: int, status: str, message: str) -> Exception:
    """An error shaped like the ones Google's SDK raises (for example a 429 when the quota is used up)."""
    return error_class(code, {"error": {"code": code, "status": status, "message": message}})


# --- a fake Gemini for the agent tests --------------------------------------------


class FakeModels:
    """Stands in for genai.Client().aio.models: hands back scripted replies, records each request."""

    def __init__(self, replies: list[types.GenerateContentResponse]) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        # A copy of the history as it was at this moment, even if the loop changes its list later.
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        return self._replies.pop(0)


def model_says(text: str) -> types.GenerateContentResponse:
    """A reply where the model answers in words: the loop should stop."""
    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


def model_asks_for(
    *calls: tuple[str, dict[str, Any] | None],
    signature: bytes | None = None,
) -> types.GenerateContentResponse:
    """A reply where the model asks us to run one or more tools: the loop should run them.

    signature imitates Gemini 3's hidden "thought signature" on each tool-call part.
    """
    parts = [
        types.Part(function_call=types.FunctionCall(name=name, args=args), thought_signature=signature)
        for name, args in calls
    ]
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=parts))])
