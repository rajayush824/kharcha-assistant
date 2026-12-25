"""Ask the model, and check its reply before anyone sees it.

The model only writes source numbers, like [2]. This turns them into a real file and page,
and refuses a reply with no source or with a number we never gave it.

What this can't catch: a real source that doesn't say what the model claims. app/rag/evals.py
measures that.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from google.genai import types

from app.agent.loop import ModelClient
from app.rag.prompt import NOT_FOUND, RULES, Source, build_prompt

NOT_BACKED_UP = "I couldn't give an answer that I can back up with a source."
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [2], and also [1, 2]


@dataclass(frozen=True)
class Citation:
    """One source the answer used: its number in the text, and where to find it."""

    number: int
    filename: str
    page: int


@dataclass(frozen=True)
class RagAnswer:
    """What to show. No citations means there is no answer, and text says why."""

    text: str
    citations: tuple[Citation, ...]


def read_answer(reply: str | None, sources: Sequence[Source]) -> RagAnswer:
    """The model's reply with real pages, or a plain "no answer" if we can't trust it.

    sources must be the same list, in the same order, that went into the prompt:
    otherwise [2] would point at the wrong page.
    """
    text = (reply or "").strip()
    # startswith, not ==: models like to add "The sources discuss..." after it. Some also
    # write a curly apostrophe in "couldn't", where the rules have a straight one.
    if text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").startswith(NOT_FOUND):
        return RagAnswer(NOT_FOUND, ())

    found = [int(n) for group in CITATION.findall(text) for n in group.split(",")]
    numbers = list(dict.fromkeys(found))  # each number once, in the order first used
    if not numbers or any(n < 1 or n > len(sources) for n in numbers):
        return RagAnswer(NOT_BACKED_UP, ())

    cited = [(n, sources[n - 1]) for n in numbers]
    return RagAnswer(
        text, tuple(Citation(n, source.filename, source.page) for n, source in cited)
    )


async def answer_question(
    question: str, sources: Sequence[Source], *, models: ModelClient, model: str
) -> RagAnswer:
    """Answer from these sources only. With no sources, the model isn't asked at all."""
    if not sources:
        return RagAnswer(NOT_FOUND, ())

    prompt = types.Part.from_text(text=build_prompt(question, sources))
    response = await models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=[prompt])],
        # No tools on purpose: if a document tricks the model, it can only write text.
        config=types.GenerateContentConfig(system_instruction=RULES),
    )
    return read_answer(response.text, sources)
