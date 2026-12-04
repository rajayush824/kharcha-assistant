"""POST /agent/ask: the agent's answer as a stream of Server-Sent Events (SSE).

The events, in order:
    tool     {"name", "args", "result"}   one per tool call, sent as soon as it has run
    answer   {"text", "steps", "model"}   the final answer, always last
    error    {"message"}                  sent instead of the answer if something breaks on the way

Try it (-N tells curl to print each event as it arrives):
    curl -N -X POST localhost:8000/agent/ask -H 'Content-Type: application/json' \\
         -d '{"question": "Where did my money go in October?"}'
"""
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, StringConstraints
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentAnswer, ModelClient, ToolCall, ask_stream
from app.agent.providers import SetupError, explain_error, open_models
from app.core.config import Settings, get_settings
from app.core.db import get_session

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])

MAX_QUESTION_LENGTH = 500  # a spending question is one sentence; this caps what one request can cost
UNEXPECTED = "Something went wrong on our side. The details are in the server log."


class AskRequest(BaseModel):
    # Spaces are trimmed first, so a blank question is refused (422) before it costs a model request.
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH)]


SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_models(settings: SettingsDep) -> AsyncIterator[tuple[ModelClient, str]]:
    """The model client for the LLM_PROVIDER setting. FastAPI closes it after the last event is sent.

    Tests swap this out for a fake model with app.dependency_overrides.
    """
    try:
        async with open_models(settings.llm_provider, settings) as opened:
            yield opened
    except SetupError as exc:
        # This runs before the stream starts, so the client still gets a real error status.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


ModelsDep = Annotated[tuple[ModelClient, str], Depends(get_models)]


def to_event(step: ToolCall | AgentAnswer, model: str) -> ServerSentEvent:
    """One step of the agent as an SSE event. FastAPI turns data into one line of JSON."""
    if isinstance(step, ToolCall):
        return ServerSentEvent(event="tool", data=asdict(step))
    return ServerSentEvent(event="answer", data={"text": step.text, "steps": step.steps, "model": model})


def error_event(exc: Exception) -> ServerSentEvent:
    """What went wrong, in words the client can act on. A bug's details stay in the server log."""
    message = explain_error(exc)
    if message is None:
        logger.error("The agent failed while answering", exc_info=exc)
        message = UNEXPECTED
    else:
        logger.warning("The agent stopped: %s", message)
    return ServerSentEvent(event="error", data={"message": message})


@router.post("/ask", response_class=EventSourceResponse)
async def ask_agent(body: AskRequest, session: SessionDep, models: ModelsDep) -> AsyncIterator[ServerSentEvent]:
    """Ask about your spending. The agent's steps arrive as they happen (see the events above)."""
    client, model = models
    try:
        async for step in ask_stream(body.question, session=session, models=client, model=model, today=date.today()):
            yield to_event(step, model)
    except Exception as exc:
        # The 200 status went out with the first byte, so a failure now can only be reported as an event.
        # (A client hanging up is CancelledError, which isn't an Exception: it still stops the work.)
        yield error_event(exc)
