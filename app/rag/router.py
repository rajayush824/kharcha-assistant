"""POST /rag/ask: a tax question in, an answer with its pages out.

Try it (load the guide first: python -m app.rag.ingest data/rag/tds-guide.pdf):
    curl -X POST localhost:8000/rag/ask -H 'Content-Type: application/json' \\
         -d '{"question": "When must Form 16A be issued?"}'
"""

import logging
import threading
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.agent.providers import explain_error
from app.agent.router import AskRequest, ModelsDep
from app.rag.answer import answer_question
from app.rag.embedder import BgeEmbedder
from app.rag.sources import find_sources

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/rag", tags=["rag"])

_embedder: BgeEmbedder | None = None
_loading = threading.Lock()


def get_embedder() -> BgeEmbedder:
    """The embedding model: loaded by the first question, then shared by all of them.

    Plain def on purpose: FastAPI runs it in the thread pool, so other requests keep moving
    during the 3 seconds it takes to load. The lock makes sure two first questions don't
    both load it.
    """
    global _embedder
    with _loading:
        if _embedder is None:
            _embedder = BgeEmbedder()
        return _embedder


EmbedderDep = Annotated[BgeEmbedder, Depends(get_embedder)]


class SourceReply(BaseModel):
    number: int  # the [2] in the answer
    filename: str
    page: int


class RagReply(BaseModel):
    answer: str
    sources: list[SourceReply]  # empty when there is no answer
    model: str


# models comes before embedder: a missing API key should fail before anything slow loads.
@router.post("/ask")
async def ask_documents(
    body: AskRequest, models: ModelsDep, embedder: EmbedderDep
) -> RagReply:
    """Ask the loaded documents. The answer names the pages it came from."""
    client, model = models
    try:
        sources = await find_sources(body.question, embedder)
        answer = await answer_question(
            body.question, sources, models=client, model=model
        )
    except Exception as exc:
        message = explain_error(exc)
        if message is None:
            raise  # probably a bug: a 500, with the traceback in the server log
        logger.warning("A document question failed: %s", message)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail=message
        ) from exc

    return RagReply(
        answer=answer.text,
        sources=[
            SourceReply(number=c.number, filename=c.filename, page=c.page)
            for c in answer.citations
        ],
        model=model,
    )
