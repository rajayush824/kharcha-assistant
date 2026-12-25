"""Find the chunks for one question without slowing down other requests.

    embed the question   CPU work, about 20 ms    in the thread pool, no database connection
    search               waiting for Postgres     on the event loop, with a connection

While one question is being embedded, the event loop keeps serving everyone else.
"""

from fastapi.concurrency import run_in_threadpool

from app.core.db import engine
from app.rag.embedder import BgeEmbedder
from app.rag.search import HybridHit, hybrid_search


async def find_sources(question: str, embedder: BgeEmbedder) -> list[HybridHit]:
    """The best chunks for the question, best first.

    1. Turn the question into a vector with embedder.embed_query, in the thread pool.
    2. Only then open a database connection: async with engine.connect() as conn.
    3. Return what hybrid_search finds. It needs conn, the question, the vector and
       embedder.name. Leave k out: its default is right.

    Errors are not caught here: the endpoint turns them into a clear reply.
    """
    vector= await run_in_threadpool(embedder.embed_query,question)
    async with engine.connect() as conn:
        return await hybrid_search(conn,question,vector,embedder.name)



