"""Hybrid search: vector search and keyword search merged with RRF.

Needs Postgres (docker compose up -d); everything written is rolled back.
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncConnection

from app.rag.search import MAX_K, hybrid_search
from tests.test_rag_search import EXACT_SEARCH, MODEL, chunk, save, vector

pytestmark = pytest.mark.integration

QUESTION = "rent"
QUESTION_VECTOR = vector(1, 0)


@pytest.fixture
async def guide(db_conn: AsyncConnection) -> AsyncConnection:
    """guide.pdf, where each search likes a different chunk best and both like page 2.

    By meaning (vector): pages 1, 2, 3, 4.  By words (keyword): page 4, then page 2.
    """
    await save(
        db_conn,
        "guide.pdf",
        MODEL,
        [
            chunk(1, "Form 16A rules", vector(1, 0)),
            chunk(2, "TDS on rent", vector(1, 0.5)),
            chunk(3, "TDS on salary", vector(1, 1)),
            chunk(4, "Rent paid, rent received", vector(0, 1)),
        ],
    )
    await db_conn.execute(EXACT_SEARCH)
    return db_conn


async def test_a_chunk_both_searches_found_beats_each_searchs_own_favourite(guide):
    hits = await hybrid_search(guide, QUESTION, QUESTION_VECTOR, MODEL)

    assert [hit.page for hit in hits] == [2, 4, 1, 3]
    # Page 2: 2nd in both. Page 4: 4th and 1st. Pages 1 and 3: only the vector search.
    expected = [2 / 62, 1 / 64 + 1 / 61, 1 / 61, 1 / 63]
    assert [hit.score for hit in hits] == pytest.approx(expected)


async def test_a_hit_has_what_a_citation_needs_and_its_place_in_each_search(guide):
    best = (await hybrid_search(guide, QUESTION, QUESTION_VECTOR, MODEL))[0]

    assert (best.filename, best.page, best.chunk_index, best.content) == (
        "guide.pdf",
        2,
        0,
        "TDS on rent",
    )
    assert (best.vector_rank, best.keyword_rank) == (2, 2)


async def test_both_searches_look_deeper_than_k(guide):
    # Page 2 is nobody's number 1. Merging two top-1 lists would never see it.
    hits = await hybrid_search(guide, QUESTION, QUESTION_VECTOR, MODEL, k=1)

    assert [hit.page for hit in hits] == [2]


async def test_a_chunk_only_the_keyword_search_found_is_still_returned(guide):
    # MAX_K chunks nearer in meaning push rent.pdf out of the vector list completely.
    nearer = [chunk(page, "Lottery wins", vector(1, 0)) for page in range(1, MAX_K + 1)]
    await save(guide, "guide.pdf", MODEL, nearer)
    await save(guide, "rent.pdf", MODEL, [chunk(7, "TDS on rent", vector(0, 1))])

    hits = await hybrid_search(guide, QUESTION, QUESTION_VECTOR, MODEL)

    [rent] = [hit for hit in hits if hit.filename == "rent.pdf"]
    assert (rent.page, rent.content) == (7, "TDS on rent")
    assert (rent.vector_rank, rent.keyword_rank) == (None, 1)


async def test_a_question_with_no_searchable_words_uses_the_vector_order(guide):
    hits = await hybrid_search(guide, "What is the?", QUESTION_VECTOR, MODEL)

    assert [hit.page for hit in hits] == [1, 2, 3, 4]
    assert {hit.keyword_rank for hit in hits} == {None}


async def test_same_page_and_index_in_two_files_are_two_different_chunks(guide):
    await save(guide, "other.pdf", MODEL, [chunk(2, "Rent rules", vector(0, 1))])

    hits = await hybrid_search(guide, QUESTION, QUESTION_VECTOR, MODEL)

    page_2 = {(hit.filename, hit.content) for hit in hits if hit.page == 2}
    assert page_2 == {("guide.pdf", "TDS on rent"), ("other.pdf", "Rent rules")}


async def test_chunks_made_by_another_model_are_never_returned(guide):
    await save(guide, "other.pdf", "other-model", [chunk(1, "Rent", vector(1, 0))])

    hits = await hybrid_search(guide, QUESTION, QUESTION_VECTOR, MODEL)

    assert {hit.filename for hit in hits} == {"guide.pdf"}


@pytest.mark.parametrize("bad_k", [0, -1, MAX_K + 1])
async def test_k_outside_1_to_max_k_is_refused(guide, bad_k):
    with pytest.raises(ValueError, match=f"between 1 and {MAX_K}"):
        await hybrid_search(guide, QUESTION, QUESTION_VECTOR, MODEL, k=bad_k)
