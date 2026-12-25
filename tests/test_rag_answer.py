"""Asking the model, and reading its reply: are its citations real?

No database and no model needed: these use replies we wrote, including ones a real local
model gave.
"""

import pytest

from app.rag.answer import NOT_BACKED_UP, Citation, answer_question, read_answer
from app.rag.prompt import NOT_FOUND, RULES, build_prompt
from app.rag.search import SearchHit
from tests.helpers import FakeModels, model_says

MACHINERY = SearchHit("guide.pdf", 12, 2, "2% on rent for machinery", 0.2)
RENT = SearchHit("guide.pdf", 13, 0, "10% on rent for land", 0.2)
SAME_PAGE = SearchHit("guide.pdf", 13, 1, "The limit is Rs. 50,000 a month", 0.2)
SOURCES = [MACHINERY, RENT, SAME_PAGE]


def test_numbers_become_the_real_file_and_page():
    answer = read_answer("2% for machinery [1] and 10% for land [2].", SOURCES)

    assert answer.text == "2% for machinery [1] and 10% for land [2]."
    assert answer.citations == (
        Citation(1, "guide.pdf", 12),
        Citation(2, "guide.pdf", 13),
    )


def test_a_source_used_twice_is_listed_once_in_the_order_first_used():
    answer = read_answer("10% [2]. Machinery is 2% [1]. Land is 10% [2].", SOURCES)

    assert [citation.number for citation in answer.citations] == [2, 1]


@pytest.mark.parametrize("together", ["[1][2]", "[1, 2]", "[1,2]"])
def test_several_numbers_together_are_all_read(together):
    answer = read_answer(f"2% or 10% {together}.", SOURCES)

    assert [citation.number for citation in answer.citations] == [1, 2]


@pytest.mark.parametrize("invented", ["[4]", "[0]", "[1][9]"])
def test_an_invented_source_number_means_no_answer(invented):
    answer = read_answer(f"The rate is 0% {invented}.", SOURCES)

    assert answer.text == NOT_BACKED_UP
    assert answer.citations == ()


def test_an_answer_without_any_source_is_not_shown():
    answer = read_answer("The rate is 10%.", SOURCES)

    assert answer.text == NOT_BACKED_UP
    assert answer.citations == ()


@pytest.mark.parametrize(
    "reply",
    [
        NOT_FOUND,
        f"  {NOT_FOUND}\n",
        # A real reply from the local model: it added a sentence we didn't ask for.
        f"{NOT_FOUND} The provided sources discuss TDS rates [1].",
        NOT_FOUND.replace("'", "\N{RIGHT SINGLE QUOTATION MARK}"),  # a curly apostrophe
    ],
)
def test_i_do_not_know_stays_i_do_not_know(reply):
    answer = read_answer(reply, SOURCES)

    assert answer.text == NOT_FOUND
    assert answer.citations == ()


@pytest.mark.parametrize("empty", [None, "", "  \n"])
def test_an_empty_reply_is_not_an_answer(empty):
    # Gemini can send no text at all, for example when a safety filter stops it.
    assert read_answer(empty, SOURCES).text == NOT_BACKED_UP


async def test_the_model_gets_the_rules_and_the_numbered_sources():
    fake = FakeModels([model_says("10% for land [2].")])

    answer = await answer_question("TDS on rent?", SOURCES, models=fake, model="m")

    assert answer.text == "10% for land [2]."
    assert answer.citations == (Citation(2, "guide.pdf", 13),)
    [request] = fake.requests
    [turn] = request["contents"]
    assert turn.parts[0].text == build_prompt("TDS on rent?", SOURCES)
    assert request["config"].system_instruction == RULES


async def test_the_model_gets_no_tools():
    # If a document tricks the model, all it can do is write text.
    fake = FakeModels([model_says("10% [2].")])

    await answer_question("TDS on rent?", SOURCES, models=fake, model="m")

    assert not fake.requests[0]["config"].tools


async def test_with_no_sources_the_model_is_never_asked():
    fake = FakeModels([])

    answer = await answer_question("TDS on rent?", [], models=fake, model="m")

    assert answer.text == NOT_FOUND
    assert fake.requests == []
