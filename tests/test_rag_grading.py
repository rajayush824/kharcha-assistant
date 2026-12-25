"""Marking one answer: did it pass, and if not, what went wrong?"""

import re

import pytest

from app.rag.answer import NOT_BACKED_UP, Citation, RagAnswer
from app.rag.eval_cases import CASES, COVERED, NOT_COVERED, EvalCase
from app.rag.grading import Verdict, first_right_rank, grade
from app.rag.prompt import NOT_FOUND
from app.rag.search import SearchHit

RENT = EvalCase(
    "What is the TDS rate on rent?",
    evidence=r"10% on rent for land",
    answer=(r"\b10%",),
    wrong=r"\balso 2%",
)
BIRYANI = EvalCase("How do I cook biryani?")

SOURCES = [
    SearchHit("guide.pdf", 12, 2, "2% on machinery", 0.1),
    SearchHit("guide.pdf", 13, 0, "10% on rent\nfor land or buildings", 0.2),
]


def says(text: str, *numbers: int) -> RagAnswer:
    """An answer that cites these sources."""
    return RagAnswer(
        text, tuple(Citation(n, "guide.pdf", SOURCES[n - 1].page) for n in numbers)
    )


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        (says("It is 10% for land [2].", 2), Verdict.PASS),
        (says("2% or 10% [1][2].", 1, 2), Verdict.PASS),  # one right source is enough
        (says("It is 2% [1].", 1), Verdict.WRONG),
        (says("Land is also 2%, not 10% [2].", 2), Verdict.WRONG),
        (says("It is 10% [1].", 1), Verdict.WRONG_SOURCE),  # true, but p12 says 2%
        (RagAnswer(NOT_FOUND, ()), Verdict.REFUSED),
        (RagAnswer(NOT_BACKED_UP, ()), Verdict.NO_SOURCE),
    ],
)
def test_a_question_the_guide_covers(answer, verdict):
    assert grade(RENT, answer, SOURCES) == verdict


def test_a_question_the_guide_does_not_cover_should_get_no_answer():
    assert grade(BIRYANI, RagAnswer(NOT_FOUND, ()), SOURCES) == Verdict.PASS
    assert grade(BIRYANI, RagAnswer(NOT_BACKED_UP, ()), SOURCES) == Verdict.PASS
    assert grade(BIRYANI, says("Soak the rice [1].", 1), SOURCES) == Verdict.MADE_UP


def test_the_rank_of_the_first_chunk_that_proves_the_answer():
    assert first_right_rank(RENT, SOURCES) == 2  # found across a line break too
    assert first_right_rank(RENT, SOURCES[:1]) is None
    assert first_right_rank(RENT, []) is None


def test_a_question_with_no_right_chunk_has_no_rank():
    with pytest.raises(ValueError):
        first_right_rank(BIRYANI, SOURCES)


# --- the questions themselves --------------------------------------------------------------


def test_there_are_enough_questions_of_both_kinds_and_none_twice():
    assert len(COVERED) >= 20
    assert len(NOT_COVERED) >= 10
    assert len({case.question for case in CASES}) == len(CASES)


@pytest.mark.parametrize("case", COVERED, ids=lambda case: case.question)
def test_a_covered_question_says_what_proves_it_and_what_the_answer_needs(case):
    assert case.answer
    for pattern in (case.evidence, *case.answer, case.wrong):
        re.compile(pattern)
