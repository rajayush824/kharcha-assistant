"""Mark one search or one answer against an eval question.

Search and answers are marked separately. If the answer is wrong, we want to know why:
the right chunk never arrived (fix the search), or it did and the model misread it (fix the
prompt or the model).

The marking is plain pattern matching: free, instant, and the same every time. It can only
check facts we wrote down, so it won't notice an extra wrong sentence.
"""

import re
from collections.abc import Sequence
from enum import StrEnum

from app.rag.answer import NOT_BACKED_UP, RagAnswer
from app.rag.eval_cases import EvalCase
from app.rag.rerank import HasContent


class Verdict(StrEnum):
    PASS = "pass"
    REFUSED = "refused"  # the guide has the answer, but we said "I couldn't find this"
    NO_SOURCE = "no source"  # it answered, but forgot to say from where: not shown
    WRONG = "wrong"  # a fact is wrong or missing
    WRONG_SOURCE = "wrong source"  # right fact, but no source it cites says so
    MADE_UP = "made up"  # the guide has no answer, but we gave one


def matches(pattern: str, text: str) -> bool:
    """Is the pattern in the text? Ignores upper/lower case, and line breaks count as spaces."""
    return re.search(pattern, " ".join(text.split()), re.IGNORECASE) is not None


def first_right_rank(case: EvalCase, hits: Sequence[HasContent]) -> int | None:
    """The place (1 = first) of the first chunk that proves the answer. None = not there."""
    if not case.is_covered:
        raise ValueError(f"no chunk can be right for: {case.question}")
    for rank, hit in enumerate(hits, start=1):
        if matches(case.evidence, hit.content):
            return rank
    return None


def grade(case: EvalCase, answer: RagAnswer, sources: Sequence[HasContent]) -> Verdict:
    """Did this answer pass? sources is the same list the model was given."""
    if not case.is_covered:
        return Verdict.MADE_UP if answer.citations else Verdict.PASS
    if not answer.citations:
        return Verdict.NO_SOURCE if answer.text == NOT_BACKED_UP else Verdict.REFUSED

    has_every_fact = all(matches(pattern, answer.text) for pattern in case.answer)
    if not has_every_fact or (case.wrong and matches(case.wrong, answer.text)):
        return Verdict.WRONG

    cited = [sources[citation.number - 1] for citation in answer.citations]
    if first_right_rank(case, cited) is None:
        return Verdict.WRONG_SOURCE
    return Verdict.PASS
