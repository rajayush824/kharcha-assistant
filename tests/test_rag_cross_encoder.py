"""The real reranker model, wrapped for rerank.

Most tests use a fake in place of the library, so they are fast and need no download. The
last one runs the real model, and is skipped if it hasn't been downloaded.
"""

import sys
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from huggingface_hub import try_to_load_from_cache

from app.rag.cross_encoder import (
    RERANKER_MODEL,
    RERANKER_REVISION,
    CrossEncoderReranker,
)

QUESTION = "What is the TDS rate on rent?"


class FakeCrossEncoder:
    """Stands in for sentence_transformers.CrossEncoder and remembers how it was used."""

    scores: ClassVar[list[float]] = []

    def __init__(self, name: str, **options) -> None:
        self.name = name
        self.options = options
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs, **options):
        self.calls.append(list(pairs))
        return np.array(self.scores, dtype=np.float32)


@pytest.fixture
def fake_library(monkeypatch):
    fake = type("Fake", (FakeCrossEncoder,), {})
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=fake)
    )
    return fake


def test_each_text_is_paired_with_the_question_and_scores_keep_their_order(
    fake_library,
):
    fake_library.scores = [-4.5, 7.0]
    reranker = CrossEncoderReranker()

    scores = reranker.score(QUESTION, ["about lotteries", "about rent"])

    assert scores == [-4.5, 7.0]
    assert all(type(score) is float for score in scores)  # not numpy numbers
    assert reranker._model.calls == [
        [(QUESTION, "about lotteries"), (QUESTION, "about rent")]
    ]


def test_no_texts_gives_no_scores_and_never_runs_the_model(fake_library):
    reranker = CrossEncoderReranker()

    assert reranker.score(QUESTION, []) == []
    assert reranker._model.calls == []


@pytest.mark.parametrize("broken", [float("nan"), float("inf")])
def test_a_score_that_is_not_a_real_number_is_refused(fake_library, broken):
    # Sorting nan gives a wrong order without any error, so stop here instead.
    fake_library.scores = [1.0, broken]

    with pytest.raises(RuntimeError, match="reranker"):
        CrossEncoderReranker().score(QUESTION, ["one", "two"])


def test_the_model_is_loaded_safely(fake_library):
    model = CrossEncoderReranker()._model

    assert model.name == RERANKER_MODEL
    assert model.options["revision"] == RERANKER_REVISION  # always the same version
    assert model.options["device"] == "cpu"
    # Without this, this model's scores come out as nan on a Mac, or Python crashes.
    assert model.options["model_kwargs"] == {"disable_mmap": True}


@pytest.mark.skipif(
    not isinstance(
        try_to_load_from_cache(
            RERANKER_MODEL, "model.safetensors", revision=RERANKER_REVISION
        ),
        str,
    ),
    reason="the reranker model isn't downloaded",
)
def test_the_real_model_prefers_the_text_that_answers_the_question():
    texts = [
        "Penalty under Section 271C for failure to deduct tax",
        "Winnings from lottery are taxed at 30%",
        "TDS is deducted at 10% on rent for land and buildings",
    ]

    penalty, lottery, rent = CrossEncoderReranker().score(QUESTION, texts)

    assert rent > lottery
    assert rent > penalty
