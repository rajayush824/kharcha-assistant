"""The `python -m app.rag.search` command line.

No database or model needed: these only check the arguments, what gets printed, and
that the model (several seconds to load) is loaded only when it is needed.
"""

from contextlib import asynccontextmanager

import pytest

from app.rag import search
from app.rag.search import (
    CANDIDATES,
    DEFAULT_K,
    MAX_K,
    HybridHit,
    KeywordHit,
    SearchHit,
    describe,
    main,
    parse_args,
)


def test_the_question_words_are_joined_and_k_defaults_to_5():
    args = parse_args(["What", "is", "Form", "16A?"])

    assert args.question == "What is Form 16A?"
    assert args.k == DEFAULT_K


def test_k_from_1_to_max_k_is_accepted():
    assert parse_args(["rent", "-k", "1"]).k == 1
    assert parse_args(["rent", "-k", str(MAX_K)]).k == MAX_K


@pytest.mark.parametrize("bad_k", ["0", "-1", str(MAX_K + 1)])
def test_k_outside_1_to_max_k_is_refused_with_a_clear_message(bad_k, capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse_args(["rent", "-k", bad_k])

    assert exit_info.value.code == 2  # argparse's code for a bad argument
    assert f"between 1 and {MAX_K}" in capsys.readouterr().err


def test_a_bad_k_fails_before_the_model_loads(monkeypatch):
    def model_must_not_load():
        pytest.fail("the model was loaded for a k that was going to be refused")

    monkeypatch.setattr(search, "BgeEmbedder", model_must_not_load)

    with pytest.raises(SystemExit):
        main(["rent", "-k", "0"])


def test_the_mode_is_hybrid_unless_you_choose_another():
    assert parse_args(["rent"]).mode == "hybrid"
    assert parse_args(["rent", "--mode", "vector"]).mode == "vector"
    assert parse_args(["rent", "--mode", "keyword"]).mode == "keyword"


def test_an_unknown_mode_is_refused_with_the_choices(capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse_args(["rent", "--mode", "magic"])

    assert exit_info.value.code == 2
    message = capsys.readouterr().err
    assert all(mode in message for mode in ("hybrid", "vector", "keyword"))


class FakeEngine:
    """Stands in for the database: hands out a connection nobody uses."""

    @asynccontextmanager
    async def connect(self):
        yield None

    async def dispose(self):
        pass


class FakeEmbedder:
    name = search.EMBEDDING_MODEL

    def embed_query(self, question):
        return [1.0]


@pytest.mark.parametrize(
    ("mode", "function", "hit", "printed"),
    [
        (
            "vector",
            "search_chunks",
            SearchHit("a.pdf", 3, 1, "TDS on rent", 0.2),
            "1. a.pdf p3.1  distance 0.200",
        ),
        (
            "hybrid",
            "hybrid_search",
            HybridHit("a.pdf", 3, 1, "TDS on rent", 0.03226, 2, 2),
            "1. a.pdf p3.1  score 0.0323 (vector #2, keyword #2)",
        ),
    ],
)
def test_each_mode_runs_its_own_search(
    monkeypatch, capsys, mode, function, hit, printed
):
    async def fake_search(*args, **kwargs):
        return [hit]

    monkeypatch.setattr(search, "engine", FakeEngine())
    monkeypatch.setattr(search, "BgeEmbedder", FakeEmbedder)
    monkeypatch.setattr(search, function, fake_search)

    assert main(["rent", "--mode", mode]) == 0
    assert printed in capsys.readouterr().out


def test_keyword_mode_never_loads_the_model(monkeypatch, capsys):
    def model_must_not_load():
        pytest.fail("keyword search doesn't use vectors, so it doesn't need the model")

    async def fake_search(*args, **kwargs):
        return [KeywordHit("a.pdf", 3, 1, "TDS on rent", 0.1)]

    monkeypatch.setattr(search, "engine", FakeEngine())
    monkeypatch.setattr(search, "BgeEmbedder", model_must_not_load)
    monkeypatch.setattr(search, "keyword_search", fake_search)

    assert main(["rent", "--mode", "keyword"]) == 0
    assert "1. a.pdf p3.1  word score 0.100" in capsys.readouterr().out


class FakeReranker:
    """Likes the text about rent, whatever the question."""

    def score(self, question: str, texts: list[str]) -> list[float]:
        return [3.69 if "rent" in text else -4.5 for text in texts]


def test_reranking_is_off_unless_you_ask_for_it():
    assert parse_args(["rent"]).rerank is False
    assert parse_args(["rent", "--rerank"]).rerank is True


def test_rerank_looks_at_20_candidates_and_shows_the_best_k(monkeypatch, capsys):
    asked_for = []

    async def fake_hybrid_search(conn, question, query_vector, model, k):
        asked_for.append(k)
        return [
            HybridHit("a.pdf", 12, 2, "Penalties", 0.03, 1, 1),
            HybridHit("a.pdf", 5, 0, "Lotteries", 0.02, 2, 2),
            HybridHit("a.pdf", 13, 0, "10% on rent", 0.01, 3, 3),
        ]

    monkeypatch.setattr(search, "engine", FakeEngine())
    monkeypatch.setattr(search, "BgeEmbedder", FakeEmbedder)
    monkeypatch.setattr(search, "CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr(search, "hybrid_search", fake_hybrid_search)

    assert main(["TDS on rent", "--rerank", "-k", "2"]) == 0

    printed = capsys.readouterr().out
    assert asked_for == [CANDIDATES]  # not 2: the best chunk may be further down
    assert "1. a.pdf p13.0  rerank score 3.69 (was #3)" in printed
    assert "2. a.pdf p12.2  rerank score -4.50 (was #1)" in printed
    assert "p5.0" not in printed  # only the best 2
    assert "2 chunks, hybrid search + rerank" in printed


def test_without_rerank_its_model_is_never_loaded(monkeypatch, capsys):
    def model_must_not_load():
        pytest.fail("the reranker was loaded without --rerank")

    async def fake_search(*args, **kwargs):
        return [HybridHit("a.pdf", 3, 1, "TDS on rent", 0.03226, 2, 2)]

    monkeypatch.setattr(search, "engine", FakeEngine())
    monkeypatch.setattr(search, "BgeEmbedder", FakeEmbedder)
    monkeypatch.setattr(search, "CrossEncoderReranker", model_must_not_load)
    monkeypatch.setattr(search, "hybrid_search", fake_search)

    assert main(["rent"]) == 0
    assert "rerank" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("hit", "expected"),
    [
        (SearchHit("a.pdf", 1, 0, "text", 0.2584), "distance 0.258"),
        (KeywordHit("a.pdf", 1, 0, "text", 0.1234), "word score 0.123"),
        (
            HybridHit("a.pdf", 1, 0, "text", 0.03226, vector_rank=2, keyword_rank=2),
            "score 0.0323 (vector #2, keyword #2)",
        ),
        (
            HybridHit("a.pdf", 1, 0, "text", 0.01639, vector_rank=None, keyword_rank=1),
            "score 0.0164 (vector -, keyword #1)",
        ),
    ],
)
def test_each_kind_of_hit_says_why_it_ranked_there(hit, expected):
    assert describe(hit) == expected
