"""Reciprocal Rank Fusion.

Tests fuse_rrf in app/rag/fusion.py. No database.
"""

import pytest

from app.rag.fusion import RRF_K, fuse_rrf


def items(fused: list[tuple]) -> list:
    return [item for item, _score in fused]


def test_no_lists_or_empty_lists_give_nothing():
    assert fuse_rrf([]) == []
    assert fuse_rrf([[], []]) == []


def test_one_list_keeps_its_order_and_scores_1_over_k_plus_rank():
    fused = fuse_rrf([["a", "b", "c"]])

    assert items(fused) == ["a", "b", "c"]
    scores = [score for _item, score in fused]
    assert scores == pytest.approx([1 / 61, 1 / 62, 1 / 63])


def test_an_item_both_lists_like_beats_one_that_only_one_list_put_first():
    # b is 2nd in both lists: 1/62 + 1/62 = 0.0323. a and c are 1st in one list: 1/61 = 0.0164.
    fused = fuse_rrf([["a", "b"], ["c", "b"]])

    assert items(fused)[0] == "b"
    assert dict(fused)["b"] == pytest.approx(2 / 62)


def test_the_rent_example():
    # The answer is 5th by meaning but 1st by keywords: 1/65 + 1/61.
    vector = ["penalty", "lottery", "tenant", "deposit", "rent-rate"]
    keyword = ["rent-rate", "tenant", "penalty"]

    fused = dict(fuse_rrf([vector, keyword]))

    assert fused["rent-rate"] == pytest.approx(1 / 65 + 1 / 61)
    assert fused["lottery"] == pytest.approx(1 / 62)  # only one list found it


def test_ties_keep_the_item_seen_first():
    # a, x and c all score 1/61. a was seen first (list 1), then x, then c.
    fused = fuse_rrf([["a"], ["x"], ["c"]])

    assert items(fused) == ["a", "x", "c"]


def test_k_changes_how_much_first_place_is_worth():
    assert [score for _item, score in fuse_rrf([["a", "b"]], k=0)] == pytest.approx(
        [1 / 1, 1 / 2]
    )
    assert RRF_K == 60


def test_items_can_be_any_hashable_value_like_a_chunk_position():
    vector = [("guide.pdf", 30, 0), ("guide.pdf", 42, 0)]
    keyword = [("guide.pdf", 42, 0)]

    assert items(fuse_rrf([vector, keyword])) == [
        ("guide.pdf", 42, 0),
        ("guide.pdf", 30, 0),
    ]


def test_the_lists_given_are_not_changed():
    vector = ["a", "b"]
    keyword = ["b", "c"]

    fuse_rrf([vector, keyword])

    assert vector == ["a", "b"]
    assert keyword == ["b", "c"]


def test_a_negative_k_is_refused():
    with pytest.raises(ValueError, match="k"):
        fuse_rrf([["a"]], k=-1)
