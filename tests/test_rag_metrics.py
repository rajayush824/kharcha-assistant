"""Hit rate and MRR.

Tests hit_rate and mean_reciprocal_rank in app/rag/metrics.py. No database and no model.
"""

import pytest

from app.rag.metrics import hit_rate, mean_reciprocal_rank

RANKS = [1, 4, None, 1]  # the table at the top of metrics.py


def test_hit_rate_is_the_share_of_questions_with_a_right_chunk_in_the_top_k():
    assert hit_rate(RANKS, k=5) == 0.75


def test_a_smaller_k_is_harder():
    assert hit_rate(RANKS, k=1) == 0.5


def test_a_rank_of_exactly_k_counts():
    assert hit_rate([4], k=4) == 1.0
    assert hit_rate([4], k=3) == 0.0


def test_mrr_is_the_average_of_1_over_rank():
    # (1 + 1/4 + 0 + 1) / 4
    assert mean_reciprocal_rank(RANKS) == pytest.approx(0.5625)


def test_mrr_sees_a_better_order_that_hit_rate_misses():
    before, after = [5, 5], [1, 2]

    assert hit_rate(before, k=5) == hit_rate(after, k=5) == 1.0
    assert mean_reciprocal_rank(before) == pytest.approx(0.2)
    assert mean_reciprocal_rank(after) == pytest.approx(0.75)


def test_nothing_found_is_0_not_an_error():
    assert hit_rate([None, None], k=5) == 0
    assert mean_reciprocal_rank([None, None]) == 0


def test_no_questions_is_an_error():
    # 0 would look like a terrible search, but nothing was measured.
    with pytest.raises(ValueError):
        hit_rate([], k=5)
    with pytest.raises(ValueError):
        mean_reciprocal_rank([])


def test_k_below_1_is_an_error():
    with pytest.raises(ValueError):
        hit_rate(RANKS, k=0)
