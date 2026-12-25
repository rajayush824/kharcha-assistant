"""Turn the ranks of many questions into one number per search.

A rank is the place of the first right chunk: 1 = first, 2 = second, None = not found.

    question            rank    in the top 5?    1 / rank
    Form 16A?           1       yes              1.00
    TDS on rent?        4       yes              0.25
    PAN missing?        None    no               0.00
    Apply for a TAN?    1       yes              1.00
                                3 of 4           2.25 of 4
                                hit rate 0.75    MRR 0.5625
"""

from collections.abc import Sequence


def hit_rate(ranks: Sequence[int | None], k: int) -> float:
    """The share of questions with a right chunk in the top k, from 0 to 1.

    - A rank counts if it is k or better (smaller). None never counts.
    - Divide by ALL the questions, also the ones with None.
    - ValueError if there are no ranks, or if k is below 1.
    """
    if k <= 0:
        raise ValueError("k should be more than 0")
    if len(ranks) == 0:
        raise ValueError("ranks is empty: no questions were measured")

    hit_r = 0
    for rank in ranks:
        if rank is not None and rank <= k:
            hit_r += 1

    return hit_r / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """The average of 1 / rank over all the questions, from 0 to 1.

    - Rank 1 gives 1, rank 2 gives 0.5, rank 4 gives 0.25. None gives 0.
    - Divide by ALL the questions, also the ones with None.
    - ValueError if there are no ranks.
    """
    if len(ranks) == 0:
        raise ValueError("ranks is empty: no questions were measured")

    total = 0
    for rank in ranks:
        if rank is not None:
            total += 1 / rank

    return total / len(ranks)
