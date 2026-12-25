"""Merge several best-first lists into one with Reciprocal Rank Fusion.

Vector search and keyword search score chunks in different units (a distance from 0 to
2, a word score like 0.1), so the scores can't be added. RRF uses only each chunk's
place in each list:

    score(chunk) = sum over the lists it is in of 1 / (k + rank)      rank 1 = first

A chunk near the top of both lists beats one that only one list liked.
"""

from collections.abc import Hashable, Sequence

# 60 comes from the paper that introduced RRF (Cormack, Clarke and Buettcher, 2009).
# A bigger k makes 1st and 10th place count more alike.
RRF_K = 60


def fuse_rrf(
    rankings: Sequence[Sequence[Hashable]], k: int = RRF_K
) -> list[tuple[Hashable, float]]:
    """Merge best-first lists into one, best first, with each item's score.

    - An item in a list at rank r (1 = first) gets 1 / (k + r) from that list.
      Its score is the sum over every list it appears in.
    - Return (item, score) pairs, highest score first.
    - Ties: the item seen first comes first (read list 1 top to bottom, then list 2...).
    - Don't change the lists you are given.
    - ValueError if k is below 0.
    """
    if k < 0:
        raise ValueError(f"k must be 0 or more, got {k}")

    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)

    # sorted keeps tied items in the order the dict got them: first seen, first.
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
