# Copyright (c) 2027-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from sorbetto.performance import AbstractScore, PerformanceOrderingInducedByScores

from ._ranking_score import RankingScore
from ._transformed_ranking_score import TransformedRankingScore

# The performance orderings on Tiles are those induced by a single ranking score, or by a
# strictly increasing transformation of it. These functions retrieve this ranking score.


def getRankingScoreInducingSameOrdering(score: AbstractScore) -> RankingScore:
    """
    Returns a ranking score that induces the same performance ordering as the given score. The
    constraint on performances has to be taken from the given score.

    Args:
        score (AbstractScore): a RankingScore, or a TransformedRankingScore.

    Returns:
        RankingScore: the ranking score.

    Raises:
        TypeError: if the score is neither a RankingScore nor a TransformedRankingScore.
        ValueError: if the score is a TransformedRankingScore whose transformation is not
            strictly increasing on the open interval (0, 1).
    """
    if isinstance(score, RankingScore):
        return score
    if not isinstance(score, TransformedRankingScore):
        raise TypeError(
            f'The score "{score.name}" is neither a ranking score nor a transformation of a '
            "ranking score."
        )
    # We do not use score.inducesSamePerformanceOrdering(), as it also requires the
    # transformation to be defined at 0 and 1. This would exclude the positive
    # likelihood ratio, although it ranks as PPV wherever it is defined.
    if not score.transformation.isStrictlyIncreasing(0.0, 1.0):
        raise ValueError(
            f'The score "{score.name}" does not induce the same performance ordering as a '
            "ranking score, because its transformation is not strictly increasing on (0, 1)."
        )
    return score.rankingScore


def getRankingScoreInducingOrdering(
    ordering: PerformanceOrderingInducedByScores,
) -> RankingScore:
    """
    Returns a ranking score that induces the given performance ordering. The constraint on
    performances has to be taken from the score of the ordering.

    Args:
        ordering (PerformanceOrderingInducedByScores): the performance ordering, induced by a
            single score.

    Returns:
        RankingScore: the ranking score.

    Raises:
        TypeError: see :func:`getRankingScoreInducingSameOrdering`.
        ValueError: if the ordering is induced by several scores, or see
            :func:`getRankingScoreInducingSameOrdering`.
    """
    assert isinstance(ordering, PerformanceOrderingInducedByScores)
    if len(ordering.scores) != 1:
        raise ValueError(
            f'The "{ordering.name}" is not the one of a ranking score, because it is induced '
            f"by {len(ordering.scores)} scores, and not by a single one."
        )
    return getRankingScoreInducingSameOrdering(ordering.score)
