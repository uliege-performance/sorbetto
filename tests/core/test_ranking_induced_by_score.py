# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.ranking import Entity, RankingInducedByScore, RankingScore


def _getEntity(accuracy: float, name: str) -> Entity:
    satisfying = 0.5 * accuracy
    unsatisfying = 0.5 - satisfying
    performance = TwoClassClassificationPerformance(
        satisfying, unsatisfying, unsatisfying, satisfying
    )
    return Entity(performance, name=name)


def test_ranks_without_ties():
    # The entities are neither in increasing nor in decreasing order.
    entities = [_getEntity(0.75, "A"), _getEntity(0.25, "B"), _getEntity(0.5, "C")]
    ranking = RankingInducedByScore(entities, RankingScore.getAccuracy())
    for entity, rank in zip(entities, [1, 3, 2]):
        assert ranking.getMinRank(entity) == rank
        assert ranking.getMaxRank(entity) == rank
        assert ranking.getAvgRank(entity) == rank
        assert ranking.getStableRank(entity) == rank
        assert ranking.getEntitiesAtRank(rank) == [entity]


def test_ranks_with_ties():
    entities = [
        _getEntity(0.5, "A"),
        _getEntity(0.75, "B"),
        _getEntity(0.25, "C"),
        _getEntity(0.5, "D"),
    ]
    ranking = RankingInducedByScore(entities, RankingScore.getAccuracy())
    for entity, min_rank, max_rank in zip(entities, [2, 1, 4, 2], [3, 1, 4, 3]):
        assert ranking.getMinRank(entity) == min_rank
        assert ranking.getMaxRank(entity) == max_rank
        assert ranking.getAvgRank(entity) == 0.5 * (min_rank + max_rank)
        assert min_rank <= ranking.getStableRank(entity) <= max_rank


@pytest.mark.parametrize("seed", range(20))
def test_axiom_1(seed):
    """
    Check the bounds given in Axiom 1 of :cite:t:`Pierard2025Foundations`, for the ranks
    of a single entity, as well as their consistency with the ranks of all entities.
    """
    rng = np.random.default_rng(seed)
    score = RankingScore.getF(beta=1.0)
    entities = []
    for i in range(8):
        # Small integers, in order to have ties.
        counts = rng.integers(1, 4, 4)
        ptn, pfp, pfn, ptp = (float(p) for p in counts / counts.sum())
        performance = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp)
        entities.append(Entity(performance, name=str(i)))
    ranking = RankingInducedByScore(entities, score)

    values = [score(entity.performance) for entity in entities]
    for i, entity in enumerate(entities):
        min_rank = 1 + sum(values[i] < value for value in values)
        max_rank = sum(values[i] <= value for value in values)
        assert ranking.getMinRank(entity) == min_rank
        assert ranking.getMaxRank(entity) == max_rank
        assert min_rank <= ranking.getStableRank(entity) <= max_rank
        assert ranking.getMinRank(entity) == ranking.getAllMinRanks()[i]
        assert ranking.getMaxRank(entity) == ranking.getAllMaxRanks()[i]
        assert ranking.getAvgRank(entity) == ranking.getAllAvgRanks()[i]
        assert ranking.getStableRank(entity) == ranking.getAllStableRanks()[i]


def test_constructor_checks_arguments():
    entities = [_getEntity(0.75, "A"), _getEntity(0.25, "B")]
    score = RankingScore.getAccuracy()

    assert RankingInducedByScore(entities, score, "my ranking").name == "my ranking"
    assert list(RankingInducedByScore(tuple(entities), score).getAllMinRanks()) == [
        1,
        2,
    ]

    with pytest.raises(AssertionError):
        RankingInducedByScore(set(entities), score)
    with pytest.raises(AssertionError):
        RankingInducedByScore((entity for entity in entities), score)
    with pytest.raises(AssertionError):
        RankingInducedByScore([entity.performance for entity in entities], score)
    with pytest.raises(AssertionError):
        RankingInducedByScore(entities, lambda performance: 0.5)
    with pytest.raises(AssertionError):
        RankingInducedByScore(entities, score, 3)
