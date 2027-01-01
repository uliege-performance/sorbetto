# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import (
    PerformanceOrdering,
    PerformanceOrderingInducedByOneScore,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import AbstractRanking, Entity, RankingScore


class _Ranking(AbstractRanking):
    """The simplest concrete class, to test the constructor of the abstract class."""

    values = None

    def getAllStableRanks(self): ...
    def getStableRank(self, entity): ...
    def getAllMinRanks(self): ...
    def getMinRank(self, entity): ...
    def getAllMaxRanks(self): ...
    def getMaxRank(self, entity): ...
    def getEntitiesAtRank(self, rank): ...


def test_performance_ordering():
    entities = [Entity(TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3), "A")]
    score = RankingScore.getAccuracy()
    ordering = PerformanceOrderingInducedByOneScore(score)
    reversed_ordering = PerformanceOrdering(ordering.getRelationBetterOrEquivalent())

    for valid in (ordering, reversed_ordering):
        assert _Ranking(entities, valid).performance_ordering is valid

    # Neither the score nor the preorder is the performance ordering.
    for not_ordering in (score, ordering.getRelationWorseOrEquivalent()):
        with pytest.raises(AssertionError):
            _Ranking(entities, not_ordering)
