# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import (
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


def test_performance_ordering_must_be_a_preorder():
    entities = [Entity(TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3), "A")]
    score = RankingScore.getAccuracy()
    ordering = PerformanceOrderingInducedByOneScore(score)

    for preorder in (ordering, ordering.getConverse()):
        assert _Ranking(entities, preorder).performance_ordering is preorder

    for not_preorder in (
        ordering.getRelationBetter(),
        ordering.getRelationWorse(),
        ordering.getRelationIncomparable(),
    ):
        with pytest.raises(AssertionError):
            _Ranking(entities, not_preorder)

    # The score is not the performance ordering that it induces.
    with pytest.raises(AssertionError):
        _Ranking(entities, score)
