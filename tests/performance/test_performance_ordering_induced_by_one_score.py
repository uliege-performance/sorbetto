# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import (
    PerformanceOrderingInducedByOneScore,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore

LOW = TwoClassClassificationPerformance(0.25, 0.25, 0.25, 0.25)
HIGH = TwoClassClassificationPerformance(0.5, 0.125, 0.125, 0.25)
# Same accuracy as HIGH.
HIGH_BIS = TwoClassClassificationPerformance(0.25, 0.125, 0.125, 0.5)


@pytest.mark.parametrize(
    "p1, p2, worse, equivalent, better",
    [
        pytest.param(LOW, HIGH, True, False, False, id="worse"),
        pytest.param(HIGH, HIGH_BIS, False, True, False, id="equivalent"),
        pytest.param(HIGH, LOW, False, False, True, id="better"),
    ],
)
def test_relations(p1, p2, worse, equivalent, better):
    ordering = PerformanceOrderingInducedByOneScore(RankingScore.getAccuracy())
    assert ordering.getRelationWorse()(p1, p2) == worse
    assert ordering.getRelationEquivalent()(p1, p2) == equivalent
    assert ordering.getRelationBetter()(p1, p2) == better
    assert ordering.getRelationWorseOrEquivalent()(p1, p2) == (worse or equivalent)
    assert ordering.getRelationBetterOrEquivalent()(p1, p2) == (better or equivalent)
    assert ordering.getRelationComparable()(p1, p2)
    assert not ordering.getRelationIncomparable()(p1, p2)


def test_properties_of_relations():
    ordering = PerformanceOrderingInducedByOneScore(RankingScore.getAccuracy())
    assert ordering.getRelationEquivalent().isEquivalence()
    assert ordering.getRelationWorse().isStrictOrder()
    assert ordering.getRelationBetter().isStrictOrder()
    assert ordering.getRelationIncomparable().isIrreflexive()
    assert ordering.getRelationIncomparable().isSymmetric()
    assert ordering.getRelationComparable().isReflexive()
    assert ordering.getRelationComparable().isSymmetric()
    assert ordering.getRelationWorseOrEquivalent().isPreorder()
    assert ordering.getRelationBetterOrEquivalent().isPreorder()


def test_ordering_is_a_preorder_but_neither_an_equivalence_nor_an_order():
    ordering = PerformanceOrderingInducedByOneScore(RankingScore.getAccuracy())
    assert ordering.isPreorder()

    # Not symmetric, so not an equivalence.
    assert ordering(LOW, HIGH) and not ordering(HIGH, LOW)
    assert not ordering.isEquivalence()

    # Reflexive, so not a strict order.
    assert ordering(LOW, LOW)
    assert not ordering.isStrictOrder()

    # Not antisymmetric, so not a non-strict order, neither partial nor total.
    assert ordering(HIGH, HIGH_BIS) and ordering(HIGH_BIS, HIGH) and HIGH != HIGH_BIS
    assert not ordering.isNonStrictOrder()
    assert not ordering.isPartialOrder()
    assert not ordering.isTotalOrder()
