# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.math import AbstractHomogeneousBinaryRelation
from sorbetto.performance import (
    PerformanceOrdering,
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


def test_relation_is_a_preorder_but_neither_an_equivalence_nor_an_order():
    ordering = PerformanceOrderingInducedByOneScore(RankingScore.getAccuracy())
    preorder = ordering.getRelationWorseOrEquivalent()
    assert preorder.isPreorder()

    # Not symmetric, so not an equivalence.
    assert preorder(LOW, HIGH) and not preorder(HIGH, LOW)
    assert not preorder.isEquivalence()

    # Reflexive, so not a strict order.
    assert preorder(LOW, LOW)
    assert not preorder.isStrictOrder()

    # Not antisymmetric, so not a non-strict order, neither partial nor total.
    assert preorder(HIGH, HIGH_BIS) and preorder(HIGH_BIS, HIGH) and HIGH != HIGH_BIS
    assert not preorder.isNonStrictOrder()
    assert not preorder.isPartialOrder()
    assert not preorder.isTotalOrder()


def test_interface():
    score = RankingScore.getAccuracy()
    ordering = PerformanceOrderingInducedByOneScore(score)
    assert isinstance(ordering, PerformanceOrdering)
    assert ordering.score is score
    assert ordering.name == "performance ordering induced by " + score.name
    assert PerformanceOrderingInducedByOneScore(score, "my name").name == "my name"

    # The ordering is a group of relations. It is not a relation itself.
    assert not isinstance(ordering, AbstractHomogeneousBinaryRelation)
    assert not callable(ordering)

    preorder = ordering.getRelationWorseOrEquivalent()
    assert isinstance(preorder, PerformanceOrderingInducedByOneScore.Preorder)
    assert preorder is ordering.getRelationWorseOrEquivalent()
    assert preorder.score is score

    with pytest.raises(AssertionError):
        PerformanceOrderingInducedByOneScore("accuracy")
    with pytest.raises(AssertionError):
        PerformanceOrderingInducedByOneScore.Preorder("accuracy")


def test_undefined_score():
    ordering = PerformanceOrderingInducedByOneScore(
        RankingScore.getPositivePredictiveValue()
    )
    undefined = TwoClassClassificationPerformance(0.5, 0.0, 0.5, 0.0)
    undefined_bis = TwoClassClassificationPerformance(0.25, 0.0, 0.75, 0.0)
    for other in (LOW, undefined_bis):
        assert ordering.getRelationIncomparable()(undefined, other)
        assert not ordering.getRelationComparable()(undefined, other)
    assert ordering.getRelationEquivalent()(undefined, undefined)
