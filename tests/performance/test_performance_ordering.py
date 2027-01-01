# Copyright (c) 2027-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import (
    PerformanceOrdering,
    PerformanceOrderingInducedByOneScore,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore

LOW = TwoClassClassificationPerformance(0.25, 0.25, 0.25, 0.25)
HIGH = TwoClassClassificationPerformance(0.5, 0.125, 0.125, 0.25)

ACCURACY = PerformanceOrderingInducedByOneScore(RankingScore.getAccuracy())
TPR = PerformanceOrderingInducedByOneScore(RankingScore.getTruePositiveRate())


def test_constructor():
    preorder = ACCURACY.getRelationWorseOrEquivalent()
    ordering = PerformanceOrdering(preorder)
    assert ordering.getRelationWorseOrEquivalent() is preorder
    assert ordering.name == "performance ordering based on " + preorder.name
    assert PerformanceOrdering(preorder, "my name").name == "my name"


def test_reversed_ordering():
    ordering = PerformanceOrdering(ACCURACY.getRelationBetterOrEquivalent())
    assert ordering.getRelationBetter()(LOW, HIGH)
    assert ordering.getRelationWorse()(HIGH, LOW)
    assert ordering.getRelationEquivalent()(LOW, LOW)
    assert ordering.getRelationEquivalent().isEquivalence()
    assert ordering.getRelationWorse().isStrictOrder()


def test_intersection_of_two_preorders():
    # Worse or equivalent for both scores. The intersection of two preorders is a preorder.
    ordering = PerformanceOrdering(
        ACCURACY.getRelationWorseOrEquivalent() & TPR.getRelationWorseOrEquivalent()
    )
    # The accuracy is higher than for LOW, but TPR is lower.
    other = TwoClassClassificationPerformance(0.75, 0.0, 0.25, 0.0)
    assert ordering.getRelationWorse()(LOW, HIGH)
    assert ordering.getRelationBetter()(HIGH, LOW)
    assert ordering.getRelationIncomparable()(LOW, other)
    assert not ordering.getRelationComparable()(LOW, other)


def test_relation_must_be_a_preorder():
    for not_preorder in (
        ACCURACY.getRelationBetter(),
        ACCURACY.getRelationWorse(),
        ACCURACY.getRelationIncomparable(),
    ):
        with pytest.raises(AssertionError):
            PerformanceOrdering(not_preorder)

    # It is not known if the union of two preorders is transitive.
    union = ACCURACY.getRelationWorseOrEquivalent() | TPR.getRelationWorseOrEquivalent()
    with pytest.raises(NotImplementedError):
        PerformanceOrdering(union)

    for not_relation in (ACCURACY, RankingScore.getAccuracy(), None):
        with pytest.raises(AssertionError):
            PerformanceOrdering(not_relation)
