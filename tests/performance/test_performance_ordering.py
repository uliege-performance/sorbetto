# Copyright (c) 2027-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.math import AbstractHomogeneousBinaryRelation
from sorbetto.performance import (
    PerformanceOrdering,
    PerformanceOrderingInducedByScores,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore

LOW = TwoClassClassificationPerformance(0.25, 0.25, 0.25, 0.25)
HIGH = TwoClassClassificationPerformance(0.5, 0.125, 0.125, 0.25)

ACCURACY = PerformanceOrderingInducedByScores(RankingScore.getAccuracy())
TPR = PerformanceOrderingInducedByScores(RankingScore.getTruePositiveRate())


def test_constructor():
    preorder = ACCURACY.isWorseThanOrEquivalentTo
    ordering = PerformanceOrdering(preorder)
    assert ordering.isWorseThanOrEquivalentTo is preorder
    assert ordering.name == "performance ordering based on " + preorder.name
    assert PerformanceOrdering(preorder, "my name").name == "my name"


def test_reversed_ordering():
    ordering = PerformanceOrdering(ACCURACY.isBetterThanOrEquivalentTo)
    assert ordering.isBetterThan(LOW, HIGH)
    assert ordering.isWorseThan(HIGH, LOW)
    assert ordering.areEquivalent(LOW, LOW)
    assert ordering.areEquivalent.isEquivalence()
    assert ordering.isWorseThan.isStrictOrder()


def test_intersection_of_two_preorders():
    # Worse or equivalent for both scores. The intersection of two preorders is a preorder.
    ordering = PerformanceOrdering(
        ACCURACY.isWorseThanOrEquivalentTo & TPR.isWorseThanOrEquivalentTo
    )
    # The accuracy is higher than for LOW, but TPR is lower.
    other = TwoClassClassificationPerformance(0.75, 0.0, 0.25, 0.0)
    assert ordering.isWorseThan(LOW, HIGH)
    assert ordering.isBetterThan(HIGH, LOW)
    assert ordering.areIncomparable(LOW, other)
    assert not ordering.areComparable(LOW, other)


def test_relation_must_be_a_preorder():
    for not_preorder in (
        ACCURACY.isBetterThan,
        ACCURACY.isWorseThan,
        ACCURACY.areIncomparable,
    ):
        with pytest.raises(AssertionError):
            PerformanceOrdering(not_preorder)

    # It is not known if the union of two preorders is transitive.
    union = ACCURACY.isWorseThanOrEquivalentTo | TPR.isWorseThanOrEquivalentTo
    with pytest.raises(NotImplementedError):
        PerformanceOrdering(union)

    for not_relation in (ACCURACY, RankingScore.getAccuracy(), None):
        with pytest.raises(AssertionError):
            PerformanceOrdering(not_relation)


def test_relations_are_precomputed_and_read_only():
    for name in (
        "isWorseThan",
        "isBetterThan",
        "areEquivalent",
        "areIncomparable",
        "isWorseThanOrEquivalentTo",
        "isBetterThanOrEquivalentTo",
        "areComparable",
    ):
        relation = getattr(ACCURACY, name)
        assert isinstance(relation, AbstractHomogeneousBinaryRelation)
        assert getattr(ACCURACY, name) is relation
        with pytest.raises(AttributeError):
            setattr(ACCURACY, name, relation)
