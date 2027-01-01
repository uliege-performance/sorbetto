# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sorbetto.math import AbstractHomogeneousBinaryRelation
from sorbetto.performance import (
    PerformanceOrdering,
    PerformanceOrderingInducedByScores,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore, TransformedRankingScore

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
    ordering = PerformanceOrderingInducedByScores(RankingScore.getAccuracy())
    assert ordering.getRelationWorse()(p1, p2) == worse
    assert ordering.getRelationEquivalent()(p1, p2) == equivalent
    assert ordering.getRelationBetter()(p1, p2) == better
    assert ordering.getRelationWorseOrEquivalent()(p1, p2) == (worse or equivalent)
    assert ordering.getRelationBetterOrEquivalent()(p1, p2) == (better or equivalent)
    assert ordering.getRelationComparable()(p1, p2)
    assert not ordering.getRelationIncomparable()(p1, p2)


def test_properties_of_relations():
    ordering = PerformanceOrderingInducedByScores(RankingScore.getAccuracy())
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
    ordering = PerformanceOrderingInducedByScores(RankingScore.getAccuracy())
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
    ordering = PerformanceOrderingInducedByScores(score)
    assert isinstance(ordering, PerformanceOrdering)
    assert ordering.score is score
    assert ordering.scores == (score,)
    assert ordering.name == "performance ordering induced by " + score.name
    assert PerformanceOrderingInducedByScores(score, "my name").name == "my name"

    # The ordering is a group of relations. It is not a relation itself.
    assert not isinstance(ordering, AbstractHomogeneousBinaryRelation)
    assert not callable(ordering)

    preorder = ordering.getRelationWorseOrEquivalent()
    assert isinstance(preorder, PerformanceOrderingInducedByScores.Preorder)
    assert preorder is ordering.getRelationWorseOrEquivalent()
    assert preorder.score is score

    with pytest.raises(AssertionError):
        PerformanceOrderingInducedByScores("accuracy")
    with pytest.raises(AssertionError):
        PerformanceOrderingInducedByScores.Preorder("accuracy")


def test_undefined_score():
    ordering = PerformanceOrderingInducedByScores(
        RankingScore.getPositivePredictiveValue()
    )
    undefined = TwoClassClassificationPerformance(0.5, 0.0, 0.5, 0.0)
    undefined_bis = TwoClassClassificationPerformance(0.25, 0.0, 0.75, 0.0)
    for other in (LOW, undefined_bis):
        assert ordering.getRelationIncomparable()(undefined, other)
        assert not ordering.getRelationComparable()(undefined, other)
    assert ordering.getRelationEquivalent()(undefined, undefined)


def test_several_scores():
    tnr = RankingScore.getTrueNegativeRate()
    tpr = RankingScore.getTruePositiveRate()
    ordering = PerformanceOrderingInducedByScores([tnr, tpr])
    assert ordering.scores == (tnr, tpr)
    assert ordering.name == f"performance ordering induced by {tnr.name}, {tpr.name}"
    with pytest.raises(ValueError):
        ordering.score

    # TNR is 0.5 or 0.75, and TPR is 0.5 or 0.75.
    p = {
        (i, j): TwoClassClassificationPerformance(
            i / 8, (4 - i) / 8, (4 - j) / 8, j / 8
        )
        for i in (2, 3)
        for j in (2, 3)
    }
    # The same rates as p[2, 3], with other class priors.
    same_rates = TwoClassClassificationPerformance(0.125, 0.125, 0.1875, 0.5625)
    assert ordering.getRelationWorse()(p[2, 2], p[3, 3])
    assert ordering.getRelationWorse()(p[2, 2], p[2, 3])
    assert ordering.getRelationBetter()(p[3, 3], p[3, 2])
    assert ordering.getRelationIncomparable()(p[2, 3], p[3, 2])
    assert ordering.getRelationEquivalent()(p[2, 3], same_rates)

    assert ordering.getRelationWorseOrEquivalent().isPreorder()
    assert ordering.getRelationEquivalent().isEquivalence()
    assert ordering.getRelationWorse().isStrictOrder()
    assert ordering.getRelationBetter().isStrictOrder()


def test_coherence_with_the_orderings_of_each_score():
    rng = np.random.default_rng(0)
    scores = (
        RankingScore.getAccuracy(),
        RankingScore.getPositivePredictiveValue(),
        RankingScore.getTruePositiveRate(),
    )
    ordering = PerformanceOrderingInducedByScores(scores)
    preorder = ordering.getRelationWorseOrEquivalent()
    others = [PerformanceOrderingInducedByScores(score) for score in scores]
    performances = []
    for _ in range(25):
        # Small integers, in order to have equal values and undefined scores.
        counts = rng.integers(0, 3, 4) + np.array([1, 0, 0, 0])
        performances.append(
            TwoClassClassificationPerformance(
                *(float(x) for x in counts / counts.sum())
            )
        )
    relations = (
        ordering.getRelationWorse(),
        ordering.getRelationBetter(),
        ordering.getRelationEquivalent(),
        ordering.getRelationIncomparable(),
    )
    for p1 in performances:
        for p2 in performances:
            expected = all(o.getRelationWorseOrEquivalent()(p1, p2) for o in others)
            assert preorder(p1, p2) == expected
            assert sum(relation(p1, p2) for relation in relations) == 1


def test_invalid_scores():
    accuracy = RankingScore.getAccuracy()
    for invalid in ([], [accuracy, "TPR"], [accuracy, None]):
        with pytest.raises(AssertionError):
            PerformanceOrderingInducedByScores(invalid)


def test_opposite_scores():
    # These scores disagree, except for the performances with equal values. Only the
    # properties that are true for all scores can be claimed: this relation is symmetric.
    ordering = PerformanceOrderingInducedByScores(
        [
            RankingScore.getTrueNegativeRate(),
            TransformedRankingScore.getFalsePositiveRate(),
        ]
    )
    preorder = ordering.getRelationWorseOrEquivalent()
    assert preorder.isPreorder()
    assert not preorder(LOW, HIGH) and not preorder(HIGH, LOW)
    with pytest.raises(NotImplementedError):
        preorder.isSymmetric()
