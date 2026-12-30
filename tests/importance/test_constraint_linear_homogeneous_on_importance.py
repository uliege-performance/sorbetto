# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import random

import pytest

from sorbetto.importance import (
    ConstraintCanonical,
    ConstraintImportanceAdaptedToClassPriors,
    ConstraintImportanceAdaptedToPredictionRates,
    ConstraintLinearHomogeneousOnImportance,
    ConstraintRelativeImportanceSatisfyingUnsatisfying,
    Importance,
)
from sorbetto.ranking import RankingScore


def test_method_samePerformanceOrdering():
    NUM_TRIALS = 100
    for _ in range(NUM_TRIALS):
        itn = random.random()
        ifp = random.random()
        ifn = random.random()
        itp = random.random()
        i = Importance(itn, ifp, ifn, itp)

        c = ConstraintCanonical()
        c.samePerformanceOrdering(i)

        for priorPos in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
            c = ConstraintImportanceAdaptedToClassPriors(priorPos)
            c.samePerformanceOrdering(i)

        for ratePos in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
            c = ConstraintImportanceAdaptedToPredictionRates(ratePos)
            c.samePerformanceOrdering(i)


def test_known_canonicals():
    c = ConstraintCanonical()

    score = RankingScore.getTrueNegativeRate()
    assert c(score.importance)

    score = RankingScore.getSpecificity()
    assert c(score.importance)

    score = RankingScore.getSelectivity()
    assert c(score.importance)

    score = RankingScore.getInverseRecall()
    assert c(score.importance)

    score = RankingScore.getTruePositiveRate()
    assert c(score.importance)

    score = RankingScore.getSensitivity()
    assert c(score.importance)

    score = RankingScore.getRecall()
    assert c(score.importance)

    score = RankingScore.getNegativePredictiveValue()
    assert c(score.importance)

    score = RankingScore.getInversePrecision()
    assert c(score.importance)

    score = RankingScore.getPositivePredictiveValue()
    assert c(score.importance)

    score = RankingScore.getPrecision()
    assert c(score.importance)

    score = RankingScore.getF(beta=1.0)
    assert c(score.importance)

    score = RankingScore.getDiceSorensenCoefficient()
    assert c(score.importance)

    score = RankingScore.getDiceSimilarityCoefficient()
    assert c(score.importance)

    score = RankingScore.getZijdenbosSimilarityIndex()
    assert c(score.importance)

    score = RankingScore.getCzekanowskiBinaryIndex()
    assert c(score.importance)

    score = RankingScore.getInverseF(beta=1.0)
    assert c(score.importance)

    score = RankingScore.getAccuracy()
    assert c(score.importance)

    for priorPos in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
        score = RankingScore.getMacroAveragedRecall(priorPos)
        assert c(score.importance)

        score = RankingScore.getBalancedAccuracy(priorPos)
        assert c(score.importance)

    for ratePos in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
        score = RankingScore.getMacroAveragedPrecision(ratePos)
        assert c(score.importance)


def test_known_adapted_to_class_priors():
    for priorPos in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
        c = ConstraintImportanceAdaptedToClassPriors(priorPos)

        score = RankingScore.getTrueNegativeRate()
        assert c(score.importance)

        score = RankingScore.getSpecificity()
        assert c(score.importance)

        score = RankingScore.getSelectivity()
        assert c(score.importance)

        score = RankingScore.getInverseRecall()
        assert c(score.importance)

        score = RankingScore.getTruePositiveRate()
        assert c(score.importance)

        score = RankingScore.getSensitivity()
        assert c(score.importance)

        score = RankingScore.getRecall()
        assert c(score.importance)

        score = RankingScore.getStandardizedNegativePredictiveValue(priorPos)
        assert c(score.importance)

        score = RankingScore.getStandardizedPositivePredictiveValue(priorPos)
        assert c(score.importance)

        score = RankingScore.getSkewInsensitiveVersionOfF1(priorPos)
        assert c(score.importance)

        score = RankingScore.getAccuracy()
        assert c(score.importance)

        score = RankingScore.getMacroAveragedRecall(priorPos)
        assert c(score.importance)

        score = RankingScore.getBalancedAccuracy(priorPos)
        assert c(score.importance)


def test_known_adapted_to_prediction_rates():
    for ratePos in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
        c = ConstraintImportanceAdaptedToPredictionRates(ratePos)

        score = RankingScore.getNegativePredictiveValue()
        assert c(score.importance)

        score = RankingScore.getInversePrecision()
        assert c(score.importance)

        score = RankingScore.getPositivePredictiveValue()
        assert c(score.importance)

        score = RankingScore.getPrecision()
        assert c(score.importance)

        score = RankingScore.getAccuracy()
        assert c(score.importance)

        score = RankingScore.getMacroAveragedPrecision(ratePos)
        assert c(score.importance)


def test_equality():
    Constraint = ConstraintLinearHomogeneousOnImportance
    constraint = Constraint(1.0, -2.0, -3.0, 0.5)

    # Proportional coefficients, whatever the scale and the sign.
    for k in (1.0, 2.0, -1.0, 1e-5, 1e5):
        assert constraint == Constraint(k, -2.0 * k, -3.0 * k, 0.5 * k)

    assert constraint != Constraint(1.0, -2.0, -3.0, 0.6)
    assert constraint != Constraint(1.0, 2.0, -3.0, 0.5)
    assert Constraint(1e-5, 0.0, 0.0, 0.0) != Constraint(0.0, 1e-5, 0.0, 0.0)
    assert constraint != "constraint"

    always = Constraint(0.0, 0.0, 0.0, 0.0)
    assert always == Constraint(0.0, 0.0, 0.0, 0.0)
    assert always != constraint and constraint != always


def test_equality_of_canonical_and_adapted_constraints():
    """
    For all these constraints, the sum of the coefficients is zero.
    """
    canonical = ConstraintCanonical()
    values = [0.0, 0.2, 0.5, 0.7, 1.0]
    for v1 in values:
        priors = ConstraintImportanceAdaptedToClassPriors(v1)
        rates = ConstraintImportanceAdaptedToPredictionRates(v1)

        # When the two classes have the same weight, all are the canonical constraint.
        assert (canonical == priors) == (v1 == 0.5)
        assert (canonical == rates) == (v1 == 0.5)
        assert (priors == rates) == (v1 == 0.5)

        for v2 in values:
            other_priors = ConstraintImportanceAdaptedToClassPriors(v2)
            other_rates = ConstraintImportanceAdaptedToPredictionRates(v2)
            assert (priors == other_priors) == (v1 == v2)
            assert (rates == other_rates) == (v1 == v2)


@pytest.mark.parametrize("ratio", [0.5, 1.0, 3.0])
def test_equality_with_relative_importance(ratio):
    constraint = ConstraintRelativeImportanceSatisfyingUnsatisfying(ratio, 1.0)
    assert constraint == ConstraintRelativeImportanceSatisfyingUnsatisfying(
        2.0 * ratio, 2.0
    )
    assert (constraint == ConstraintCanonical()) == (ratio == 1.0)
