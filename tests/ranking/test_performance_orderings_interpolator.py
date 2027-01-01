# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest
import scipy as sp

from sorbetto.importance._importance import Importance
from sorbetto.performance._constraint_fixed_class_priors import (
    ConstraintFixedClassPriors,
)
from sorbetto.performance._constraint_fixed_prediction_rates import (
    ConstraintFixedPredictionRates,
)
from sorbetto.performance._performance_ordering_induced_by_scores import (
    PerformanceOrderingInducedByScores,
)
from sorbetto.performance_distribution._uniform_distribution_of_two_class_classification_performances import (
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_distribution._uniform_distribution_of_two_class_classification_performances_for_fixed_class_priors import (
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
)
from sorbetto.performance_distribution._uniform_distribution_of_two_class_classification_performances_for_fixed_prediction_rates import (
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
)
from sorbetto.ranking._performance_orderings_induced_by_ranking_scores import (
    PerformanceOrderingsInducedByRankingScores,
)
from sorbetto.ranking._performance_orderings_interpolator import (
    PerformanceOrderingsInterpolator,
)
from sorbetto.ranking._ranking_score import RankingScore
from sorbetto.ranking._transformed_ranking_score import TransformedRankingScore


def _assert_same_performance_ordering(ordering_1, ordering_2):
    score_1 = ordering_1.score
    i_1 = score_1.importance
    a_1 = i_1.itp / (i_1.itn + i_1.itp)
    b_1 = i_1.ifn / (i_1.ifp + i_1.ifn)
    print("1:", a_1, b_1)

    score_2 = ordering_2.score
    i_2 = score_2.importance
    a_2 = i_2.itp / (i_2.itn + i_2.itp)
    b_2 = i_2.ifn / (i_2.ifp + i_2.ifn)
    print("2:", a_2, b_2)

    same_a = math.isclose(a_1, a_2, abs_tol=1e-6)
    same_b = math.isclose(b_1, b_2, abs_tol=1e-6)
    assert same_a and same_b


def test_weight_0_no_constraint():
    a_1 = np.random.random()
    a_2 = np.random.random()
    b = np.random.random()
    c_1 = np.random.random()
    c_2 = np.random.random()
    itn, ifp, ifn, itp = c_1 * (1 - a_1), (1 - c_1) * (1 - b), (1 - c_1) * b, c_1 * a_1
    importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
    itn, ifp, ifn, itp = c_2 * (1 - a_2), (1 - c_2) * (1 - b), (1 - c_2) * b, c_2 * a_2
    importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")
    ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
    ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

    constraint = None
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_1)

    a = np.random.random()
    b_1 = np.random.random()
    b_2 = np.random.random()
    c_1 = np.random.random()
    c_2 = np.random.random()
    itn, ifp, ifn, itp = c_1 * (1 - a), (1 - c_1) * (1 - b_1), (1 - c_1) * b_1, c_1 * a
    importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
    itn, ifp, ifn, itp = c_2 * (1 - a), (1 - c_2) * (1 - b_2), (1 - c_2) * b_2, c_2 * a
    importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")
    ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
    ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

    constraint = None
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_1)


def test_weight_0_with_constraints():
    itn, ifp, ifn, itp = np.random.dirichlet(
        [1.0, 1.0, 1.0, 1.0]
    )  # uniform distribution
    importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
    itn, ifp, ifn, itp = np.random.dirichlet(
        [1.0, 1.0, 1.0, 1.0]
    )  # uniform distribution
    importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")
    ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
    ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

    constraint = ConstraintFixedClassPriors(0.7)
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_1)

    constraint = ConstraintFixedPredictionRates(0.7)
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_1)


def test_weight_1_no_constraint():
    a_1 = np.random.random()
    a_2 = np.random.random()
    b = np.random.random()
    c_1 = np.random.random()
    c_2 = np.random.random()
    itn, ifp, ifn, itp = c_1 * (1 - a_1), (1 - c_1) * (1 - b), (1 - c_1) * b, c_1 * a_1
    importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
    itn, ifp, ifn, itp = c_2 * (1 - a_2), (1 - c_2) * (1 - b), (1 - c_2) * b, c_2 * a_2
    importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")
    ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
    ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

    constraint = None
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 1.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_2)

    a = np.random.random()
    b_1 = np.random.random()
    b_2 = np.random.random()
    c_1 = np.random.random()
    c_2 = np.random.random()
    itn, ifp, ifn, itp = c_1 * (1 - a), (1 - c_1) * (1 - b_1), (1 - c_1) * b_1, c_1 * a
    importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
    itn, ifp, ifn, itp = c_2 * (1 - a), (1 - c_2) * (1 - b_2), (1 - c_2) * b_2, c_2 * a
    importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")
    ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
    ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

    constraint = None
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 1.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_2)


def test_weight_1_with_constraints():
    itn, ifp, ifn, itp = np.random.dirichlet(
        [1.0, 1.0, 1.0, 1.0]
    )  # uniform distribution
    importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
    itn, ifp, ifn, itp = np.random.dirichlet(
        [1.0, 1.0, 1.0, 1.0]
    )  # uniform distribution
    importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")
    ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
    ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

    constraint = ConstraintFixedClassPriors(0.7)
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 1.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_2)

    constraint = ConstraintFixedPredictionRates(0.7)
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 1.0
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    _assert_same_performance_ordering(ordering, ordering_2)


def test_tpr_ppv():
    tpr = RankingScore.getTruePositiveRate()
    ordering_1 = PerformanceOrderingInducedByScores(tpr)
    ppv = RankingScore.getPositivePredictiveValue()
    ordering_2 = PerformanceOrderingInducedByScores(ppv)

    constraint = None
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.5
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    f1 = RankingScore.getF()
    expected_ordering = PerformanceOrderingInducedByScores(f1)
    _assert_same_performance_ordering(ordering, expected_ordering)


def test_tnr_npv():
    tnr = RankingScore.getTrueNegativeRate()
    ordering_1 = PerformanceOrderingInducedByScores(tnr)
    npv = RankingScore.getNegativePredictiveValue()
    ordering_2 = PerformanceOrderingInducedByScores(npv)

    constraint = None
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.5
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    invf1 = RankingScore.getInverseF()
    expected_ordering = PerformanceOrderingInducedByScores(invf1)
    _assert_same_performance_ordering(ordering, expected_ordering)


def test_npv_ppv():
    npv = RankingScore.getNegativePredictiveValue()
    ordering_1 = PerformanceOrderingInducedByScores(npv)
    ppv = RankingScore.getPositivePredictiveValue()
    ordering_2 = PerformanceOrderingInducedByScores(ppv)

    prior_pos = np.random.random()
    constraint = ConstraintFixedClassPriors(prior_pos)
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.5
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    ba = RankingScore.getBalancedAccuracy(prior_pos)
    expected_ordering = PerformanceOrderingInducedByScores(ba)
    _assert_same_performance_ordering(ordering, expected_ordering)

    weight = 1.0 - prior_pos
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    expected_ordering = PerformanceOrderingsInducedByRankingScores.getCohenKappa(
        priorPos=prior_pos
    )
    _assert_same_performance_ordering(ordering, expected_ordering)


def test_fone_invfone():
    f1 = RankingScore.getF()
    ordering_1 = PerformanceOrderingInducedByScores(f1)
    invf1 = RankingScore.getInverseF()
    ordering_2 = PerformanceOrderingInducedByScores(invf1)

    constraint = None
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.5
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    a = RankingScore.getAccuracy()
    expected_ordering = PerformanceOrderingInducedByScores(a)
    _assert_same_performance_ordering(ordering, expected_ordering)


def test_tnr_tpr():
    tnr = RankingScore.getTrueNegativeRate()
    ordering_1 = PerformanceOrderingInducedByScores(tnr)
    tpr = RankingScore.getTruePositiveRate()
    ordering_2 = PerformanceOrderingInducedByScores(tpr)

    prior_pos = np.random.random()
    constraint = ConstraintFixedClassPriors(prior_pos)
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 0.5
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    expected_ordering = PerformanceOrderingsInducedByRankingScores.getInformedness(
        prior_pos
    )
    _assert_same_performance_ordering(ordering, expected_ordering)

    rate_pos = np.random.random()
    constraint = ConstraintFixedPredictionRates(rate_pos)
    interpolator = PerformanceOrderingsInterpolator(ordering_1, ordering_2, constraint)
    weight = 1.0 - rate_pos
    ordering = interpolator.getInterpolatedPerformanceOrdering(weight)
    expected_ordering = PerformanceOrderingsInducedByRankingScores.getCohenKappa(
        ratePos=rate_pos
    )
    _assert_same_performance_ordering(ordering, expected_ordering)


def test_generator_without_constraint_horizontal():
    for trial in range(10):
        a_1 = np.random.random()
        a_2 = np.random.random()
        b = np.random.random()
        c_1 = np.random.random()
        c_2 = np.random.random()
        itn, ifp, ifn, itp = (
            c_1 * (1 - a_1),
            (1 - c_1) * (1 - b),
            (1 - c_1) * b,
            c_1 * a_1,
        )
        importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
        itn, ifp, ifn, itp = (
            c_2 * (1 - a_2),
            (1 - c_2) * (1 - b),
            (1 - c_2) * b,
            c_2 * a_2,
        )
        importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")

        ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
        ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

        constraint = None
        interpolator = PerformanceOrderingsInterpolator(
            ordering_1, ordering_2, constraint
        )
        importance_1 = interpolator.getImportance1()
        importance_2 = interpolator.getImportance2()
        weight = np.random.random()
        importance = interpolator.getInterpolatedImportance(weight)
        f = interpolator.getMeanGenerator()
        finv = f.getInverse()

        u = UniformDistributionOfTwoClassClassificationPerformances()
        p = u.drawOneAtRandom()
        score_1 = RankingScore(importance_1)
        score_2 = RankingScore(importance_2)
        score = RankingScore(importance)
        v_1 = score_1(p)
        v_2 = score_2(p)
        v = score(p)
        v_expected = finv((1 - weight) * f(v_1) + weight * f(v_2))
        assert math.isclose(v, v_expected, abs_tol=1e-6)


def test_generator_without_constraint_vertical():
    for trial in range(10):
        a = np.random.random()
        b_1 = np.random.random()
        b_2 = np.random.random()
        c_1 = np.random.random()
        c_2 = np.random.random()
        itn, ifp, ifn, itp = (
            c_1 * (1 - a),
            (1 - c_1) * (1 - b_1),
            (1 - c_1) * b_1,
            c_1 * a,
        )
        importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
        itn, ifp, ifn, itp = (
            c_2 * (1 - a),
            (1 - c_2) * (1 - b_2),
            (1 - c_2) * b_2,
            c_2 * a,
        )
        importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")

        ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
        ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

        constraint = None
        interpolator = PerformanceOrderingsInterpolator(
            ordering_1, ordering_2, constraint
        )
        importance_1 = interpolator.getImportance1()
        importance_2 = interpolator.getImportance2()
        weight = np.random.random()
        importance = interpolator.getInterpolatedImportance(weight)
        f = interpolator.getMeanGenerator()
        finv = f.getInverse()

        u = UniformDistributionOfTwoClassClassificationPerformances()
        p = u.drawOneAtRandom()
        score_1 = RankingScore(importance_1)
        score_2 = RankingScore(importance_2)
        score = RankingScore(importance)
        v_1 = score_1(p)
        v_2 = score_2(p)
        v = score(p)
        v_expected = finv((1 - weight) * f(v_1) + weight * f(v_2))
        assert math.isclose(v, v_expected, abs_tol=1e-6)


def test_generator_with_constraint_fixed_class_priors():
    for trial in range(10):
        prior_pos = np.random.random()

        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")

        ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
        ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

        constraint = ConstraintFixedClassPriors(prior_pos)
        interpolator = PerformanceOrderingsInterpolator(
            ordering_1, ordering_2, constraint
        )
        importance_1 = interpolator.getImportance1()
        importance_2 = interpolator.getImportance2()
        weight = np.random.random()
        importance = interpolator.getInterpolatedImportance(weight)
        f = interpolator.getMeanGenerator()
        finv = f.getInverse()

        u = UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors(
            prior_pos
        )
        p = u.drawOneAtRandom()
        assert math.isclose(p._prior_pos(), prior_pos, abs_tol=1e-6)
        score_1 = RankingScore(importance_1)
        score_2 = RankingScore(importance_2)
        score = RankingScore(importance)
        v_1 = score_1(p)
        v_2 = score_2(p)
        v = score(p)
        v_expected = finv((1 - weight) * f(v_1) + weight * f(v_2))
        assert math.isclose(v, v_expected, abs_tol=1e-6)


def test_generator_with_constraint_fixed_prediction_rates():
    for trial in range(10):
        rate_pos = np.random.random()

        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")

        ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
        ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

        constraint = ConstraintFixedPredictionRates(rate_pos)
        interpolator = PerformanceOrderingsInterpolator(
            ordering_1, ordering_2, constraint
        )
        importance_1 = interpolator.getImportance1()
        importance_2 = interpolator.getImportance2()
        weight = np.random.random()
        importance = interpolator.getInterpolatedImportance(weight)
        f = interpolator.getMeanGenerator()
        finv = f.getInverse()

        u = UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates(
            rate_pos
        )
        p = u.drawOneAtRandom()
        assert math.isclose(p._rate_pos(), rate_pos, abs_tol=1e-6)
        score_1 = RankingScore(importance_1)
        score_2 = RankingScore(importance_2)
        score = RankingScore(importance)
        v_1 = score_1(p)
        v_2 = score_2(p)
        v = score(p)
        v_expected = finv((1 - weight) * f(v_1) + weight * f(v_2))
        assert math.isclose(v, v_expected, abs_tol=1e-6)


def test_get_weight_for_equivalence():
    successful_trials = 0
    while successful_trials < 10:
        prior_pos = np.random.random()

        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")

        ordering_1 = PerformanceOrderingInducedByScores(RankingScore(importance_1))
        ordering_2 = PerformanceOrderingInducedByScores(RankingScore(importance_2))

        constraint = ConstraintFixedClassPriors(prior_pos)
        interpolator = PerformanceOrderingsInterpolator(
            ordering_1, ordering_2, constraint
        )

        u = UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors(
            prior_pos
        )
        pi = u.drawOneAtRandom()
        pj = u.drawOneAtRandom()
        w = interpolator.getWeightForEquivalence(pi, pj)
        try:
            interpolated_importance = interpolator.getInterpolatedImportance(w)
        except ValueError:
            continue  # noting interesting in this test.
        s = RankingScore(interpolated_importance)
        assert math.isclose(s(pi), s(pj), abs_tol=1e-6)
        successful_trials += 1


def test_optimal_tradeoff():
    for trial in range(10):
        prior_pos = np.random.random()

        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_1 = Importance(itn, ifp, ifn, itp, name="Importance1")
        itn, ifp, ifn, itp = np.random.dirichlet(
            [1.0, 1.0, 1.0, 1.0]
        )  # uniform distribution
        importance_2 = Importance(itn, ifp, ifn, itp, name="Importance2")

        score_1 = RankingScore(importance_1)
        score_2 = RankingScore(importance_2)

        ordering_1 = PerformanceOrderingInducedByScores(score_1)
        ordering_2 = PerformanceOrderingInducedByScores(score_2)

        constraint = ConstraintFixedClassPriors(prior_pos)
        interpolator = PerformanceOrderingsInterpolator(
            ordering_1, ordering_2, constraint
        )

        u = UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors(
            prior_pos
        )
        numPerformances = 1000
        performances = u.drawAtRandom(numPerformances)

        w = interpolator.getKendallOptimalTradeoffWeight(performances)
        score = RankingScore(interpolator.getInterpolatedImportance(w))

        values_1 = [score_1(p) for p in performances]
        values_2 = [score_2(p) for p in performances]
        values = [score(p) for p in performances]

        tau_1 = sp.stats.kendalltau(values_1, values).correlation
        tau_2 = sp.stats.kendalltau(values, values_2).correlation
        assert math.isclose(tau_1, tau_2, abs_tol=1e-3)


def test_orderings_induced_by_transformed_scores():
    prior_pos = 0.3
    constraint = ConstraintFixedClassPriors(prior_pos)
    score_1 = TransformedRankingScore.getCohenKappa(priorPos=prior_pos)
    score_2 = TransformedRankingScore.getYoudenJ(prior_pos)
    interpolator = PerformanceOrderingsInterpolator(
        PerformanceOrderingInducedByScores(score_1),
        PerformanceOrderingInducedByScores(score_2),
        constraint,
    )
    expected = PerformanceOrderingsInterpolator(
        PerformanceOrderingInducedByScores(score_1.rankingScore),
        PerformanceOrderingInducedByScores(score_2.rankingScore),
        constraint,
    )
    for weight in (0.0, 0.4, 1.0):
        _assert_same_performance_ordering(
            interpolator.getInterpolatedPerformanceOrdering(weight),
            expected.getInterpolatedPerformanceOrdering(weight),
        )


def test_orderings_that_cannot_be_interpolated():
    tnr = RankingScore.getTrueNegativeRate()
    tpr = RankingScore.getTruePositiveRate()
    valid = PerformanceOrderingInducedByScores(tpr)
    constraint = ConstraintFixedClassPriors(0.3)
    for scores in ([tnr, tpr], TransformedRankingScore.getFalsePositiveRate()):
        invalid = PerformanceOrderingInducedByScores(scores)
        with pytest.raises(ValueError):
            PerformanceOrderingsInterpolator(valid, invalid, constraint)
        with pytest.raises(ValueError):
            PerformanceOrderingsInterpolator(invalid, valid, constraint)


@pytest.mark.parametrize(
    "score",
    [
        TransformedRankingScore.getCohenKappa(priorPos=0.3),
        RankingScore.getBalancedAccuracy(0.3),
    ],
    ids=["transformed ranking score", "ranking score"],
)
def test_compatibility_of_constraints(score):
    constrained = PerformanceOrderingInducedByScores(score)
    assert score.constraint == ConstraintFixedClassPriors(0.3)
    # No constraint, so always compatible.
    unconstrained = PerformanceOrderingInducedByScores(RankingScore.getAccuracy())

    for orderings in ((constrained, unconstrained), (unconstrained, constrained)):
        PerformanceOrderingsInterpolator(*orderings, ConstraintFixedClassPriors(0.3))
        for constraint in (
            ConstraintFixedClassPriors(0.5),
            ConstraintFixedPredictionRates(0.3),
            None,
        ):
            with pytest.raises(ValueError, match="not compatible"):
                PerformanceOrderingsInterpolator(*orderings, constraint)

    for constraint in (
        ConstraintFixedClassPriors(0.5),
        ConstraintFixedPredictionRates(0.3),
        None,
    ):
        PerformanceOrderingsInterpolator(unconstrained, unconstrained, constraint)
