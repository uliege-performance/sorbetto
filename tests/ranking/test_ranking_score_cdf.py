# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.math import AbstractFunction
from sorbetto.performance_distribution import (
    DirichletDistributionOfTwoClassClassificationPerformances as Dirichlet,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances as Uniform,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors as FixedPriors,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates as FixedRates,
)
from sorbetto.ranking import RankingScore

DISTRIBUTIONS = [
    Uniform(),
    Dirichlet(0.5, 2.0, 1.0, 3.0),
    FixedPriors(0.3),
    FixedRates(0.2),
]
SCORES = [
    RankingScore.getTrueNegativeRate(),
    RankingScore.getPositivePredictiveValue(),
    RankingScore.getAccuracy(),
    RankingScore.getF(1.0),
    RankingScore(Importance(1.0, 2.0, 5.0, 3.0)),
]


@pytest.mark.parametrize("distribution", DISTRIBUTIONS, ids=str)
@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.name)
def test_comparison_with_random_performances(distribution, score):
    np.random.seed(0)
    n = 20000
    performances = distribution.drawAtRandom(n)
    values = RankingScore._compute(
        importance=score.importance, performance=performances
    ).ravel()
    assert values.size == n
    cdf = score.getCDF(distribution)
    for x in np.linspace(0.0, 1.0, 21).tolist():
        assert abs(cdf(x) - np.mean(values <= x)) < 5.0 * math.sqrt(0.25 / n)


@pytest.mark.parametrize("v", [0.0, 0.2, 0.5, 0.9, 1.0])
def test_known_distributions(v):
    # TNR and TPR are uniform for fixed class priors, NPV and PPV for fixed prediction rates.
    # All of them are also uniform when the performances are uniformly distributed.
    tnr, tpr = RankingScore.getTrueNegativeRate(), RankingScore.getTruePositiveRate()
    npv = RankingScore.getNegativePredictiveValue()
    ppv = RankingScore.getPositivePredictiveValue()
    for score in (tnr, tpr):
        assert math.isclose(score.getCDF(FixedPriors(0.3))(v), v, abs_tol=1e-12)
    for score in (npv, ppv):
        assert math.isclose(score.getCDF(FixedRates(0.3))(v), v, abs_tol=1e-12)
    for score in (tnr, tpr, npv, ppv):
        assert math.isclose(score.getCDF(Uniform())(v), v, abs_tol=1e-12)
    # The accuracy is ptn+ptp. It follows the distribution beta(2,2).
    accuracy = RankingScore.getAccuracy().getCDF(Uniform())
    assert math.isclose(accuracy(v), 3.0 * v**2 - 2.0 * v**3, abs_tol=1e-12)


@pytest.mark.parametrize("distribution", DISTRIBUTIONS, ids=str)
@pytest.mark.parametrize("score", SCORES, ids=lambda s: s.name)
def test_function(distribution, score):
    cdf = score.getCDF(distribution)
    assert isinstance(cdf, RankingScore.CDF)
    assert isinstance(cdf, AbstractFunction)
    assert cdf.rankingScore is score
    assert cdf.distribution is distribution
    assert score.name in cdf.name
    assert distribution.name in cdf.name

    for x in (-math.inf, -1.0, -1e-9):
        assert cdf(x) == 0.0
    for x in (1.0, 2.0, math.inf):
        assert cdf(x) == 1.0
    assert math.isnan(cdf(math.nan))
    assert math.isclose(cdf(1e-15), 0.0, abs_tol=1e-6)
    assert math.isclose(cdf(1.0 - 1e-15), 1.0, abs_tol=1e-6)

    values = [cdf(x) for x in np.linspace(0.0, 1.0, 21).tolist()]
    assert all(a < b for a, b in zip(values[:-1], values[1:]))
    assert cdf.isStrictlyIncreasing(0.0, 1.0)
    assert cdf.isStrictlyIncreasing(0.2, 0.3)
    assert not cdf.isStrictlyIncreasing()
    assert not cdf.isStrictlyIncreasing(-0.1, 0.5)
    assert not cdf.isStrictlyIncreasing(0.5, 1.1)
    assert not cdf.isStrictlyDecreasing(0.0, 1.0)
    assert cdf.isIncreasing()
    assert not cdf.isDecreasing()
    assert not cdf.isDecreasing(0.9, 1.1)
    # The function is constant below 0 and above 1.
    assert cdf.isDecreasing(-1.0, 0.0)
    assert cdf.isDecreasing(1.0, 2.0)
    assert cdf.isConstant(-1.0, 0.0)
    assert not cdf.isConstant()
    assert cdf.isMonotonic()
    assert not cdf.isStrictlyMonotonic()
    assert cdf.isStrictlyMonotonic(0.0, 1.0)
    assert cdf.isContinuous()


def test_scale_of_the_importance_does_not_matter():
    cdf_1 = RankingScore(Importance(1.0, 2.0, 5.0, 3.0)).getCDF(Uniform())
    cdf_2 = RankingScore(Importance(1e-6, 2e-6, 5e-6, 3e-6)).getCDF(Uniform())
    cdf_3 = RankingScore(Importance(1, 2, 5, 3)).getCDF(Uniform())
    for x in np.linspace(0.0, 1.0, 11).tolist():
        assert math.isclose(cdf_1(x), cdf_2(x), abs_tol=1e-12)
        assert math.isclose(cdf_1(x), cdf_3(x), abs_tol=1e-12)


def test_constant_scores():
    # Without any positive, the precision is always 0. Without any negative, it is always 1.
    ppv = RankingScore.getPositivePredictiveValue()
    cdf = ppv.getCDF(FixedPriors(0.0))
    assert [cdf(x) for x in (-0.1, 0.0, 0.5, 1.0)] == [0.0, 1.0, 1.0, 1.0]
    assert not cdf.isContinuous()
    assert cdf.isContinuous(0.0, 1.0)
    assert not cdf.isStrictlyIncreasing(0.0, 1.0)
    assert cdf.isIncreasing()
    assert not cdf.isDecreasing()
    assert cdf.isDecreasing(-1.0, 0.0)
    assert cdf.isDecreasing(0.0, 1.0)
    cdf = ppv.getCDF(FixedPriors(1.0))
    assert [cdf(x) for x in (-0.1, 0.0, 0.5, 1.0)] == [0.0, 0.0, 0.0, 1.0]
    assert not cdf.isContinuous()
    assert cdf.isContinuous(0.0, 1.0)
    assert not cdf.isStrictlyIncreasing(0.0, 1.0)


def test_undefined_score():
    # Without any positive, TPR is undefined for all performances.
    with pytest.raises(ValueError):
        RankingScore.getTruePositiveRate().getCDF(FixedPriors(0.0))
    with pytest.raises(ValueError):
        RankingScore.getPositivePredictiveValue().getCDF(FixedRates(0.0))


def test_score_with_a_constraint():
    score = RankingScore.getBalancedAccuracy(0.3)
    cdf = score.getCDF(FixedPriors(0.3))
    # The mean of two independent variables that are uniform on [0,1].
    assert math.isclose(cdf(0.25), 0.125)
    assert math.isclose(cdf(0.5), 0.5)
    for distribution in (FixedPriors(0.4), Uniform(), FixedRates(0.3)):
        with pytest.raises(ValueError):
            score.getCDF(distribution)

    score = RankingScore.getMacroAveragedPrecision(0.3)
    assert math.isclose(score.getCDF(FixedRates(0.3))(0.5), 0.5)
    for distribution in (FixedRates(0.4), Uniform(), FixedPriors(0.3)):
        with pytest.raises(ValueError):
            score.getCDF(distribution)


def test_wrong_arguments():
    score = RankingScore.getAccuracy()
    with pytest.raises(TypeError):
        score.getCDF("uniform")
    with pytest.raises(TypeError):
        RankingScore.CDF("accuracy", Uniform())
    with pytest.raises(AssertionError):
        score.getCDF(Uniform())(1)
