# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.math import (
    AbstractFunction,
    LinearFractionalTransformation,
    LinearTransformation,
)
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
from sorbetto.performance_operation import OperationPredictedClassChange
from sorbetto.ranking import RankingScore, SkillScore, TransformedRankingScore

TRS = TransformedRankingScore
IMPORTANCE = Importance(1.0, 2.0, 5.0, 3.0)


class _Function(AbstractFunction):
    """A continuous function, strictly monotonic on (0,1) unless the sign is zero."""

    def __init__(self, function, sign):
        AbstractFunction.__init__(self, "function")
        self._function = function
        self._sign = sign

    def __call__(self, x: float) -> float:
        return self._function(x)

    def isIncreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self.isStrictlyIncreasing(low, hi)

    def isDecreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self.isStrictlyDecreasing(low, hi)

    def isStrictlyIncreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self._sign > 0 and low >= 0.0 and hi <= 1.0

    def isStrictlyDecreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self._sign < 0 and low >= 0.0 and hi <= 1.0

    def isContinuous(self, low=-math.inf, hi=math.inf) -> bool:
        return low >= 0.0 and hi <= 1.0


# The scores, the distributions, and the bounds of the values that the scores can take.
CASES = [
    (TRS.getErrorRate(), Uniform(), 0.0, 1.0),
    (TRS.getErrorRate(), Dirichlet(0.5, 2.0, 1.0, 3.0), 0.0, 1.0),
    (TRS.getBennettS(), Uniform(), -1.0, 1.0),
    (TRS.getJaccardDistance(), FixedRates(0.2), 0.0, 1.0),
    (TRS.getYoudenJ(0.3), FixedPriors(0.3), -1.0, 1.0),
    (TRS.getMarkedness(0.2), FixedRates(0.2), -1.0, 1.0),
    (TRS.getCohenKappa(priorPos=0.3), FixedPriors(0.3), None, 1.0),
    (TRS.getPositiveLikelihoodRatio(0.3), FixedPriors(0.3), 0.0, math.inf),
    (TRS.getNegativeLikelihoodRatio(0.3), FixedPriors(0.3), 0.0, math.inf),
    (SkillScore.getAlpha(0.3), FixedPriors(0.3), -1.0, 1.0),
    (SkillScore.getPhi(0.3), FixedPriors(0.3), -1.0, 1.0),
    (SkillScore(IMPORTANCE, 0.4), Uniform(), -1.0, 1.0),
    (TRS(RankingScore(IMPORTANCE), _Function(math.sqrt, 1)), Uniform(), 0.0, 1.0),
    (TRS(RankingScore(IMPORTANCE), _Function(math.log, 1)), Uniform(), -math.inf, 0.0),
    (
        TRS(RankingScore(IMPORTANCE), _Function(lambda x: -x * x, -1)),
        Uniform(),
        -1.0,
        0.0,
    ),
    # A jump at 1 does not matter, as the probability of this value is zero.
    (
        TRS(RankingScore(IMPORTANCE), _Function(lambda x: x if x < 1.0 else 9.0, 1)),
        Uniform(),
        0.0,
        1.0,
    ),
]


@pytest.mark.parametrize("score, distribution, low, hi", CASES)
def test_cdf(score, distribution, low, hi):
    np.random.seed(0)
    n = 5000
    performances = distribution.drawAtRandom(n)
    values = np.array([score(p) for p in performances])
    assert values.size == n and np.all(np.isfinite(values))

    cdf = score.getCDF(distribution)
    assert isinstance(cdf, TRS.CDF)
    assert isinstance(cdf, AbstractFunction)
    assert cdf.transformedRankingScore is score
    assert cdf.distribution is distribution
    assert score.name in cdf.name

    thresholds = np.quantile(values, np.linspace(0.02, 0.98, 21)).tolist()
    probabilities = [cdf(x) for x in thresholds]
    for x, probability in zip(thresholds, probabilities):
        assert abs(probability - np.mean(values <= x)) < 5.0 * math.sqrt(0.25 / n)
    assert all(a < b for a, b in zip(probabilities[:-1], probabilities[1:]))

    assert cdf(-math.inf) == 0.0
    assert cdf(math.inf) == 1.0
    assert math.isnan(cdf(math.nan))
    assert cdf.isStrictlyIncreasing(thresholds[0], thresholds[-1])
    assert not cdf.isStrictlyDecreasing()
    assert cdf.isIncreasing()
    assert not cdf.isDecreasing()
    assert not cdf.isDecreasing(thresholds[0], thresholds[-1])
    assert cdf.isContinuous()
    if low is None:
        return
    assert cdf(low) == 0.0
    assert math.isclose(cdf(hi), 1.0, abs_tol=1e-12)
    low, hi = cdf._min, cdf._max
    assert cdf.isStrictlyIncreasing(low, hi)
    if math.isfinite(low):
        assert not cdf.isStrictlyIncreasing(low - 0.1, hi)
        assert cdf.isDecreasing(low - 0.1, low)
    if math.isfinite(hi):
        assert not cdf.isStrictlyIncreasing(low, hi + 0.1)
        assert cdf.isDecreasing(hi, hi + 0.1)


@pytest.mark.parametrize("x", [-0.5, 0.0, 0.1, 0.35, 0.8, 1.0, 1.5])
def test_known_distributions(x):
    clipped = min(max(x, 0.0), 1.0)
    # The rates are uniform.
    for score in (TRS.getFalsePositiveRate(), TRS.getFalseNegativeRate()):
        assert math.isclose(score.getCDF(FixedPriors(0.3))(x), clipped, abs_tol=1e-12)
        assert math.isclose(score.getCDF(Uniform())(x), clipped, abs_tol=1e-12)
    # Youden's J is the sum of two uniform variables, minus 1.
    j = 2.0 * clipped - 1.0
    expected = 0.5 * (1.0 + j) ** 2 if j < 0.0 else 1.0 - 0.5 * (1.0 - j) ** 2
    cdf = TRS.getYoudenJ(0.3).getCDF(FixedPriors(0.3))
    assert math.isclose(cdf(j), expected, abs_tol=1e-12)
    # The skill score beta takes the same values.
    cdf = SkillScore.getBeta(0.3).getCDF(FixedPriors(0.3))
    assert math.isclose(cdf(j), expected, abs_tol=1e-12)
    # The ratio of two independent uniform variables.
    if x > 0.0:
        cdf = TRS.getPositiveLikelihoodRatio(0.3).getCDF(FixedPriors(0.3))
        expected = 0.5 * x if x <= 1.0 else 1.0 - 0.5 / x
        assert math.isclose(cdf(x), expected, abs_tol=1e-12)


def test_identity():
    score = RankingScore(IMPORTANCE)
    cdf_1 = score.getCDF(Uniform())
    cdf_2 = TRS(score, LinearTransformation(1.0, 0.0)).getCDF(Uniform())
    for x in np.linspace(-0.1, 1.1, 25).tolist():
        assert math.isclose(cdf_1(x), cdf_2(x), abs_tol=1e-12)


def _checkStep(cdf, value):
    assert cdf(value - 1e-6) == 0.0
    assert cdf(value) == 1.0
    assert cdf(value + 1e-6) == 1.0
    assert not cdf.isStrictlyIncreasing()
    assert not cdf.isContinuous()
    assert cdf.isContinuous(value, value + 1.0)
    assert cdf.isIncreasing()
    assert not cdf.isDecreasing()
    assert cdf.isDecreasing(value, value + 1.0)
    assert cdf.isDecreasing(value - 1.0, value)


def test_constant_scores():
    # The transformation is constant.
    score = RankingScore(IMPORTANCE)
    _checkStep(TRS(score, LinearTransformation(0.0, 0.7)).getCDF(Uniform()), 0.7)
    # It is undefined at 0.5.
    function = LinearFractionalTransformation(2.0, -1.0, 4.0, -2.0)
    _checkStep(TRS(score, function).getCDF(Uniform()), 0.5)
    # The reference value of the skill is 1 for TNR. The skill is thus always -1.
    skill = SkillScore(
        RankingScore.getTrueNegativeRate().importance,
        SkillScore.getAlpha(0.3).constraint,
    )
    _checkStep(skill.getCDF(FixedPriors(0.3)), -1.0)
    # The ranking score is constant: without any positive, all positive predictions are false.
    fdr = TRS.getFalseDiscoveryRate()
    _checkStep(fdr.getCDF(FixedPriors(0.0)), 1.0)
    _checkStep(fdr.getCDF(FixedPriors(1.0)), 0.0)


def test_undefined_scores():
    with pytest.raises(ValueError):
        TRS.getFalseNegativeRate().getCDF(FixedPriors(0.0))
    # PPV is always 0, and the logarithm is undefined there.
    score = TRS(RankingScore.getPositivePredictiveValue(), _Function(math.log, 1))
    with pytest.raises(ValueError):
        score.getCDF(FixedPriors(0.0))


def test_constraint():
    # The constraint is the one of the transformed score, not of the ranking score.
    score = SkillScore.getAlpha(0.3)
    assert score.rankingScore.constraint is None
    for distribution in (FixedPriors(0.4), Uniform(), FixedRates(0.3)):
        with pytest.raises(ValueError):
            score.getCDF(distribution)


def test_unsupported_transformations():
    score = RankingScore(IMPORTANCE)
    for function in (
        _Function(lambda x: (x - 0.5) ** 2, 0),
        LinearFractionalTransformation(0.0, 1.0, 1.0, -0.5),  # pole inside (0,1)
    ):
        with pytest.raises(NotImplementedError):
            TRS(score, function).getCDF(Uniform())


def test_after_an_operation():
    # After changing the predicted class, the accuracy becomes the error rate.
    score = RankingScore.getAccuracy().composeWithOperation(
        OperationPredictedClassChange()
    )
    assert isinstance(score, TRS)
    cdf_1 = score.getCDF(Uniform())
    cdf_2 = TRS.getErrorRate().getCDF(Uniform())
    for x in np.linspace(0.0, 1.0, 11).tolist():
        assert math.isclose(cdf_1(x), cdf_2(x), abs_tol=1e-12)


def test_wrong_arguments():
    score = TRS.getErrorRate()
    with pytest.raises(TypeError):
        score.getCDF("uniform")
    with pytest.raises(TypeError):
        TRS.CDF(RankingScore.getAccuracy(), Uniform())
    with pytest.raises(AssertionError):
        score.getCDF(Uniform())(1)
