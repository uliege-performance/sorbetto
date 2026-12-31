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
from sorbetto.parameterization import ParameterizationDefault
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    ConstraintLinearOnTwoClassClassificationPerformance,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
)
from sorbetto.performance_operation import (
    LinearOperationOnTwoClassClassificationPerformances,
    OperationClassesSwap,
    OperationClassPriorsShift,
    OperationFilter,
    OperationGroundtruthAndPredictedClassesSwap,
    OperationGroundtruthClassChange,
    OperationNoSkillCohen,
    OperationPredictedClassChange,
    OperationPredictionRatesShift,
)
from sorbetto.ranking import RankingScore, TransformedRankingScore
from sorbetto.ranking._composition_with_operation import (
    composeWithLinearTransformation,
)

FixedPriors = UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors
FixedRates = (
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates
)


class _Exponential(AbstractFunction):
    def __init__(self):
        AbstractFunction.__init__(self, "exponential")

    def __call__(self, x: float) -> float:
        return math.exp(x)

    def isIncreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return True

    def isDecreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return False

    def isStrictlyIncreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return True

    def isStrictlyDecreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return False

    def isContinuous(self, low=-math.inf, hi=math.inf) -> bool:
        return True


def _getRandomFlip(probability: float):
    """Flips the predicted class at random."""
    matrix = (1 - probability) * np.eye(4)
    matrix += probability * OperationPredictedClassChange().transition_matrix
    return LinearOperationOnTwoClassClassificationPerformances(matrix)


def _check(score, operation, performances, **kwargs):
    composition = score.composeWithOperation(operation, **kwargs)
    for performance in performances:
        expected = score(operation(performance))
        assert np.isclose(composition(performance), expected, rtol=1e-8, atol=1e-10)
    return composition


def _draw(n=30):
    return UniformDistributionOfTwoClassClassificationPerformances().drawAtRandom(n)


IMPORTANCE = Importance(0.7, 0.2, 1.1, 0.4)
RANKING_SCORES = {
    "accuracy": RankingScore.getAccuracy(),
    "TNR": RankingScore.getTrueNegativeRate(),
    "PPV": RankingScore.getPositivePredictiveValue(),
    "F2": RankingScore.getF(2.0),
    "any": RankingScore(IMPORTANCE),
    "tiny": RankingScore(Importance(7e-9, 2e-9, 11e-9, 4e-9)),
}
# The operations, and whether the ordering is inverted.
OPERATIONS = {
    "predicted class change": (OperationPredictedClassChange(), True),
    "ground-truth class change": (OperationGroundtruthClassChange(), True),
    "Y <-> Yhat": (OperationGroundtruthAndPredictedClassesSwap(), False),
    "c- <-> c+": (OperationClassesSwap(), False),
    "filter": (OperationFilter(Importance(0.3, 2.0, 0.1, 0.9)), False),
    "tiny filter": (OperationFilter(Importance(3e-9, 2e-8, 1e-9, 9e-9)), False),
    "priors shift": (OperationClassPriorsShift(0.3, 0.6, strict=False), False),
    "rates shift": (OperationPredictionRatesShift(0.3, 0.6, strict=False), False),
}


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("score", RANKING_SCORES)
def test_values(score, operation):
    score = RANKING_SCORES[score]
    operation, inverted = OPERATIONS[operation]
    composition = _check(score, operation, _draw())
    assert composition.constraint is None
    assert composition.name == f"{score.name} after {operation.name}"
    if inverted:
        assert isinstance(composition, TransformedRankingScore)
        assert composition.inducesInversePerformanceOrdering()
        assert composition.transformation == LinearTransformation(-1.0, 1.0)
    else:
        assert isinstance(composition, RankingScore)


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize(
    "transformation",
    [
        LinearTransformation(-2.0, 0.5),
        LinearFractionalTransformation(1.0, 2.0, 3.0, 4.0),
        _Exponential(),
    ],
    ids=["linear", "linear fractional", "exponential"],
)
def test_transformed_ranking_score(transformation, operation):
    operation, inverted = OPERATIONS[operation]
    score = TransformedRankingScore(RankingScore(IMPORTANCE), transformation)
    composition = _check(score, operation, _draw(), name="my name")
    assert isinstance(composition, TransformedRankingScore)
    assert composition.name == "my name"
    same = score.inducesSamePerformanceOrdering()
    inverse = score.inducesInversePerformanceOrdering()
    assert same != inverse
    assert composition.inducesSamePerformanceOrdering() == (same != inverted)
    assert composition.inducesInversePerformanceOrdering() == (inverse != inverted)
    assert composition.transformation.isContinuous(0.0, 1.0)


def test_positions_on_the_tile():
    # Table 1 of :cite:t:`Pierard2024TheTile-arxiv`, read from right to left: the ordering
    # induced by the composition is the one that is moved to (a,b).
    parameterization = ParameterizationDefault()
    a, b = 0.2, 0.7

    def f(x):  # See Lemma 5.
        neg, pos = 0.4 / 0.7, 0.6 / 0.3
        return x * pos / ((1 - x) * neg + x * pos)

    for operation, expected in (
        (OperationPredictedClassChange(), (b, a)),
        (OperationGroundtruthClassChange(), (1 - b, 1 - a)),
        (OperationGroundtruthAndPredictedClassesSwap(), (a, 1 - b)),
        (OperationClassesSwap(), (1 - a, 1 - b)),
        (OperationClassPriorsShift(0.3, 0.6), (f(a), f(b))),
    ):
        score = parameterization.getCanonicalRankingScore(a, b)
        result = score.composeWithOperation(operation)
        if isinstance(result, TransformedRankingScore):
            result = result.rankingScore
        point = parameterization.locateRankingScore(result)
        assert np.allclose((point.x, point.y), expected)


def test_random_flip():
    # With the accuracy, the result is a linear transformation of the accuracy.
    accuracy = RankingScore.getAccuracy()
    composition = _check(accuracy, _getRandomFlip(0.1), _draw())
    assert isinstance(composition, TransformedRankingScore)
    assert composition.rankingScore == accuracy
    assert composition.transformation == LinearTransformation(0.8, 0.1)
    assert composition.inducesSamePerformanceOrdering()
    # When the predictions become random, the result is constant.
    composition = _check(accuracy, _getRandomFlip(0.5), _draw())
    assert not composition.inducesSamePerformanceOrdering()
    assert not composition.inducesInversePerformanceOrdering()
    score = TransformedRankingScore(accuracy, _Exponential())
    composition = _check(score, _getRandomFlip(0.5), _draw())
    assert not composition.inducesSamePerformanceOrdering()
    assert composition.transformation.isContinuous()
    # With PPV, there is no solution.
    with pytest.raises(ValueError, match="not a transformation"):
        RankingScore.getPositivePredictiveValue().composeWithOperation(
            _getRandomFlip(0.1)
        )


def test_strict_shifts():
    f1 = RankingScore.getF(1.0)
    composition = _check(
        f1, OperationClassPriorsShift(0.3, 0.6), FixedPriors(0.3).drawAtRandom(30)
    )
    assert composition.constraint == ConstraintFixedClassPriors(0.3)
    with pytest.raises(ValueError, match="built for a prior"):
        composition(TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4))
    composition = _check(
        f1, OperationPredictionRatesShift(0.3, 0.6), FixedRates(0.3).drawAtRandom(30)
    )
    assert composition.constraint == ConstraintFixedPredictionRates(0.3)


def test_constraint_of_the_score():
    priors = FixedPriors(0.3).drawAtRandom(30)
    balanced_accuracy = RankingScore.getBalancedAccuracy

    # The operation does not change the priors, or exchanges them, or shifts them.
    for operation, prior in (
        (OperationPredictedClassChange(), 0.3),
        (OperationClassesSwap(), 0.7),
        (OperationGroundtruthClassChange(), 0.7),
        (OperationClassPriorsShift(0.3, 0.6), 0.6),
        (OperationClassPriorsShift(0.3, 0.6, strict=False), 0.6),
    ):
        for score in (
            balanced_accuracy(prior),
            TransformedRankingScore.getCohenKappa(priorPos=prior),
            TransformedRankingScore.getPositiveLikelihoodRatio(prior),
        ):
            composition = _check(score, operation, priors)
            assert isinstance(composition.constraint, ConstraintFixedClassPriors)
            assert composition.constraint == ConstraintFixedClassPriors(0.3)

    # Fixed priors after the swap are fixed prediction rates before it.
    composition = _check(
        balanced_accuracy(0.3),
        OperationGroundtruthAndPredictedClassesSwap(),
        FixedRates(0.3).drawAtRandom(30),
    )
    assert isinstance(composition.constraint, ConstraintFixedPredictionRates)
    assert composition == RankingScore.getMacroAveragedPrecision(0.3)

    # The priors after the operation cannot be the ones of the score.
    with pytest.raises(ValueError, match="only to performances"):
        balanced_accuracy(0.4).composeWithOperation(OperationClassPriorsShift(0.3, 0.6))


def test_linear_constraint():
    operation = OperationFilter(Importance(1.0, 2.0, 3.0, 4.0))
    composition = RankingScore.getBalancedAccuracy(0.6).composeWithOperation(operation)
    assert isinstance(
        composition.constraint, ConstraintLinearOnTwoClassClassificationPerformance
    )
    inverse = operation.getInverse()
    for performance in FixedPriors(0.6).drawAtRandom(30):
        expected = RankingScore.getBalancedAccuracy(0.6)(performance)
        assert np.isclose(composition(inverse(performance)), expected)


def test_constraint_that_is_always_or_never_satisfied():
    # All inputs become positive or negative at random.
    matrix = np.zeros((4, 4))
    matrix[[0, 3], :] = [[0.75], [0.25]]
    matrix[:, 1] = [0.0, 0.75, 0.25, 0.0]
    matrix[:, 2] = [0.0, 0.75, 0.25, 0.0]
    operation = LinearOperationOnTwoClassClassificationPerformances(matrix)
    composition = _check(RankingScore.getBalancedAccuracy(0.25), operation, _draw())
    assert composition.constraint is None
    with pytest.raises(ValueError, match="No performance"):
        RankingScore.getBalancedAccuracy(0.5).composeWithOperation(operation)


def test_other_constraints():
    # The score has a constraint on the rates, and the operation has one on the priors.
    operation = OperationClassPriorsShift(0.5, 0.6)
    score = RankingScore(IMPORTANCE, ConstraintFixedPredictionRates(0.44))
    composition = score.composeWithOperation(operation)
    # After the shift: FPR=0.2 and TPR=0.6, so the prediction rate is 0.4*0.2 + 0.6*0.6.
    performance = TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3)
    assert np.isclose(composition(performance), score(operation(performance)))
    for bad in ((0.3, 0.2, 0.2, 0.3), (0.5, 0.1, 0.1, 0.3)):
        with pytest.raises(ValueError, match="does not satisfy"):
            composition(TwoClassClassificationPerformance(*bad))

    # Any callable.
    score = RankingScore(IMPORTANCE, lambda performance: performance.ptp > 0.3)
    composition = score.composeWithOperation(OperationClassesSwap())
    composition(TwoClassClassificationPerformance(0.4, 0.2, 0.2, 0.2))
    with pytest.raises(ValueError, match="does not satisfy"):
        composition(TwoClassClassificationPerformance(0.2, 0.2, 0.2, 0.4))


def test_undefined():
    # The operation is undefined for this performance.
    operation = OperationFilter(Importance(1.0, 1.0, 0.0, 0.0))
    accuracy = RankingScore.getAccuracy()
    composition = _check(accuracy, operation, _draw())
    assert composition == RankingScore.getTrueNegativeRate()
    assert math.isnan(
        composition(TwoClassClassificationPerformance(0.0, 0.0, 0.5, 0.5))
    )


def test_bad_arguments():
    for score in (
        RankingScore.getTruePositiveRate(),
        TransformedRankingScore.getFalseNegativeRate(),
    ):
        with pytest.raises(TypeError):
            score.composeWithOperation("operation")  # type: ignore
        with pytest.raises(NotImplementedError):
            score.composeWithOperation(OperationNoSkillCohen())
        # The result would be either constant or undefined.
        with pytest.raises(ValueError, match="same value"):
            score.composeWithOperation(OperationFilter(Importance(1.0, 1.0, 1.0, 0.0)))


@pytest.mark.parametrize("m", [-2.0, 0.0, 3.0])
def test_monotonicity_of_function_of_linear_transformation(m):
    f = composeWithLinearTransformation(_Exponential(), LinearTransformation(m, 1.0))
    for low, hi in ((-math.inf, math.inf), (0.0, 1.0)):
        assert f.isIncreasing(low, hi) == (m >= 0.0)
        assert f.isDecreasing(low, hi) == (m <= 0.0)
        assert f.isStrictlyIncreasing(low, hi) == (m > 0.0)
        assert f.isStrictlyDecreasing(low, hi) == (m < 0.0)
