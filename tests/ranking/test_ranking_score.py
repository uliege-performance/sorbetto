# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import inspect
import math

import pytest

from sorbetto.importance import Importance
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.ranking import RankingScore


def test_equality():
    importance_a = Importance(1.0, 2.0, 3.0, 4.0)
    importance_b = Importance(2, 4, 6, 8)
    importance_c = Importance(1.0, 2.0, 3.0, 5.0)
    score_a = RankingScore(importance_a)
    score_b = RankingScore(importance_b)
    score_c = RankingScore(importance_c)

    assert score_a == score_b
    assert not (score_a == score_c)


def test_SkewInsensitiveVersionOfF1():
    def _classical_formula(performance):
        assert isinstance(performance, TwoClassClassificationPerformance)
        tpr = performance._tpr()
        fpr = performance._fpr()
        # Formula given in cite:t:`Flach2003TheGeometry`, at the top-right of the fifth page.
        return 2 * tpr / (tpr + fpr + 1)

    distri = UniformDistributionOfTwoClassClassificationPerformances()
    performances = distri.sampleOnRegularGrid(grid_size=6)
    for performance in performances:
        priorPos = performance._prior_pos()
        score_1 = _classical_formula
        # FIXME adapt this test when we decide what to do with zero priors
        if priorPos == 0.0 or priorPos == 1.0:
            continue
        score_2 = RankingScore.getSkewInsensitiveVersionOfF1(priorPos)
        value_1 = score_1(performance)
        value_2 = score_2(performance)
        assert math.isclose(value_1, value_2, abs_tol=1e-8)


def _snpv(performance: TwoClassClassificationPerformance) -> float:
    tnr, fnr = performance._tnr(), performance._fnr()
    return tnr / (tnr + fnr)


def _sppv(performance: TwoClassClassificationPerformance) -> float:
    tpr, fpr = performance._tpr(), performance._fpr()
    return tpr / (tpr + fpr)


@pytest.mark.parametrize(
    "factory, formula",
    [
        (RankingScore.getStandardizedNegativePredictiveValue, _snpv),
        (RankingScore.getStandardizedPositivePredictiveValue, _sppv),
    ],
)
def test_standardized_predictive_values(factory, formula):
    performance = TwoClassClassificationPerformance(0.2, 0.1, 0.1, 0.6)

    # With the right priors, the value is right.
    score = factory(performance._prior_pos())
    assert math.isclose(score(performance), formula(performance))

    # With other priors, the value would be wrong.
    score = factory(0.3)
    assert score.constraint == ConstraintFixedClassPriors(0.3)
    with pytest.raises(ValueError):
        score(performance)


def test_constraint_not_satisfied():
    performance = TwoClassClassificationPerformance(0.25, 0.25, 0.0, 0.5, "my perf")

    score = RankingScore.getBalancedAccuracy(0.25)
    with pytest.raises(ValueError, match=r"equal to 0\.25, .*'my perf'.*priorPos=0\.5"):
        score(performance)

    score = RankingScore.getMacroAveragedPrecision(0.25)
    with pytest.raises(ValueError, match=r"equal to 0\.25, .*'my perf'.*ratePos=0\.75"):
        score(performance)

    # The constraint can be any callable.
    importance = Importance(1.0, 1.0, 1.0, 1.0)
    score = RankingScore(importance, constraint=lambda p: p.pfn > 0.0, name="my score")
    with pytest.raises(ValueError, match="'my score'.*does not satisfy the constraint"):
        score(performance)


def _getFactoriesWithArgument(argument: str) -> list[str]:
    return [
        name
        for name, method in inspect.getmembers(RankingScore, inspect.isfunction)
        if name.startswith("get")
        and isinstance(inspect.getattr_static(RankingScore, name), staticmethod)
        and argument in inspect.signature(method).parameters
    ]


# The scores that depend on the class priors or on the prediction rates, computed
# directly from their definitions, with a weight of 0.2 for the positive class.
_FORMULAS = {
    "getStandardizedNegativePredictiveValue": _snpv,
    "getStandardizedPositivePredictiveValue": _sppv,
    "getSkewInsensitiveVersionOfF1": lambda p: 2 * p._tpr() / (p._tpr() + p._fpr() + 1),
    "getMacroAveragedRecall": lambda p: 0.8 * p._tnr() + 0.2 * p._tpr(),
    "getWeightedAccuracy": lambda p: 0.8 * p._tnr() + 0.2 * p._tpr(),
    "getBalancedAccuracy": lambda p: 0.5 * p._tnr() + 0.5 * p._tpr(),
    "getMacroAveragedPrecision": lambda p: (
        0.8 * p.ptn / (p.ptn + p.pfn) + 0.2 * p.ptp / (p.pfp + p.ptp)
    ),
}


@pytest.mark.parametrize(
    "argument, constraint_class, name",
    [
        (argument, constraint_class, name)
        for argument, constraint_class in (
            ("priorPos", ConstraintFixedClassPriors),
            ("ratePos", ConstraintFixedPredictionRates),
        )
        for name in _getFactoriesWithArgument(argument)
    ],
)
def test_constraint_of_scores_with_prior_or_rate(argument, constraint_class, name):
    # The class prior (0.6) and the prediction rate (0.7) are different on purpose.
    performance = TwoClassClassificationPerformance(0.2, 0.2, 0.1, 0.5)
    value = {
        "priorPos": performance._prior_pos(),
        "ratePos": performance._rate_pos(),
    }[argument]

    factory = getattr(RankingScore, name)
    arguments = {argument: value}
    if "weightClassPos" in inspect.signature(factory).parameters:
        arguments["weightClassPos"] = 0.2
    score = factory(**arguments)

    assert type(score.constraint) is constraint_class
    assert score.constraint == constraint_class(value)
    assert math.isclose(score(performance), _FORMULAS[name](performance))
