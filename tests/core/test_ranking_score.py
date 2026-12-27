# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from sorbetto.importance import Importance
from sorbetto.performance import (
    ConstraintFixedClassPriors,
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
def test_standardized_predictive_values(factory, formula, caplog):
    performance = TwoClassClassificationPerformance(0.2, 0.1, 0.1, 0.6)

    # With the right priors, the value is right and there is no warning.
    score = factory(performance._prior_pos())
    assert math.isclose(score(performance), formula(performance))
    assert not caplog.records

    # With other priors, the value is wrong, so there must be a warning.
    score = factory(0.3)
    assert score.constraint == ConstraintFixedClassPriors(0.3)
    assert not math.isclose(score(performance), formula(performance), abs_tol=0.1)
    assert "does not satisfy the constraint" in caplog.text
