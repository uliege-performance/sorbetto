# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.geometry import Line
from sorbetto.importance import (
    ConstraintCanonical,
    ConstraintImportanceAdaptedToPredictionRates,
)
from sorbetto.parameterization import (
    ParameterizationAdaptedToPredictionRates,
    ParameterizationDefault,
    ParameterizationFocused,
)
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.ranking import RankingScore

RATES = [0.01, 0.3, 0.5, 0.8]


@pytest.mark.parametrize("ratePos", RATES)
def test_focus(ratePos):
    parameterization = ParameterizationAdaptedToPredictionRates(ratePos)
    assert isinstance(parameterization, ParameterizationFocused)
    focus = parameterization.focus
    rateNeg = 1.0 - ratePos
    values = (focus.itn, focus.ifp, focus.ifn, focus.itp)
    assert values == (ratePos, rateNeg, ratePos, rateNeg)


@pytest.mark.parametrize("ratePos", RATES)
def test_macro_averaged_precision_is_at_the_center(ratePos):
    parameterization = ParameterizationAdaptedToPredictionRates(ratePos)
    score = RankingScore.getMacroAveragedPrecision(ratePos, weightClassPos=0.5)
    assert math.isclose(parameterization.getValueParameter1(score), 0.5)
    assert math.isclose(parameterization.getValueParameter2(score), 0.5)

    npv, ppv = 0.6, 0.9
    rateNeg = 1.0 - ratePos
    performance = TwoClassClassificationPerformance(
        rateNeg * npv, ratePos * (1.0 - ppv), rateNeg * (1.0 - npv), ratePos * ppv
    )
    value = RankingScore(parameterization.focus)(performance)
    assert math.isclose(value, (npv + ppv) / 2.0)


@pytest.mark.parametrize("ratePos", RATES)
def test_no_skill_performances_on_an_equal_footing(ratePos):
    # For the prediction rates to which the parameterization is adapted, the locus is
    # the diagonal of the Tile going from the lower-left to the upper-right corner.
    parameterization = ParameterizationAdaptedToPredictionRates(ratePos)
    locus = parameterization.locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates(
        ratePos
    )
    assert locus == Line(1.0, -1.0, 0.0)


def test_balanced_predictions_give_the_default_parameterization():
    adapted = ParameterizationAdaptedToPredictionRates(0.5)
    default = ParameterizationDefault()
    for x, y in ((0.1, 0.3), (0.5, 0.5), (0.8, 0.2)):
        score = default.getCanonicalRankingScore(x, y)
        assert math.isclose(adapted.getValueParameter1(score), x)
        assert math.isclose(adapted.getValueParameter2(score), y)


@pytest.mark.parametrize("ratePos", [-0.1, 0.0, 1.0, 1.1])
def test_invalid_rates_are_rejected(ratePos):
    with pytest.raises(AssertionError):
        ParameterizationAdaptedToPredictionRates(ratePos)


def test_name():
    parameterization = ParameterizationAdaptedToPredictionRates(0.3)
    assert parameterization.name == "adapted to the prediction rates (0.7, 0.3)"
    parameterization = ParameterizationAdaptedToPredictionRates(0.3, name="my name")
    assert parameterization.name == "my name"


@pytest.mark.parametrize("ratePos", RATES)
@pytest.mark.parametrize(
    "constraint",
    [ConstraintCanonical()]
    + [ConstraintImportanceAdaptedToPredictionRates(p) for p in RATES],
    ids=str,
)
def test_importance_vectorized_is_the_same_as_in_the_parent(ratePos, constraint):
    # This includes the constraints adapted to the same prediction rates, and to other ones.
    parameterization = ParameterizationAdaptedToPredictionRates(ratePos)
    x, y = np.meshgrid(np.linspace(0.0, 1.0, 21), np.linspace(0.0, 1.0, 11))
    actual = parameterization.getImportanceVectorized(x, y, constraint)
    expected = ParameterizationFocused.getImportanceVectorized(
        parameterization, x, y, constraint
    )
    assert actual.shape == (11, 21, 4)
    assert np.allclose(actual, expected, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("x, y", [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.1), (0.5, 1.1)])
def test_adapted_importance_out_of_bounds(x, y):
    parameterization = ParameterizationAdaptedToPredictionRates(0.3)
    with pytest.raises(AssertionError):
        parameterization.getImportance(
            x, y, ConstraintImportanceAdaptedToPredictionRates(0.3)
        )
