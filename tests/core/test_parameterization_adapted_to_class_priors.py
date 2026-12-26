# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from sorbetto.geometry import Line
from sorbetto.parameterization import (
    ParameterizationAdaptedToClassPriors,
    ParameterizationDefault,
    ParameterizationFocused,
)
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.ranking import RankingScore

PRIORS = [0.01, 0.3, 0.5, 0.8]


@pytest.mark.parametrize("priorPos", PRIORS)
def test_focus(priorPos):
    parameterization = ParameterizationAdaptedToClassPriors(priorPos)
    assert isinstance(parameterization, ParameterizationFocused)
    focus = parameterization.focus
    priorNeg = 1.0 - priorPos
    values = (focus.itn, focus.ifp, focus.ifn, focus.itp)
    assert values == (priorPos, priorPos, priorNeg, priorNeg)


@pytest.mark.parametrize("priorPos", PRIORS)
def test_balanced_accuracy_is_at_the_center(priorPos):
    parameterization = ParameterizationAdaptedToClassPriors(priorPos)
    score = RankingScore.getBalancedAccuracy(priorPos)
    assert math.isclose(parameterization.getValueParameter1(score), 0.5)
    assert math.isclose(parameterization.getValueParameter2(score), 0.5)

    tnr, tpr = 0.6, 0.9
    priorNeg = 1.0 - priorPos
    performance = TwoClassClassificationPerformance(
        priorNeg * tnr, priorNeg * (1.0 - tnr), priorPos * (1.0 - tpr), priorPos * tpr
    )
    value = RankingScore(parameterization.focus)(performance)
    assert math.isclose(value, (tnr + tpr) / 2.0)


@pytest.mark.parametrize("priorPos", PRIORS)
def test_no_skill_performances_on_an_equal_footing(priorPos):
    # For the class priors to which the parameterization is adapted, the locus is the
    # diagonal of the Tile going from the upper-left to the lower-right corner.
    parameterization = ParameterizationAdaptedToClassPriors(priorPos)
    locus = parameterization.locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors(
        priorPos
    )
    assert locus == Line(1.0, 1.0, -1.0)


def test_balanced_classes_give_the_default_parameterization():
    adapted = ParameterizationAdaptedToClassPriors(0.5)
    default = ParameterizationDefault()
    for x, y in ((0.1, 0.3), (0.5, 0.5), (0.8, 0.2)):
        score = default.getCanonicalRankingScore(x, y)
        assert math.isclose(adapted.getValueParameter1(score), x)
        assert math.isclose(adapted.getValueParameter2(score), y)


@pytest.mark.parametrize("priorPos", [-0.1, 0.0, 1.0, 1.1])
def test_invalid_priors_are_rejected(priorPos):
    with pytest.raises(AssertionError):
        ParameterizationAdaptedToClassPriors(priorPos)


def test_name():
    parameterization = ParameterizationAdaptedToClassPriors(0.3)
    assert parameterization.name == "adapted to the class priors (0.7, 0.3)"
    parameterization = ParameterizationAdaptedToClassPriors(0.3, name="my name")
    assert parameterization.name == "my name"
