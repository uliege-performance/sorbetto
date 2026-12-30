# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

"""
Some methods of AbstractParameterization are overridden, in the child classes, for
performance only. These tests check that ParameterizationDefault returns the same
conic (up to equality) as the methods of AbstractParameterization.
"""

import pytest

from sorbetto.geometry import BilinearCurve, Conic, Line
from sorbetto.parameterization import AbstractParameterization, ParameterizationDefault

PROBABILITIES = [0.01, 0.1, 0.3, 0.5, 0.8, 0.99]

# Pairs of importance values, given up to a positive scale factor.
IMPORTANCES = [(1.0, 1.0), (0.3, 0.7), (2.0, 5.0), (0.0, 1.0), (1.0, 0.0)]


def _toConic(curve: Conic | Line) -> Conic:
    # A Line is not a Conic, and is never equal to one. So, lines are converted:
    # a x + b y + c = 0 is the bilinear curve 0 x y + a x + b y + c = 0.
    if isinstance(curve, Line):
        return BilinearCurve(0.0, curve.a, curve.b, curve.c)
    assert isinstance(curve, Conic)
    return curve


def _checkSameConicAsAbstract(method_name: str, *args):
    parameterization = ParameterizationDefault()
    actual = getattr(parameterization, method_name)(*args)
    expected = getattr(AbstractParameterization, method_name)(parameterization, *args)
    assert _toConic(actual) == _toConic(expected), f"{actual} differs from {expected}"


@pytest.mark.parametrize("priorPos", PROBABILITIES)
def test_no_skill_on_equal_footing_for_fixed_class_priors(priorPos):
    _checkSameConicAsAbstract(
        "locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors",
        priorPos,
    )


@pytest.mark.parametrize("ratePos", PROBABILITIES)
def test_no_skill_on_equal_footing_for_fixed_prediction_rates(ratePos):
    _checkSameConicAsAbstract(
        "locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates",
        ratePos,
    )


def test_inverted_with_op_change_predicted_class():
    _checkSameConicAsAbstract("locateOrderingsInvertedWithOpChangePredictedClass")


def test_inverted_with_op_change_groundtruth_class():
    _checkSameConicAsAbstract("locateOrderingsInvertedWithOpChangeGroundtruthClass")


@pytest.mark.parametrize("itn, itp", IMPORTANCES)
def test_relative_importance_satisfying(itn, itp):
    _checkSameConicAsAbstract("locateRelativeImportanceSatisfying", itn, itp)


@pytest.mark.parametrize("ifp, ifn", IMPORTANCES)
def test_relative_importance_unsatisfying(ifp, ifn):
    _checkSameConicAsAbstract("locateRelativeImportanceUnsatisfying", ifp, ifn)
