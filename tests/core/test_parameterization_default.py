# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

"""
ParameterizationDefault overrides some methods of AbstractParameterization for
performance only. These tests check that the overriding methods return the same
conic (up to equality) as the methods of the parent class.
"""

import pytest

from sorbetto.geometry import BilinearCurve, Conic, Line
from sorbetto.parameterization import ParameterizationDefault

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


def _checkSameConicAsParent(method_name: str, *args):
    assert method_name in vars(ParameterizationDefault), "the method is not overridden"
    parameterization = ParameterizationDefault()
    parent = super(ParameterizationDefault, parameterization)
    actual = getattr(parameterization, method_name)(*args)
    expected = getattr(parent, method_name)(*args)
    assert _toConic(actual) == _toConic(expected), f"{actual} differs from {expected}"


@pytest.mark.parametrize("priorPos", PROBABILITIES)
def test_no_skill_on_equal_footing_for_fixed_class_priors(priorPos):
    _checkSameConicAsParent(
        "locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors",
        priorPos,
    )


@pytest.mark.parametrize("ratePos", PROBABILITIES)
def test_no_skill_on_equal_footing_for_fixed_prediction_rates(ratePos):
    _checkSameConicAsParent(
        "locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates",
        ratePos,
    )


def test_inverted_with_op_change_predicted_class():
    _checkSameConicAsParent("locateOrderingsInvertedWithOpChangePredictedClass")


def test_inverted_with_op_change_groundtruth_class():
    _checkSameConicAsParent("locateOrderingsInvertedWithOpChangeGroundtruthClass")


@pytest.mark.parametrize("itn, itp", IMPORTANCES)
def test_relative_importance_satisfying(itn, itp):
    _checkSameConicAsParent("locateRelativeImportanceSatisfying", itn, itp)


@pytest.mark.parametrize("ifp, ifn", IMPORTANCES)
def test_relative_importance_unsatisfying(ifp, ifn):
    _checkSameConicAsParent("locateRelativeImportanceUnsatisfying", ifp, ifn)
