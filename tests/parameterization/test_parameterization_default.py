# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

"""
Some methods of AbstractParameterization are overridden, in the child classes, for
performance only. These tests check that ParameterizationDefault returns the same
conic (up to equality) as the methods of AbstractParameterization.
"""

import numpy as np
import pytest

from sorbetto.geometry import BilinearCurve, Conic, Line
from sorbetto.importance import (
    ConstraintCanonical,
    ConstraintImportanceAdaptedToClassPriors,
    ConstraintLinearHomogeneousOnImportance,
)
from sorbetto.parameterization import (
    AbstractParameterization,
    ParameterizationDefault,
    ParameterizationFocused,
)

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


@pytest.mark.parametrize(
    "constraint",
    [
        ConstraintCanonical(),
        # Equivalent to the canonical constraint, but of another class.
        ConstraintLinearHomogeneousOnImportance(1.0, -1.0, -1.0, 1.0),
        ConstraintImportanceAdaptedToClassPriors(0.2),
    ],
    ids=str,
)
def test_importance_vectorized_is_the_same_as_in_the_parent(constraint):
    parameterization = ParameterizationDefault()
    a, b = np.meshgrid(np.linspace(0.0, 1.0, 21), np.linspace(0.0, 1.0, 11))
    actual = parameterization.getImportanceVectorized(a, b, constraint)
    expected = ParameterizationFocused.getImportanceVectorized(
        parameterization, a, b, constraint
    )
    assert actual.shape == (11, 21, 4)
    assert np.allclose(actual, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("a, b", [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.1), (0.5, 1.1)])
def test_canonical_importance_out_of_bounds(a, b):
    with pytest.raises(AssertionError):
        ParameterizationDefault().getImportance(a, b, ConstraintCanonical())
