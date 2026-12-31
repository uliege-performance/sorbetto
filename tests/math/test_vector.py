# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from sorbetto.importance import ConstraintCanonical
from sorbetto.math import Vector
from sorbetto.performance import ConstraintLinearOnTwoClassClassificationPerformance


def test_constructor():
    assert Vector(1.0, -2.0).components == (1.0, -2.0)
    for components in ((), (1,), (1.0, math.nan), (math.inf,), ("1.0",)):
        with pytest.raises(AssertionError):
            Vector(*components)


def test_equality():
    assert Vector(1.0, 2.0) == Vector(1.0, 2.0)
    assert Vector(1.0, 2.0) != Vector(2.0, 4.0)
    assert Vector(1.0, 2.0) != Vector(1.0, 2.0, 0.0)
    assert Vector(1.0, 2.0) != (1.0, 2.0)


def test_is_proportional_to():
    vector = Vector(1.0, -2.0, 1.0)  # the sum is zero
    for k in (1.0, 3.0, -1.0, 1e-9, 1e9):
        assert vector.isProportionalTo(Vector(k, -2.0 * k, k))
        assert Vector(k, -2.0 * k, k).isProportionalTo(vector)
    assert not vector.isProportionalTo(Vector(1.0, -1.0, 0.0))
    assert not vector.isProportionalTo(Vector(1.0, -2.0, 1.001))
    assert vector.isProportionalTo(Vector(1.0, -2.0, 1.001), tol=1e-2)

    zero = Vector(0.0, 0.0, 0.0)
    assert zero.isProportionalTo(zero)
    assert not zero.isProportionalTo(vector)
    assert not vector.isProportionalTo(zero)

    with pytest.raises(AssertionError):
        vector.isProportionalTo(Vector(1.0, -2.0))


def test_constraints_of_different_kinds_are_not_equal():
    """
    A constraint on importances and one on performances are both vectors. But they are not
    equal, even with the same coefficients.
    """
    on_importances = ConstraintCanonical()
    on_performances = ConstraintLinearOnTwoClassClassificationPerformance(
        *on_importances.components
    )
    assert on_importances != on_performances
    assert on_performances != on_importances
