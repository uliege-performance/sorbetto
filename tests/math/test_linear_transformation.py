# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.math import AbstractFunction, LinearTransformation


def test_call():
    f = LinearTransformation(2.0, -1.0)
    assert (f.m, f.p) == (2.0, -1.0)
    assert f(0.75) == 0.5
    assert math.isnan(f(math.nan))
    assert np.array_equal(f(np.array([0.0, 0.5, 1.0])), [-1.0, 0.0, 1.0])


def test_inverse():
    f = LinearTransformation(-4.0, 3.0)
    inverse = f.getInverse()
    for x in (-2.0, 0.0, 0.3):
        assert math.isclose(inverse(f(x)), x, abs_tol=1e-12)
        assert math.isclose(f(inverse(x)), x, abs_tol=1e-12)
    with pytest.raises(RuntimeError):
        LinearTransformation(0.0, 3.0).getInverse()


def test_equality():
    f = LinearTransformation(2.0, -1.0)
    assert f == LinearTransformation(2.0, -1.0)
    assert f != LinearTransformation(2.0, 1.0)
    # Contrary to linear fractional transformations, proportionality is not enough.
    assert f != LinearTransformation(4.0, -2.0)
    assert f != (2.0, -1.0)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_tolerance_of_equality(scale):
    f = LinearTransformation(0.3 * scale, 0.0)
    assert f == LinearTransformation((0.1 + 0.2) * scale, 1e-16 * scale)
    assert f != LinearTransformation(0.300001 * scale, 0.0)
    assert f != LinearTransformation(0.3 * scale, 1e-6 * scale)
    assert LinearTransformation(0.0, 0.0) == LinearTransformation(0.0, -0.0)


def test_bad_arguments():
    for m, p in ((1, 0.0), (1.0, 0), ("1", 0.0)):
        with pytest.raises(TypeError):
            LinearTransformation(m, p)  # type: ignore
    for m, p in ((math.nan, 0.0), (1.0, math.inf)):
        with pytest.raises(ValueError):
            LinearTransformation(m, p)


def test_monotonicity():
    for low, hi in ((-math.inf, math.inf), (-2.0, 1.0), (3.0, math.inf)):
        increasing = LinearTransformation(1e-12, 5.0)
        assert increasing.isStrictlyIncreasing(low, hi)
        assert not increasing.isStrictlyDecreasing(low, hi)
        assert increasing.isIncreasing(low, hi)
        assert not increasing.isDecreasing(low, hi)
        decreasing = LinearTransformation(-2.0, 5.0)
        assert not decreasing.isStrictlyIncreasing(low, hi)
        assert decreasing.isStrictlyDecreasing(low, hi)
        assert not decreasing.isIncreasing(low, hi)
        assert decreasing.isDecreasing(low, hi)
        constant = LinearTransformation(0.0, 5.0)
        assert not constant.isStrictlyIncreasing(low, hi)
        assert not constant.isStrictlyDecreasing(low, hi)
        assert constant.isIncreasing(low, hi)
        assert constant.isDecreasing(low, hi)
        assert constant.isConstant(low, hi)
        assert constant.isMonotonic(low, hi)
        assert not constant.isStrictlyMonotonic(low, hi)
        for f in (increasing, decreasing):
            assert f.isMonotonic(low, hi)
            assert f.isStrictlyMonotonic(low, hi)
        assert not increasing.isConstant(low, hi)
        assert not decreasing.isConstant(low, hi)
    for method in (
        constant.isIncreasing,
        constant.isDecreasing,
        constant.isConstant,
        constant.isMonotonic,
        constant.isStrictlyMonotonic,
    ):
        with pytest.raises(ValueError):
            method(1.0, 1.0)


def test_continuity():
    for m in (-2.0, 0.0, 1e-12):
        f = LinearTransformation(m, 5.0)
        assert f.isContinuous()
        assert f.isContinuous(-2.0, 1.0)
        with pytest.raises(ValueError):
            f.isContinuous(1.0, 1.0)


def test_abstract_function():
    f = LinearTransformation(2.0, -1.0)
    assert isinstance(f, AbstractFunction)
    assert f.name == "linear transformation"
    assert LinearTransformation(2.0, -1.0, name="my name").name == "my name"
    # The name is ignored when testing the equality.
    assert f == LinearTransformation(2.0, -1.0, name="my name")
