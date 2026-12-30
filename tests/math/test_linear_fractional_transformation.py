# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.math import AbstractFunction, LinearFractionalTransformation


def test_abstract_function():
    f = LinearFractionalTransformation(1.0, 2.0, 3.0, 4.0)
    assert isinstance(f, AbstractFunction)
    assert f.name == "linear fractional transformation"
    g = LinearFractionalTransformation(1.0, 2.0, 3.0, 4.0, name="my name")
    assert g.name == "my name"
    assert f == g


def test_monotonicity_with_pole():
    # f(x) = -1 / (x-2) is increasing on both sides of its pole, x = 2.
    f = LinearFractionalTransformation(0.0, -1.0, 1.0, -2.0)
    # The parameters are defined up to a scale factor, that can be negative.
    g = LinearFractionalTransformation(0.0, 1.0, -1.0, 2.0)
    # h = -f is decreasing on both sides.
    h = LinearFractionalTransformation(0.0, 1.0, 1.0, -2.0)
    for low, hi, expected in (
        (-math.inf, math.inf, False),
        (1.0, 3.0, False),
        (-math.inf, 2.0, True),
        (2.0, math.inf, True),
        (2.0, 3.0, True),
        (-1.0, 1.0, True),
    ):
        assert f.isStrictlyIncreasing(low, hi) == expected
        assert g.isStrictlyIncreasing(low, hi) == expected
        assert h.isStrictlyDecreasing(low, hi) == expected
        assert not f.isStrictlyDecreasing(low, hi)
        assert not g.isStrictlyDecreasing(low, hi)
        assert not h.isStrictlyIncreasing(low, hi)
        assert f.isIncreasing(low, hi) == expected
        assert not f.isDecreasing(low, hi)
        assert h.isDecreasing(low, hi) == expected
        assert not h.isIncreasing(low, hi)
        # On an interval that contains the pole, it is neither monotonic nor constant.
        assert not f.isConstant(low, hi)
        for function in (f, g, h):
            assert function.isMonotonic(low, hi) == expected
            assert function.isStrictlyMonotonic(low, hi) == expected


def test_monotonicity_without_pole():
    # f(x) = (2 x + 1) / (-4) is decreasing everywhere.
    f = LinearFractionalTransformation(2.0, 1.0, 0.0, -4.0)
    assert f.isStrictlyDecreasing()
    assert not f.isStrictlyIncreasing()
    # A small slope is not a zero slope.
    assert LinearFractionalTransformation(1e-12, 0.0, 0.0, 1.0).isStrictlyIncreasing()


def test_monotonicity_of_constant():
    # With rounding errors: 0.1 * 0.9 is not exactly equal to 0.3 * 0.3.
    for a, b, c, d in (
        (0.1, 0.3, 0.3, 0.9),
        (0.0, 1.0, 0.0, 1.0),
        (1.0, 1.0, 0.0, 0.0),
    ):
        f = LinearFractionalTransformation(a, b, c, d)
        assert not f.isStrictlyIncreasing()
        assert not f.isStrictlyDecreasing()
        assert f.isIncreasing()
        assert f.isDecreasing()
        assert f.isConstant()
        assert f.isMonotonic()
        assert not f.isStrictlyMonotonic()


def test_monotonicity_on_random_functions():
    rng = np.random.default_rng(0)
    results = set()
    for _ in range(300):
        f = LinearFractionalTransformation(*rng.uniform(-1.0, 1.0, 4).tolist())
        low, hi = np.sort(rng.uniform(-3.0, 3.0, 2)).tolist()
        differences = np.diff([f(x) for x in np.linspace(low, hi, 1002)[1:-1].tolist()])
        increasing = f.isStrictlyIncreasing(low, hi)
        decreasing = f.isStrictlyDecreasing(low, hi)
        assert increasing == bool(np.all(differences > 0))
        assert decreasing == bool(np.all(differences < 0))
        assert f.isIncreasing(low, hi) == bool(np.all(differences >= 0))
        assert f.isDecreasing(low, hi) == bool(np.all(differences <= 0))
        results.add((increasing, decreasing))
    # All the cases have been tested.
    assert results == {(True, False), (False, True), (False, False)}


def test_pole():
    LFT = LinearFractionalTransformation
    f = LFT(1.0, 0.0, 2.0, -3.0)
    assert f.getPole() == 1.5
    with pytest.raises(ZeroDivisionError):
        f(1.5)
    assert LFT(0.0, 1.0, 1.0, 0.0).getPole() == 0.0
    # The function is constant, except at its pole, where it is undefined.
    assert LFT(1.0, -2.0, 1.0, -2.0).getPole() == 2.0
    # The denominator is constant.
    assert LFT(1.0, 2.0, 0.0, 3.0).getPole() is None
    assert LFT(1.0, 2.0, 0.0, 0.0).getPole() is None


def test_continuity():
    LFT = LinearFractionalTransformation
    # The second function is constant, except at its pole, where it is undefined.
    for f in (LFT(1.0, 0.0, 1.0, -2.0), LFT(1.0, -2.0, 1.0, -2.0)):
        assert not f.isContinuous()
        assert not f.isContinuous(1.0, 3.0)
        # The interval is open.
        assert f.isContinuous(hi=2.0)
        assert f.isContinuous(low=2.0)
        assert f.isContinuous(3.0, 4.0)
    assert LFT(1.0, 2.0, 0.0, 3.0).isContinuous()
    assert not LFT(1.0, 2.0, 0.0, 0.0).isContinuous()


def test_bad_intervals():
    f = LinearFractionalTransformation(1.0, 2.0, 3.0, 4.0)
    for low, hi in ((1.0, 1.0), (2.0, 1.0), (math.nan, 1.0)):
        with pytest.raises(ValueError):
            f.isIncreasing(low, hi)
        with pytest.raises(ValueError):
            f.isDecreasing(low, hi)
        with pytest.raises(ValueError):
            f.isStrictlyIncreasing(low, hi)
        with pytest.raises(ValueError):
            f.isStrictlyDecreasing(low, hi)
        with pytest.raises(ValueError):
            f.isContinuous(low, hi)
    with pytest.raises(TypeError):
        f.isStrictlyIncreasing(0, 1.0)  # type: ignore
