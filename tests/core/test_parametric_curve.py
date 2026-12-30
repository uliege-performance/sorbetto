# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest
from matplotlib.figure import Figure

from sorbetto.geometry import ParametricCurve, Point
from sorbetto.math import LinearFractionalTransformation


def test_get_point():
    curve = ParametricCurve(math.cos, math.sin, 0.0, math.pi)
    assert curve.getPoint(0.0) == Point(1.0, 0.0)
    middle = curve.getPoint(math.pi / 2)
    assert math.isclose(middle.x, 0.0, abs_tol=1e-12)
    assert math.isclose(middle.y, 1.0)
    with pytest.raises(AssertionError):
        curve.getPoint(4.0)


def test_default_range():
    curve = ParametricCurve(lambda t: t, lambda t: t * t)
    assert curve.t_min == 0.0
    assert curve.t_max == 1.0


def test_equality():
    curve = ParametricCurve(math.cos, math.sin)
    assert curve == ParametricCurve(math.cos, math.sin)
    assert curve != ParametricCurve(math.sin, math.cos)
    assert curve != ParametricCurve(math.cos, math.sin, 0.0, 2.0)
    assert curve != Point(0.0, 0.0)


def _draw(curve, extent, **plt_kwargs):
    fig = Figure()
    ax = fig.subplots()
    curve.draw(fig, ax, extent, **plt_kwargs)
    (line,) = ax.get_lines()
    return line, np.asarray(line.get_xdata()), np.asarray(line.get_ydata())


def test_draw_is_clipped_exactly_on_the_border():
    # math.cos and math.sin do not support numpy arrays.
    curve = ParametricCurve(math.cos, math.sin, 0.1, 0.1 + 2 * math.pi)
    line, x, y = _draw(curve, (-0.5, 2.0, -2.0, 0.5), color="red", linestyle="--")
    assert line.get_color() == "red"
    assert line.get_linestyle() == "--"
    # The curve starts in the box, leaves it by the top, enters by the left.
    (separation,) = np.flatnonzero(np.isnan(x))
    assert y[separation - 1] == 0.5
    assert x[separation + 1] == -0.5
    ok = np.isfinite(x)
    assert np.allclose(np.hypot(x[ok], y[ok]), 1.0, atol=1e-4)


def test_draw_segment_crossing_the_box():
    # No vertex of the broken line is in the box, but one segment crosses it.
    curve = ParametricCurve(lambda t: 1e4 * (t - 0.5), lambda t: 0.5)
    _, x, y = _draw(curve, (0.0, 1.0, 0.0, 1.0))
    assert np.allclose(x, [0.0, 1.0])
    assert np.allclose(y, [0.5, 0.5])


def test_draw_out_of_the_box():
    curve = ParametricCurve(lambda t: t, lambda t: 2.0)
    _, x, y = _draw(curve, (0.0, 1.0, 0.0, 1.0))
    assert x.size == 0 and y.size == 0


def test_draw_skips_exceptions():
    # x(t) = (t + 1) / t has a pole at t = 0.
    pole_at_0 = LinearFractionalTransformation(1.0, 1.0, 1.0, 0.0)
    # y(t) = t / (t - 1) has a pole at t = 1.
    pole_at_1 = LinearFractionalTransformation(1.0, 0.0, 1.0, -1.0)
    curve = ParametricCurve(pole_at_0, pole_at_1)
    _, x, y = _draw(curve, (-1e9, 1e9, -1e9, 1e9))
    # Only the first and last of the 1000 vertices are missing.
    assert x.size == 998 and y.size == 998
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
