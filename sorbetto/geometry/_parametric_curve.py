# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Callable

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sorbetto.core.matplotlib_utils import filter_properties_for_plot

from ._abstract_geometric_object_2d import AbstractGeometricObject2D
from ._point import Point


def _clipBrokenLine(
    x: np.ndarray, y: np.ndarray, extent: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Clips a broken line with an axis-aligned box. The segments crossing the border
    of the box are cut exactly on it (Liang-Barsky algorithm). The segments having
    at least one coordinate that is not finite are ignored.

    Args:
        x (np.ndarray): the first coordinate of the vertices
        y (np.ndarray): the second coordinate of the vertices
        extent (tuple[float, float, float, float]): the axis-aligned box :math:`(x_{min}, x_{max}, y_{min}, y_{max})`

    Returns:
        tuple[np.ndarray, np.ndarray]: the coordinates of the vertices of the clipped
        broken line, in which nans separate the disconnected parts.
    """
    x_min, x_max, y_min, y_max = extent
    out_x: list[float] = []
    out_y: list[float] = []
    connected = False  # does the previous visible part end where the segment starts?

    for x0, y0, x1, y1 in zip(
        x[:-1].tolist(), y[:-1].tolist(), x[1:].tolist(), y[1:].tolist()
    ):
        dx = x1 - x0
        dy = y1 - y0
        if not (math.isfinite(dx) and math.isfinite(dy)):
            connected = False
            continue

        # The visible part is (x0, y0) + s (dx, dy) with s_in <= s <= s_out.
        s_in = 0.0
        s_out = 1.0
        for start, delta, low, high in ((x0, dx, x_min, x_max), (y0, dy, y_min, y_max)):
            if delta == 0.0:
                if start < low or start > high:
                    s_out = -1.0  # the segment is entirely out of the box
            else:
                s_low = (low - start) / delta
                s_high = (high - start) / delta
                s_in = max(s_in, min(s_low, s_high))
                s_out = min(s_out, max(s_low, s_high))
        if s_in >= s_out:
            connected = False
            continue

        if not connected:
            if out_x:
                out_x.append(math.nan)
                out_y.append(math.nan)
            out_x.append(x0 + s_in * dx)
            out_y.append(y0 + s_in * dy)
        out_x.append(x1 if s_out == 1.0 else x0 + s_out * dx)
        out_y.append(y1 if s_out == 1.0 else y0 + s_out * dy)
        connected = s_out == 1.0

    # Clipping the coordinates only compensates for the rounding errors.
    return np.clip(out_x, x_min, x_max), np.clip(out_y, y_min, y_max)


class ParametricCurve(AbstractGeometricObject2D):
    r"""
    This class is used to represent parametric curves:
    :math:`\{ (x(t), y(t)) : t \in [t_{min}, t_{max}] \}`.
    See https://en.wikipedia.org/wiki/Parametric_equation
    """

    def __init__(
        self,
        x: Callable[[float], float],
        y: Callable[[float], float],
        t_min: float = 0.0,
        t_max: float = 1.0,
        name: str | None = None,
        *assumptions,
    ):
        """
        Constructs a new parametric curve based on its two coordinate functions.

        Args:
            x (Callable[[float], float]): the function giving the first coordinate, :math:`x(t)`
            y (Callable[[float], float]): the function giving the second coordinate, :math:`y(t)`
            t_min (float, optional): the minimal value of the curve parameter :math:`t`. Defaults to 0.0.
            t_max (float, optional): the maximal value of the curve parameter :math:`t`. Defaults to 1.0.
            name (str | None, optional): the name
        """
        assert callable(x)
        assert callable(y)
        assert isinstance(t_min, float) and math.isfinite(t_min)
        assert isinstance(t_max, float) and math.isfinite(t_max)
        assert t_min < t_max
        self._x = x
        self._y = y
        self._t_min = t_min
        self._t_max = t_max
        AbstractGeometricObject2D.__init__(self, name, *assumptions)

    @property
    def x(self) -> Callable[[float], float]:
        """
        The function giving the first coordinate.

        Returns:
            Callable[[float], float]: :math:`t \\mapsto x(t)`
        """
        return self._x

    @property
    def y(self) -> Callable[[float], float]:
        """
        The function giving the second coordinate.

        Returns:
            Callable[[float], float]: :math:`t \\mapsto y(t)`
        """
        return self._y

    @property
    def t_min(self) -> float:
        """
        The minimal value of the curve parameter.

        Returns:
            float: :math:`t_{min}`
        """
        return self._t_min

    @property
    def t_max(self) -> float:
        """
        The maximal value of the curve parameter.

        Returns:
            float: :math:`t_{max}`
        """
        return self._t_max

    def getPoint(self, t: float) -> Point:
        """
        Computes the point of the curve for any given value of the curve parameter.

        Args:
            t (float): the curve parameter, :math:`t \\in [t_{min}, t_{max}]`

        Returns:
            Point: the point :math:`(x(t), y(t))`
        """
        assert isinstance(t, float)
        assert self._t_min <= t and t <= self._t_max
        return Point(float(self._x(t)), float(self._y(t)))

    def draw(self, fig: Figure, ax: Axes, extent, **plt_kwargs) -> None:
        """
        Draws the part of the parametric curve that is within some axis-aligned box in some given Pyplot axes.

        The curve is approximated by a broken line, based on 1000 values of the curve
        parameter that are linearly spread between :math:`t_{min}` and :math:`t_{max}`.
        The values for which one of the two functions raises an exception are skipped.

        Args:
            fig (Figure): a Pyplot Figure object
            ax (Axes): a Pyplot Axes object
            extent (tuple[float, float, float, float]): the axis-aligned box :math:`(x_{min}, x_{max}, y_{min}, y_{max})`
            plt_kwargs: options for Pyplot's plot command.
        """
        x_min, x_max, y_min, y_max = extent
        assert x_max > x_min
        assert y_max > y_min

        options_for_plot = {"linestyle": "-"}
        options_for_plot.update(filter_properties_for_plot(plt_kwargs))

        def evaluate(function: Callable[[float], float], t: float) -> float:
            # For example, the function can have a pole at t (ZeroDivisionError).
            try:
                return function(t)
            except Exception:
                return math.nan

        # The functions are only required to support floats. So, we do not call them
        # with numpy arrays.
        vec_t = np.linspace(self._t_min, self._t_max, 1000).tolist()
        x = np.array([evaluate(self._x, t) for t in vec_t], dtype=float)
        y = np.array([evaluate(self._y, t) for t in vec_t], dtype=float)

        x, y = _clipBrokenLine(x, y, extent)
        ax.plot(x, y, **options_for_plot)

    def __str__(self) -> str:
        return "parametric curve for t in [{:g}, {:g}]".format(self._t_min, self._t_max)

    def __eq__(self, other) -> bool:
        # Note: it is impossible to determine, in general, if two functions are equal.
        # So, two curves are considered as equal only if they are based on the same
        # callables. Two different parameterizations of a curve are considered as different.
        # As for the other geometric objects, we ignore the assumptions.

        if not isinstance(other, ParametricCurve):
            return NotImplemented
        return (
            self._x == other._x
            and self._y == other._y
            and self._t_min == other._t_min
            and self._t_max == other._t_max
        )
