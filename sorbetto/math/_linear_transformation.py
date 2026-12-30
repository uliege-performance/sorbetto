# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import overload

import numpy as np

from ._abstract_function import AbstractFunction


class LinearTransformation(AbstractFunction):
    r"""
    This class is used to represent linear transformations, also called affine functions, of
    one variable.

    .. math::
        f : \mathbb{R} \rightarrow \mathbb{R} : x \mapsto m x + p

    See https://en.wikipedia.org/wiki/Linear_function_(calculus)
    """

    def __init__(self, m: float, p: float, name: str | None = None):
        """
        Initializes a new LinearTransformation object.

        Args:
            m (float): the multiplicative coefficient, :math:`m`. It can be zero, in which
                case the transformation is constant, and thus not invertible.
            p (float): the additive coefficient, :math:`p`
            name (str | None, optional): the name of this transformation. Defaults to None.

        Raises:
            TypeError: if a coefficient is not a float.
            ValueError: if a coefficient is not finite.
        """
        for argument, value in (("m", m), ("p", p)):
            if not isinstance(value, float):
                raise TypeError(f"{argument} must be a float, got {type(value)}")
            if not math.isfinite(value):
                raise ValueError(f"{argument} must be finite, got {value}")
        self._m = m
        self._p = p
        AbstractFunction.__init__(self, "linear transformation", name)

    @property
    def m(self) -> float:
        """
        The multiplicative coefficient, :math:`m`.
        """
        return self._m

    @property
    def p(self) -> float:
        """
        The additive coefficient, :math:`p`.
        """
        return self._p

    @overload
    def __call__(self, x: float) -> float: ...

    @overload
    def __call__(self, x: np.ndarray) -> np.ndarray: ...

    def __call__(self, x: float | np.ndarray) -> float | np.ndarray:
        """
        Applies the transformation to a number, or to all the elements of an array.

        Args:
            x (float | np.ndarray): the value(s) to transform. NaN is transformed into NaN.

        Returns:
            float | np.ndarray: the transformed value(s), :math:`m x + p`
        """
        assert isinstance(x, (float, np.ndarray))
        return self._m * x + self._p

    def isIncreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if this linear transformation is increasing. As the slope is constant, this is the
        case if and only if :math:`m\ge0`, whatever the interval.
        See :meth:`sorbetto.math.AbstractFunction.isIncreasing`.
        """
        self._checkInterval(low, hi)
        return self._m >= 0.0

    def isDecreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if this linear transformation is decreasing. As the slope is constant, this is the
        case if and only if :math:`m\le0`, whatever the interval.
        See :meth:`sorbetto.math.AbstractFunction.isDecreasing`.
        """
        self._checkInterval(low, hi)
        return self._m <= 0.0

    def isStrictlyIncreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        """
        Tests if this linear transformation is strictly increasing. As the slope is constant,
        this is the case if and only if :math:`m>0`, whatever the interval.
        See :meth:`sorbetto.math.AbstractFunction.isStrictlyIncreasing`.
        """
        self._checkInterval(low, hi)
        return self._m > 0.0

    def isStrictlyDecreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        """
        Tests if this linear transformation is strictly decreasing. As the slope is constant,
        this is the case if and only if :math:`m<0`, whatever the interval.
        See :meth:`sorbetto.math.AbstractFunction.isStrictlyDecreasing`.
        """
        self._checkInterval(low, hi)
        return self._m < 0.0

    def isContinuous(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        """
        Tests if this linear transformation is continuous. This is always the case, whatever
        the interval. See :meth:`sorbetto.math.AbstractFunction.isContinuous`.
        """
        self._checkInterval(low, hi)
        return True

    def getInverse(self) -> "LinearTransformation":
        r"""
        Computes the inverse of this linear transformation,
        :math:`y \mapsto \frac{1}{m} y - \frac{p}{m}`.

        Raises:
            RuntimeError: if :math:`m=0`.

        Returns:
            LinearTransformation: the inverse linear transformation
        """
        if self._m == 0.0:
            raise RuntimeError("The invertibility condition is not satisfied.")
        return LinearTransformation(1.0 / self._m, -self._p / self._m)

    def __str__(self) -> str:
        return f"linear transformation ({self._m}) x + ({self._p})"

    def __eq__(self, other) -> bool:
        """
        Two linear transformations are equal if and only if their coefficients are equal. The
        names are ignored. A numerical tolerance is used in the test, as for
        :class:`sorbetto.math.LinearFractionalTransformation`. It is relative to the largest
        coefficient, in absolute value.
        """
        if not isinstance(other, LinearTransformation):
            return NotImplemented
        # The tolerance is not relative to each coefficient separately, because a coefficient
        # that is zero in theory can be slightly different from zero in practice.
        scale = max(abs(self._m), abs(self._p), abs(other._m), abs(other._p))
        tol = 1e-9 * scale
        return abs(self._m - other._m) <= tol and abs(self._p - other._p) <= tol
