# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from abc import ABC, abstractmethod

from sorbetto.core import Named


class AbstractFunction(Named, ABC):
    r"""
    This is the base class for real functions of one real variable,
    :math:`f : \mathbb{R} \rightarrow \mathbb{R} : x \mapsto f(x)`. A function can be
    undefined for some values of :math:`x`.
    """

    def __init__(self, default_name: str, name: str | None = None):
        """
        Args:
            default_name (str): The name to use when `name` is None.
            name (str | None, optional): The name of this function. Defaults to None.
        """
        Named.__init__(self, default_name, name)
        ABC.__init__(self)

    @staticmethod
    def _checkInterval(low: float, hi: float) -> None:
        """
        Checks the bounds of an interval. This is a helper for the implementations of
        `isIncreasing`, `isDecreasing`, `isStrictlyIncreasing`, `isStrictlyDecreasing`, and
        `isContinuous`.

        Raises:
            TypeError: if a bound is not a float.
            ValueError: if the condition :math:`low<hi` is not satisfied.
        """
        for argument, value in (("low", low), ("hi", hi)):
            if not isinstance(value, float):
                raise TypeError(f"{argument} must be a float, got {type(value)}")
        # This condition also rejects NaN.
        if not (low < hi):
            raise ValueError(f"low must be lower than hi, got low={low} and hi={hi}")

    @abstractmethod
    def __call__(self, x: float) -> float:
        """
        Computes the value of the function.

        Args:
            x (float): The value of the variable, :math:`x`.

        Returns:
            float: The value of the function, :math:`f(x)`.
        """
        ...

    @abstractmethod
    def isIncreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if the function is increasing on the open interval :math:`(low,hi)`, that is if
        :math:`x_1<x_2 \Rightarrow f(x_1)\le f(x_2)` for all :math:`x_1` and :math:`x_2` in this
        interval for which the function is defined. Contrary to
        :meth:`isStrictlyIncreasing`, the function can be constant on a part of the interval,
        or everywhere. It is constant, wherever it is defined in the interval, if and only if it is
        both increasing and decreasing.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is increasing on the interval, False otherwise.
        """
        ...

    @abstractmethod
    def isDecreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if the function is decreasing on the open interval :math:`(low,hi)`, that is if
        :math:`x_1<x_2 \Rightarrow f(x_1)\ge f(x_2)` for all :math:`x_1` and :math:`x_2` in this
        interval for which the function is defined. Contrary to
        :meth:`isStrictlyDecreasing`, the function can be constant on a part of the interval,
        or everywhere. It is constant, wherever it is defined in the interval, if and only if it is
        both increasing and decreasing.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is decreasing on the interval, False otherwise.
        """
        ...

    def isConstant(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if the function is constant on the open interval :math:`(low,hi)`, that is if
        :math:`f(x_1)=f(x_2)` for all :math:`x_1` and :math:`x_2` in this interval for which the
        function is defined. This is the case if and only if the function is both increasing and
        decreasing on the interval, see :meth:`isIncreasing` and :meth:`isDecreasing`.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is constant on the interval, False otherwise.
        """
        return self.isIncreasing(low, hi) and self.isDecreasing(low, hi)

    def isMonotonic(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if the function is monotonic on the open interval :math:`(low,hi)`, that is if it
        is either increasing or decreasing on the whole interval, see :meth:`isIncreasing` and
        :meth:`isDecreasing`. A constant function is monotonic.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is monotonic on the interval, False otherwise.
        """
        return self.isIncreasing(low, hi) or self.isDecreasing(low, hi)

    @abstractmethod
    def isStrictlyIncreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        r"""
        Tests if the function is strictly increasing on the open interval :math:`(low,hi)`,
        that is if :math:`x_1<x_2 \Rightarrow f(x_1)<f(x_2)` for all :math:`x_1` and
        :math:`x_2` in this interval for which the function is defined.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is strictly increasing on the interval, False
                otherwise.
        """
        ...

    @abstractmethod
    def isStrictlyDecreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        r"""
        Tests if the function is strictly decreasing on the open interval :math:`(low,hi)`,
        that is if :math:`x_1<x_2 \Rightarrow f(x_1)>f(x_2)` for all :math:`x_1` and
        :math:`x_2` in this interval for which the function is defined.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is strictly decreasing on the interval, False
                otherwise.
        """
        ...

    def isStrictlyMonotonic(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if the function is strictly monotonic on the open interval :math:`(low,hi)`, that is if it
        is either strictly increasing or strictly decreasing on the whole interval, see :meth:`isStrictlyIncreasing` and
        :meth:`isStrictlyDecreasing`. A constant function is not strictly
        monotonic.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is strictly monotonic on the interval, False otherwise.
        """
        return self.isStrictlyIncreasing(low, hi) or self.isStrictlyDecreasing(low, hi)

    @abstractmethod
    def isContinuous(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if the function is continuous on the open interval :math:`(low,hi)`. For this,
        the function must be defined everywhere in this interval. For example,
        :math:`x\mapsto\frac{1}{x}` is continuous on :math:`(0,1)`, but not on
        :math:`(-1,1)`. Nothing is said about the bounds of the interval.

        Args:
            low (float, optional): The lower bound of the interval. Defaults to
                :math:`-\infty`.
            hi (float, optional): The upper bound of the interval, with :math:`low<hi`.
                Defaults to :math:`+\infty`.

        Returns:
            bool: True if the function is continuous on the interval, False otherwise.
        """
        ...
