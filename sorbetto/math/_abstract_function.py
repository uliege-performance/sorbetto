# Copyright (c) 2026-2026, Sebastien Pierard et al.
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
        `isStrictlyIncreasing`, `isStrictlyDecreasing`, and `isContinuous`.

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
