# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

from sorbetto.core import Named
from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)

# TODO: maybe should we add a method "getRecommendedParameterization()" in a future
# version of the library? Or the other way around: a parameterization that can be
# built from any distribution?


class AbstractDistributionOfTwoClassClassificationPerformances(ABC, Named):
    """
    This is the base class for all distributions of two-class classification performances.
    """

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this distribution. Defaults to None, in
                which case a default name is used.
        """
        ABC.__init__(self)
        default_name = "unnamed distribution of two-class classification performances"
        Named.__init__(self, default_name, name)

    @abstractmethod
    def drawOneAtRandom(self) -> TwoClassClassificationPerformance:
        """
        Draws one performance at random from this distribution.

        Returns:
            TwoClassClassificationPerformance: The performance.
        """
        ...

    @abstractmethod
    def drawAtRandom(
        self, numPerformances: int
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        """
        Draws several performances at random, independently, from this distribution.

        Args:
            numPerformances (int): The number of performances to draw.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The (multi)set of the performances.
        """
        ...

    @abstractmethod
    def getMean(self) -> TwoClassClassificationPerformance:
        r"""
        Computes the mean of this distribution, that is the performance for which the
        probabilities of :math:`\{tn\}`, :math:`\{fp\}`, :math:`\{fn\}`, and :math:`\{tp\}`
        are the expected values of those of a performance drawn at random.

        Returns:
            TwoClassClassificationPerformance: The mean performance.
        """
        ...

    @abstractmethod
    def getProbabilityBelowHyperplane(
        self, ktn: float, kfp: float, kfn: float, ktp: float, k0: float
    ) -> float:
        r"""
        Computes the probability that a performance :math:`P`, drawn at random from this
        distribution, satisfies the linear inequality

        .. math::
            k_{tn} P(\{tn\}) + k_{fp} P(\{fp\}) + k_{fn} P(\{fn\}) + k_{tp} P(\{tp\}) + k_0 \le 0

        Geometrically, this is the probability of a closed half-space, bounded by the
        hyperplane on which the left-hand side is zero. "Below" means on the side where the
        left-hand side is negative. The hyperplane itself is included.

        Args:
            ktn (float): The coefficient of :math:`P(\{tn\})`, :math:`k_{tn}`.
            kfp (float): The coefficient of :math:`P(\{fp\})`, :math:`k_{fp}`.
            kfn (float): The coefficient of :math:`P(\{fn\})`, :math:`k_{fn}`.
            ktp (float): The coefficient of :math:`P(\{tp\})`, :math:`k_{tp}`.
            k0 (float): The constant term, :math:`k_0`.

        Returns:
            float: The probability, in :math:`[0,1]`.
        """
        ...

    def __str__(self):
        """
        Returns a short description of this distribution, that contains its name.
        """
        txt = f"{self.name}: Distribution of two-class classification performances"
        return txt
