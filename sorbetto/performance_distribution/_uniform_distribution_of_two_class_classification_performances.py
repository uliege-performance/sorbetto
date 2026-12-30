# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import itertools
import logging

import numpy as np

from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)

from ._dirichlet_distribution_of_two_class_classification_performances import (
    DirichletDistributionOfTwoClassClassificationPerformances,
)
from ._probability_below_hyperplane import (
    checkCoefficients,
    getProbabilityOnTetrahedron,
)


class UniformDistributionOfTwoClassClassificationPerformances(
    DirichletDistributionOfTwoClassClassificationPerformances
):
    """
    All instances of this class represent the uniform distribution of two-class classification performances,
    over the whole performance space. This is the Dirichlet distribution with all concentration
    parameters set to one.

    Compared to the parent class, the methods are overridden for efficiency only, except
    :meth:`sampleOnRegularGrid`, on which the implementation of the parent class relies.

    See https://en.wikipedia.org/wiki/Continuous_uniform_distribution
    See https://en.wikipedia.org/wiki/Dirichlet_distribution
    """

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this distribution. Defaults to None, in
                which case a default name is used.
        """
        super().__init__(1.0, 1.0, 1.0, 1.0, name)

    def drawOneAtRandom(self) -> TwoClassClassificationPerformance:
        """
        Draw a two-class classification performance at random,
        uniformly, in the set of all performances.

        This method is overridden for efficiency only: the performance follows the same
        distribution as with the implementation of the parent class. However, for a given state
        of the random number generator, the performance that is drawn is different.

        Returns:
            TwoClassClassificationPerformance: the performance.
        """

        name = "randomly chosen performance"

        concentration_parameters = [1, 1, 1, 1]  # for uniform
        numPerformances = 1
        mat = np.random.dirichlet(concentration_parameters, size=numPerformances)
        ptn = mat[0, 0]
        pfp = mat[0, 1]
        pfn = mat[0, 2]
        ptp = mat[0, 3]

        p = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name=name)
        return p

    def drawAtRandom(
        self, numPerformances: int
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        """
        Draws several two-class classification performances at random, independently and
        uniformly, in the set of all performances.

        This method is overridden for efficiency only: the performances follow the same
        distribution as with the implementation of the parent class. However, for a given state
        of the random number generator, the performances that are drawn are different.

        Args:
            numPerformances (int): The number of performances to draw. It must be positive.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The (multi)set of the performances.
        """
        concentration_parameters = [1, 1, 1, 1]  # for uniform
        mat = np.random.dirichlet(concentration_parameters, size=numPerformances)
        # ptn = mat [ :, 0 ]
        # pfp = mat [ :, 1 ]
        # pfn = mat [ :, 2 ]
        # ptp = mat [ :, 3 ]
        return FiniteSetOfTwoClassClassificationPerformances(
            mat, name="random performances"
        )

    def getMean(self) -> TwoClassClassificationPerformance:
        """
        Computes the mean of the distribution. It gives the same probability to the true
        negatives, false positives, false negatives, and true positives.

        This method is overridden for efficiency only: the result is the same as with the
        implementation of the parent class.

        Returns:
            TwoClassClassificationPerformance: The mean performance.
        """
        ptn = 0.25
        pfp = 0.25
        pfn = 0.25
        ptp = 0.25
        name = 'mean of distribution "{}"'.format(self.name)
        return TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name=name)

    def getProbabilityBelowHyperplane(
        self, ktn: float, kfp: float, kfn: float, ktp: float, k0: float
    ) -> float:
        r"""
        Computes the probability that
        :math:`k_{tn} P(\{tn\}) + k_{fp} P(\{fp\}) + k_{fn} P(\{fn\}) + k_{tp} P(\{tp\}) + k_0 \le 0`.
        The result is exact: it is the fraction of the volume of the tetrahedron of all
        performances for which the inequality is satisfied.

        This method is overridden for efficiency only: the result is the same as with the
        implementation of the parent class, up to the numerical errors. An exact formula is used
        here, instead of a numerical integration.

        See
        :meth:`sorbetto.performance_distribution.AbstractDistributionOfTwoClassClassificationPerformances.getProbabilityBelowHyperplane`
        for the meaning of the arguments.
        """
        checkCoefficients(ktn, kfp, kfn, ktp, k0)

        return getProbabilityOnTetrahedron(ktn, kfp, kfn, ktp, k0)

    def sampleOnRegularGrid(
        self, grid_size: int
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        r"""
        Samples the set of all performances on a regular grid. The result contains all the
        performances for which the probabilities of :math:`\{tn\}`, :math:`\{fp\}`,
        :math:`\{fn\}`, and :math:`\{tp\}` are multiples of :math:`\frac{1}{n}`, where :math:`n`
        is the size of the grid. This includes performances on the boundary of the performance
        space, such as its vertices.

        **Number of performances.** For a grid of size :math:`n`, there are

        .. math::
            \binom{n+3}{3} = \frac{(n+1)(n+2)(n+3)}{6}

        performances. This is the number of ways to write :math:`n` as the sum of four
        non-negative integers, whose order matters.

        The minimal size of the grid to obtain a given number of performances is

        .. list-table:: Minimal size of the grid
            :header-rows: 1

            * - At least
              - :math:`n`
            * - 100 performances
              - 7
            * - 1,000 performances
              - 17
            * - 10,000 performances
              - 38
            * - 100,000 performances
              - 83
            * - 1,000,000 performances
              - 180

        The result is the same as with the implementation of the parent class. This method is not
        overridden for efficiency, but because the implementation of the parent class calls it: it
        transforms this grid for the distributions that are not uniform.

        Args:
            grid_size (int): The size of the grid, :math:`n`. It must be positive, and lower than
                300.

        Raises:
            RuntimeError: if the size of the grid is too large.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The performances.
        """

        assert isinstance(grid_size, int)
        assert grid_size > 0
        if grid_size >= 300:
            raise RuntimeError(
                "You are asking for too many performances. Use a grid size smaller than 300."
            )
        elif grid_size >= 180:
            logging.warning(
                "You are asking for a huge amount of performances. With a grid size larger than 180, "
                "you are going to obtain more than one million performances."
            )

        def gen():
            ss = [0, 1, 2, 3]
            for seq in itertools.combinations_with_replacement(ss, grid_size):
                ptn = seq.count(0) / grid_size
                pfp = seq.count(1) / grid_size
                pfn = seq.count(2) / grid_size
                ptp = seq.count(3) / grid_size
                yield TwoClassClassificationPerformance(ptn, pfp, pfn, ptp)

        performance_list = list(gen())
        return FiniteSetOfTwoClassClassificationPerformances(
            performance_list, "uniform grid of performances"
        )
