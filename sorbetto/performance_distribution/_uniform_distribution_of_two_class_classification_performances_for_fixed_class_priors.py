# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import random

import numpy as np

from sorbetto.performance import (
    ConstraintFixedClassPriors,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)

from ._abstract_distribution_of_two_class_classification_performances import (
    AbstractDistributionOfTwoClassClassificationPerformances,
)
from ._probability_below_hyperplane import (
    checkCoefficients,
    getProbabilityOnRectangle,
)


class UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors(
    AbstractDistributionOfTwoClassClassificationPerformances
):
    """
    The instances of this class represent a uniform distribution of two-class classification
    performances over the part of the performance space that corresponds to some given
    class priors. Geometrically, this part is the intersection of the tetrahedron with a plane,
    and is a rectangle.

    It can be shown that the True Negative Rate (TNR), the False Positive Rate (FPR),
    the False Negative Rate (FNR), and True Positive Rate (TPR) are all uniformly distributed
    random variables over [0, 1]. Moreover, the TNR (or FPR) and FNR (or TPR) are
    independent. In fact, TNR (or FPR) and FNR (or TPR) are the two Cartesian
    coordinates of a performance within the rectangle of interest.
    """

    def __init__(self, priorPos: float, name: str | None = None):
        assert isinstance(priorPos, float)
        assert priorPos >= 0.0
        assert priorPos <= 1.0
        self._priorPos = priorPos
        super().__init__(name)

    @property
    def priorPos(self) -> float:
        r"""
        The prior of the positive class.

        Returns:
            priorPos: :math:`\pi_+ = P( \{ fn, tp \} )`
        """
        return self._priorPos

    @property
    def priorNeg(self) -> float:
        r"""
        The prior of the negative class.

        Returns:
            priorNeg: :math:`\pi_- = P( \{ tn, fp \} )`
        """
        return 1.0 - self._priorPos

    def drawOneAtRandom(self) -> TwoClassClassificationPerformance:
        """
        Draw a two-class classification performance at random,
        uniformly, in the performances corresponding to fixed class priors.

        Returns:
            TwoClassClassificationPerformance: the performance.
        """
        priorNeg = self.priorNeg
        priorPos = self.priorPos

        name = "randomly chosen performance"

        tnr = random.random()  # true negative rate
        tpr = random.random()  # true positive rate
        fpr = 1.0 - tnr  # false positive rate
        fnr = 1.0 - tpr  # false negative rate

        ptn = tnr * priorNeg  # probability of a true negative
        pfp = fpr * priorNeg  # probability of a false positive
        pfn = fnr * priorPos  # probability of a false negative
        ptp = tpr * priorPos  # probability of a true positive

        p = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name=name)
        return p

    def drawAtRandom(
        self, numPerformances: int
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        """
        Draw `numPerformances` two-class classification performances at random,
        uniformly, in the performances corresponding to fixed class priors.

        Args:
            numPerformances (int): the amount of performances to draw.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: the (multi)set.
        """
        assert isinstance(numPerformances, int)
        assert numPerformances >= 0

        priorNeg = self.priorNeg
        priorPos = self.priorPos

        name = "randomly chosen performance"

        performances = list()
        for _ in range(numPerformances):
            tnr = random.random()  # true negative rate
            tpr = random.random()  # true positive rate
            fpr = 1.0 - tnr  # false positive rate
            fnr = 1.0 - tpr  # false negative rate

            ptn = tnr * priorNeg  # probability of a true negative
            pfp = fpr * priorNeg  # probability of a false positive
            pfn = fnr * priorPos  # probability of a false negative
            ptp = tpr * priorPos  # probability of a true positive

            p = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name=name)
            performances.append(p)

        return FiniteSetOfTwoClassClassificationPerformances(performances)

    def getMean(self) -> TwoClassClassificationPerformance:
        """
        Computes the mean of the distribution.
        """
        mean_tnr = 0.5
        mean_fpr = 0.5
        mean_fnr = 0.5
        mean_tpr = 0.5
        ptn = mean_tnr * self.priorNeg
        pfp = mean_fpr * self.priorNeg
        pfn = mean_fnr * self.priorPos
        ptp = mean_tpr * self.priorPos
        name = 'mean of distribution "{}"'.format(self.name)
        return TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name=name)

    def getProbabilityBelowHyperplane(
        self, ktn: float, kfp: float, kfn: float, ktp: float, k0: float
    ) -> float:
        r"""
        Computes the probability that
        :math:`k_{tn} P(\{tn\}) + k_{fp} P(\{fp\}) + k_{fn} P(\{fn\}) + k_{tp} P(\{tp\}) + k_0 \le 0`.
        The result is exact: it is the fraction of the area of the rectangle of the performances
        with these class priors for which the inequality is satisfied.

        See
        :meth:`sorbetto.performance_distribution.AbstractDistributionOfTwoClassClassificationPerformances.getProbabilityBelowHyperplane`
        for the meaning of the arguments.
        """
        checkCoefficients(ktn, kfp, kfn, ktp, k0)

        # The probabilities are functions of TNR and TPR, which are independent and uniformly
        # distributed over [0,1]:
        #    PTN = priorNeg TNR, PFP = priorNeg (1-TNR), PFN = priorPos (1-TPR), PTP = priorPos TPR
        priorNeg = self.priorNeg
        priorPos = self.priorPos
        return getProbabilityOnRectangle(
            priorNeg * kfp, priorNeg * ktn, priorPos * kfn, priorPos * ktp, k0
        )

    def sampleOnRegularGrid(
        self, gridSize: int, open: bool = False
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        r"""
        Sample the rectangle of two-class classification performances corresponding
        to the fixed class priors on a regular grid of size `gridSize`.

        **Number of performances.** For a grid of size :math:`n`, there are :math:`n^2`
        performances, whether the borders are excluded or not.

        The minimal size of the grid to obtain a given number of performances is

        .. list-table:: Minimal size of the grid
            :header-rows: 1

            * - At least
              - :math:`n`
            * - 100 performances
              - 10
            * - 1,000 performances
              - 32
            * - 10,000 performances
              - 100
            * - 100,000 performances
              - 317
            * - 1,000,000 performances
              - 1000

        Args:
            gridSize (int): The size of the grid, :math:`n`.
            open (bool, optional): Whether the borders are excluded. Defaults to False.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The `gridSize` times `gridSize` performances.
        """

        assert isinstance(gridSize, int)
        assert gridSize >= 0
        n = gridSize

        assert isinstance(open, bool)

        if n == 0:
            performances = list()
            return FiniteSetOfTwoClassClassificationPerformances(performances)

        priorNeg = self.priorNeg
        priorPos = self.priorPos

        if open:
            min_tnr, max_tnr = 0.5 / n, 1.0 - 0.5 / n
            min_tpr, max_tpr = 0.5 / n, 1.0 - 0.5 / n
        else:
            min_tnr, max_tnr = 0.0, 1.0
            min_tpr, max_tpr = 0.0, 1.0

        performances = list()
        for tnr in np.linspace(min_tnr, max_tnr, n):
            fpr = 1.0 - tnr
            for tpr in np.linspace(min_tpr, max_tpr, n):
                fnr = 1.0 - tpr

                ptn = tnr * priorNeg
                pfp = fpr * priorNeg
                pfn = fnr * priorPos
                ptp = tpr * priorPos

                p = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp)
                performances.append(p)

        return FiniteSetOfTwoClassClassificationPerformances(performances)

    def getConstraint(self) -> ConstraintFixedClassPriors:
        """
        Provide the constraint that corresponds to the fixed class priors.

        Returns:
            ConstraintFixedClassPriors: The constraint.
        """
        return ConstraintFixedClassPriors(priorPos=self._priorPos)
