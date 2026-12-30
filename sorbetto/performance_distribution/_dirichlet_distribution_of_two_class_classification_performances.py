# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np

from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)

from ._abstract_distribution_of_two_class_classification_performances import (
    AbstractDistributionOfTwoClassClassificationPerformances,
)
from ._probability_below_hyperplane import (
    checkCoefficients,
    getProbabilityForDirichletDistribution,
)


class DirichletDistributionOfTwoClassClassificationPerformances(
    AbstractDistributionOfTwoClassClassificationPerformances
):
    r"""
    The instances of this class represent Dirichlet distributions of two-class classification
    performances, over the whole performance space. The probability density function is

    .. math::
        f(P) \propto P(\{tn\})^{\alpha_{tn}-1} \, P(\{fp\})^{\alpha_{fp}-1} \, P(\{fn\})^{\alpha_{fn}-1} \, P(\{tp\})^{\alpha_{tp}-1}

    where :math:`\alpha_{tn}`, :math:`\alpha_{fp}`, :math:`\alpha_{fn}`, and
    :math:`\alpha_{tp}` are the concentration parameters, all strictly positive. When they are
    all equal to one, this is the uniform distribution, see
    :class:`sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`.
    The larger their sum, the more the distribution is concentrated around its mean.

    See https://en.wikipedia.org/wiki/Dirichlet_distribution
    """

    def __init__(
        self,
        alpha_tn: float,
        alpha_fp: float,
        alpha_fn: float,
        alpha_tp: float,
        name: str | None = None,
    ):
        r"""
        Args:
            alpha_tn (float): The concentration parameter for the true negatives,
                :math:`\alpha_{tn}>0`.
            alpha_fp (float): The concentration parameter for the false positives,
                :math:`\alpha_{fp}>0`.
            alpha_fn (float): The concentration parameter for the false negatives,
                :math:`\alpha_{fn}>0`.
            alpha_tp (float): The concentration parameter for the true positives,
                :math:`\alpha_{tp}>0`.
            name (str | None, optional): The name of this distribution. Defaults to None, in
                which case a default name is used.
        """
        for alpha in (alpha_tn, alpha_fp, alpha_fn, alpha_tp):
            assert isinstance(alpha, float) and math.isfinite(alpha)
            assert alpha > 0.0
        self._alpha_tn = alpha_tn
        self._alpha_fp = alpha_fp
        self._alpha_fn = alpha_fn
        self._alpha_tp = alpha_tp
        super().__init__(name)

    @property
    def alpha_tn(self) -> float:
        r"""
        The concentration parameter for the true negatives, :math:`\alpha_{tn}`.
        """
        return self._alpha_tn

    @property
    def alpha_fp(self) -> float:
        r"""
        The concentration parameter for the false positives, :math:`\alpha_{fp}`.
        """
        return self._alpha_fp

    @property
    def alpha_fn(self) -> float:
        r"""
        The concentration parameter for the false negatives, :math:`\alpha_{fn}`.
        """
        return self._alpha_fn

    @property
    def alpha_tp(self) -> float:
        r"""
        The concentration parameter for the true positives, :math:`\alpha_{tp}`.
        """
        return self._alpha_tp

    def _getConcentrationParameters(self) -> list[float]:
        return [self._alpha_tn, self._alpha_fp, self._alpha_fn, self._alpha_tp]

    def _drawArrayAtRandom(self, numPerformances: int) -> np.ndarray:
        """
        Draws performances at random, as an array of shape `(numPerformances, 4)`.
        """
        # We do not use np.random.dirichlet, because it returns NaN when the concentration
        # parameters are tiny. It divides independent variables, that follow the gamma
        # distributions of shapes alpha, by their sum, and these variables can all underflow. We
        # do the same with their logarithms. If X follows the gamma distribution of shape
        # alpha+1, and E the exponential distribution, then X exp(-E/alpha) follows the gamma
        # distribution of shape alpha.
        alphas = np.array(self._getConcentrationParameters())
        size = (numPerformances, 4)
        log_gamma = np.log(np.random.standard_gamma(alphas + 1.0, size=size))
        log_gamma -= np.random.standard_exponential(size=size) / alphas
        mat = np.exp(log_gamma - np.max(log_gamma, axis=1, keepdims=True))
        return mat / np.sum(mat, axis=1, keepdims=True)

    def drawOneAtRandom(self) -> TwoClassClassificationPerformance:
        """
        Draws one performance at random from this distribution.

        Returns:
            TwoClassClassificationPerformance: The performance.
        """
        ptn, pfp, pfn, ptp = self._drawArrayAtRandom(1)[0]
        return TwoClassClassificationPerformance(
            ptn, pfp, pfn, ptp, name="randomly chosen performance"
        )

    def drawAtRandom(
        self, numPerformances: int
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        """
        Draws several performances at random, independently, from this distribution.

        Args:
            numPerformances (int): The number of performances to draw. It must be positive.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The (multi)set of the performances.
        """
        assert isinstance(numPerformances, int)
        assert numPerformances > 0
        mat = self._drawArrayAtRandom(numPerformances)
        return FiniteSetOfTwoClassClassificationPerformances(
            mat, name="random performances"
        )

    def getMean(self) -> TwoClassClassificationPerformance:
        """
        Computes the mean of this distribution. The probabilities that it gives to the true
        negatives, false positives, false negatives, and true positives are proportional to the
        concentration parameters.

        Returns:
            TwoClassClassificationPerformance: The mean performance.
        """
        alphas = self._getConcentrationParameters()
        total = math.fsum(alphas)
        ptn, pfp, pfn, ptp = [alpha / total for alpha in alphas]
        name = 'mean of distribution "{}"'.format(self.name)
        return TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name=name)

    def getProbabilityBelowHyperplane(
        self, ktn: float, kfp: float, kfn: float, ktp: float, k0: float
    ) -> float:
        r"""
        Computes the probability that
        :math:`k_{tn} P(\{tn\}) + k_{fp} P(\{fp\}) + k_{fn} P(\{fn\}) + k_{tp} P(\{tp\}) + k_0 \le 0`.
        There is no simple formula for arbitrary concentration parameters. The result is
        obtained by numerical integration, without any random draw. Its absolute error is
        tiny, but the relative error can be large for the probabilities that are close to zero.

        See
        :meth:`sorbetto.performance_distribution.AbstractDistributionOfTwoClassClassificationPerformances.getProbabilityBelowHyperplane`
        for the meaning of the arguments.
        """
        checkCoefficients(ktn, kfp, kfn, ktp, k0)

        return getProbabilityForDirichletDistribution(
            self._getConcentrationParameters(), ktn, kfp, kfn, ktp, k0
        )
