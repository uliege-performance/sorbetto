# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
from scipy.special import betainc, betaincinv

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
from ._uniform_distribution_of_two_class_classification_performances import (
    UniformDistributionOfTwoClassClassificationPerformances,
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

    @staticmethod
    def _transform(
        mat: np.ndarray, source: list[float], target: list[float]
    ) -> np.ndarray:
        r"""
        Transforms performances such that, if they follow the Dirichlet distribution with the
        concentration parameters `source`, then the results follow the one with the
        concentration parameters `target`.

        Args:
            mat (np.ndarray): The performances, as an array of shape `(n, 4)`.
            source (list[float]): The four concentration parameters before the transformation.
            target (list[float]): The four concentration parameters after the transformation.

        Returns:
            np.ndarray: The transformed performances, as an array of the same shape.
        """
        # For a Dirichlet distribution, the following variables are independent:
        #    priorPos ~ Beta( alpha_fn + alpha_tp, alpha_tn + alpha_fp )
        #    TNR ~ Beta( alpha_tn, alpha_fp )
        #    TPR ~ Beta( alpha_tp, alpha_fn )
        # We transform each variable separately: we apply the cumulative distribution function
        # that it has for the source, and then the inverse of the one that it has for the target.

        def transformBeta(x, y, a1, b1, a2, b2):
            # x ~ Beta(a1,b1) and y = 1-x are transformed into x' ~ Beta(a2,b2) and y' = 1-x'.
            # We use either P(X<=x) or P(X>=x) = P(Y<=y), whichever is the smallest, because a
            # probability that is close to 1 is not accurately represented.
            p = betainc(a1, b1, x)
            q = betainc(b1, a1, y)
            new_x = betaincinv(a2, b2, p)
            new_y = betaincinv(b2, a2, q)
            use_p = p <= q
            return np.where(use_p, new_x, 1.0 - new_y), np.where(
                use_p, 1.0 - new_x, new_y
            )

        def divide(numerator, denominator):
            # TNR and FPR are undefined when priorNeg=0, and so are TPR and FNR when priorPos=0.
            # The values that we choose do not matter, because they are then multiplied by zero.
            result = np.zeros_like(numerator)
            np.divide(numerator, denominator, out=result, where=denominator > 0.0)
            return result

        ptn, pfp, pfn, ptp = mat.T
        # The clipping is only there for the rounding errors.
        prior_neg = np.clip(ptn + pfp, 0.0, 1.0)
        prior_pos = np.clip(pfn + ptp, 0.0, 1.0)
        tnr, fpr = divide(ptn, ptn + pfp), divide(pfp, ptn + pfp)
        tpr, fnr = divide(ptp, pfn + ptp), divide(pfn, pfn + ptp)

        tn1, fp1, fn1, tp1 = source
        tn2, fp2, fn2, tp2 = target
        prior_pos, prior_neg = transformBeta(
            prior_pos, prior_neg, fn1 + tp1, tn1 + fp1, fn2 + tp2, tn2 + fp2
        )
        tnr, fpr = transformBeta(tnr, fpr, tn1, fp1, tn2, fp2)
        tpr, fnr = transformBeta(tpr, fnr, tp1, fn1, tp2, fn2)
        return np.stack(
            [prior_neg * tnr, prior_neg * fpr, prior_pos * fnr, prior_pos * tpr],
            axis=-1,
        )

    def fromUniform(
        self, performance: TwoClassClassificationPerformance
    ) -> TwoClassClassificationPerformance:
        r"""
        Applies to a performance a transformation that turns the uniform distribution into this
        Dirichlet distribution: if a performance is drawn at random from
        :class:`sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`,
        then the result follows this distribution. This is the inverse of :meth:`toUniform`.

        Several transformations have this property. The one that is used here transforms
        separately the prior of the positive class, :math:`\pi_+`, the true negative rate,
        :math:`TNR`, and the true positive rate, :math:`TPR`, because these three variables are
        independent for all Dirichlet distributions:

        .. math::
            \begin{cases}
                \pi_+' = F^{-1}( 3 \pi_+^2 - 2 \pi_+^3 ; \alpha_{fn} + \alpha_{tp}, \alpha_{tn} + \alpha_{fp} ) \\
                TNR' = F^{-1}( TNR ; \alpha_{tn}, \alpha_{fp} ) \\
                TPR' = F^{-1}( TPR ; \alpha_{tp}, \alpha_{fn} )
            \end{cases}

        where :math:`F^{-1}(\cdot;a,b)` is the inverse of the cumulative distribution function
        of the beta distribution with parameters :math:`a` and :math:`b`. The performances that
        have the same class priors before the transformation also have the same class priors
        after it. The performances on the boundary of the performance space stay on it.

        Args:
            performance (TwoClassClassificationPerformance): The performance to transform.

        Returns:
            TwoClassClassificationPerformance: The transformed performance.
        """
        return self._transformOne(
            performance,
            [1.0, 1.0, 1.0, 1.0],
            self._getConcentrationParameters(),
            "from uniform",
        )

    def toUniform(
        self, performance: TwoClassClassificationPerformance
    ) -> TwoClassClassificationPerformance:
        r"""
        Applies to a performance a transformation that turns this Dirichlet distribution into the
        uniform distribution: if a performance is drawn at random from this distribution, then
        the result follows
        :class:`sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`.
        This is the inverse of :meth:`fromUniform`, where the transformation is described.

        In practice, because of the limited numerical precision, the original performance cannot
        be recovered with :meth:`fromUniform` when it is extremely unlikely for this
        distribution: the result is then on the boundary of the performance space, or too close
        to it.

        Args:
            performance (TwoClassClassificationPerformance): The performance to transform.

        Returns:
            TwoClassClassificationPerformance: The transformed performance.
        """
        return self._transformOne(
            performance,
            self._getConcentrationParameters(),
            [1.0, 1.0, 1.0, 1.0],
            "to uniform",
        )

    @staticmethod
    def _transformOne(
        performance: TwoClassClassificationPerformance,
        source: list[float],
        target: list[float],
        suffix: str,
    ) -> TwoClassClassificationPerformance:
        """
        Applies the transformation to one performance. The suffix is added, between
        parentheses, to its name.
        """
        assert isinstance(performance, TwoClassClassificationPerformance)
        mat = performance.getMassFunction()[np.newaxis, :]
        ptn, pfp, pfn, ptp = (
            DirichletDistributionOfTwoClassClassificationPerformances._transform(
                mat, source, target
            )[0]
        )
        return TwoClassClassificationPerformance(
            ptn, pfp, pfn, ptp, name=f"{performance.name} ({suffix})"
        )

    def sampleOnRegularGrid(
        self, grid_size: int
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        r"""
        Samples the performances on a grid that is adapted to this distribution. It is obtained
        by transforming the regular grid given by
        :meth:`sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances.sampleOnRegularGrid`.
        with :meth:`fromUniform`. So, there are more performances where the probability density is
        higher.

        The performances of the regular grid that are on the boundary of the performance space
        stay on it.

        Args:
            grid_size (int): The size of the regular grid. The probabilities are multiples of
                `1/grid_size` before the transformation.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The performances, in the same order
                as in the regular grid.
        """
        uniform = UniformDistributionOfTwoClassClassificationPerformances()
        grid = uniform.sampleOnRegularGrid(grid_size)
        mat = np.stack([grid.ptn, grid.pfp, grid.pfn, grid.ptp], axis=-1)
        return FiniteSetOfTwoClassClassificationPerformances(
            self._transform(
                mat, [1.0, 1.0, 1.0, 1.0], self._getConcentrationParameters()
            ),
            name="grid of performances adapted to a Dirichlet distribution",
        )
