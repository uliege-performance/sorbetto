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
    all equal to one, this is the uniform distribution, for which there is a child class,
    :class:`sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`.
    The larger their sum, the more the distribution is concentrated around its mean.

    See https://en.wikipedia.org/wiki/Dirichlet_distribution
    """

    # The transformation between Dirichlet distributions, see `_transform`, has three variants.
    # Each one gives a special role to the probability of a pair of outcomes: {fn,tp}, {fp,tp}, or
    # {tn,tp}. These permutations put this pair at the end. The order within the two pairs does
    # not matter. (0 is tn, 1 is fp, 2 is fn, 3 is tp)
    _PERMUTATION_PRIOR_POS = [0, 1, 2, 3]
    _PERMUTATION_RATE_POS = [0, 2, 1, 3]
    _PERMUTATION_ACCURACY = [1, 2, 0, 3]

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

    def isUniform(self) -> bool:
        """
        Tests if this is the uniform distribution over the whole performance space, that is if
        the four concentration parameters are equal to 1.

        Returns:
            bool: True if this distribution is uniform, up to a small tolerance.
        """
        # The tolerance is only there for the rounding errors.
        return all(
            math.isclose(alpha, 1.0) for alpha in self._getConcentrationParameters()
        )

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
        mat: np.ndarray,
        source: list[float],
        target: list[float],
        permutation: list[int],
    ) -> np.ndarray:
        r"""
        Transforms performances such that, if they follow the Dirichlet distribution with the
        concentration parameters `source`, then the results follow the one with the
        concentration parameters `target`.

        Args:
            mat (np.ndarray): The performances, as an array of shape `(n, 4)`.
            source (list[float]): The four concentration parameters before the transformation.
            target (list[float]): The four concentration parameters after the transformation.
            permutation (list[int]): The variant of the transformation: either
                `_PERMUTATION_PRIOR_POS`, `_PERMUTATION_RATE_POS`, or `_PERMUTATION_ACCURACY`.

        Returns:
            np.ndarray: The transformed performances, as an array of the same shape.
        """
        # For a Dirichlet distribution, the following variables are independent:
        #    priorPos ~ Beta( alpha_fn + alpha_tp, alpha_tn + alpha_fp )
        #    TNR ~ Beta( alpha_tn, alpha_fp )
        #    TPR ~ Beta( alpha_tp, alpha_fn )
        # We transform each variable separately: we apply the cumulative distribution function
        # that it has for the source, and then the inverse of the one that it has for the target.
        #
        # This is the variant for the prior. Permuting the outcomes before it, and applying the
        # inverse permutation after it, gives the other variants, because permuting the four
        # probabilities of a performance that follows a Dirichlet distribution amounts to
        # permuting the concentration parameters. The names of the variables below are those of
        # the variant for the prior.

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

        ptn, pfp, pfn, ptp = mat[:, permutation].T
        # The clipping is only there for the rounding errors.
        prior_neg = np.clip(ptn + pfp, 0.0, 1.0)
        prior_pos = np.clip(pfn + ptp, 0.0, 1.0)
        tnr, fpr = divide(ptn, ptn + pfp), divide(pfp, ptn + pfp)
        tpr, fnr = divide(ptp, pfn + ptp), divide(pfn, pfn + ptp)

        tn1, fp1, fn1, tp1 = [source[i] for i in permutation]
        tn2, fp2, fn2, tp2 = [target[i] for i in permutation]
        prior_pos, prior_neg = transformBeta(
            prior_pos, prior_neg, fn1 + tp1, tn1 + fp1, fn2 + tp2, tn2 + fp2
        )
        tnr, fpr = transformBeta(tnr, fpr, tn1, fp1, tn2, fp2)
        tpr, fnr = transformBeta(tpr, fnr, tp1, fn1, tp2, fn2)
        result = np.empty_like(mat)
        result[:, permutation] = np.stack(
            [prior_neg * tnr, prior_neg * fpr, prior_pos * fnr, prior_pos * tpr],
            axis=-1,
        )
        return result

    def sampleOnRegularGrid(
        self, grid_size: int
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        r"""
        Samples the performances in a deterministic way that is adapted to this distribution.
        The regular grid given by
        :meth:`sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances.sampleOnRegularGrid`
        is transformed with an operation that turns the uniform distribution into this one, see
        :class:`sorbetto.performance_operation.OperationFromDirichletToDirichlet`. So, there are
        more performances where the probability density is higher.

        This operation has three variants, which give a special role to, respectively, the prior
        of the positive class, the rate of positive predictions, and the accuracy. They lead to
        different samplings of the same distribution. To avoid an arbitrary choice, the result is
        the union of the three samplings. In this way, the four outcomes play symmetric roles:
        permuting the concentration parameters amounts to permuting the probabilities of the
        outcomes in the result.

        When this distribution is uniform (see :meth:`isUniform`), the three samplings are the
        same, and equal to the regular grid. The result is then this grid, without repetition.

        Otherwise, some performances occur several times. This is the case of the vertices of the
        performance space. They are kept, so that the three samplings have the same weight.

        **Number of performances.** For a grid of size :math:`n`, there are

        .. math::
            \begin{cases}
                \frac{(n+1)(n+2)(n+3)}{6} & \text{if this distribution is uniform} \\
                \frac{(n+1)(n+2)(n+3)}{2} & \text{otherwise}
            \end{cases}

        performances, including the repetitions.

        The minimal size of the grid to obtain a given number of performances is

        .. list-table:: Minimal size of the grid
            :header-rows: 1

            * - At least
              - :math:`n`, if uniform
              - :math:`n`, otherwise
            * - 100 performances
              - 7
              - 4
            * - 1,000 performances
              - 17
              - 11
            * - 10,000 performances
              - 38
              - 26
            * - 100,000 performances
              - 83
              - 57
            * - 1,000,000 performances
              - 180
              - 124

        The performances of the regular grid that are on the boundary of the performance space
        stay on it.

        Args:
            grid_size (int): The size of the regular grid, :math:`n`. The probabilities are multiples of
                `1/grid_size` before the transformation.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The (multi)set of the performances.
        """
        # Imported here to avoid a cycle, because the uniform distribution is a child class.
        from ._uniform_distribution_of_two_class_classification_performances import (
            UniformDistributionOfTwoClassClassificationPerformances,
        )

        uniform = UniformDistributionOfTwoClassClassificationPerformances()
        grid = uniform.sampleOnRegularGrid(grid_size)
        if self.isUniform():
            return grid

        mat = np.stack([grid.ptn, grid.pfp, grid.pfn, grid.ptp], axis=-1)
        samplings = [
            self._transform(
                mat,
                [1.0, 1.0, 1.0, 1.0],
                self._getConcentrationParameters(),
                permutation,
            )
            for permutation in (
                self._PERMUTATION_PRIOR_POS,
                self._PERMUTATION_RATE_POS,
                self._PERMUTATION_ACCURACY,
            )
        ]
        return FiniteSetOfTwoClassClassificationPerformances(
            np.concatenate(samplings),
            name="grid of performances adapted to a Dirichlet distribution",
        )
