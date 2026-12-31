# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, cast, overload

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable

from sorbetto.core.matplotlib_utils import _setupROC
from sorbetto.geometry import (
    BilinearCurve,
    Conic,
    Line,
    PencilOfLines,
)
from sorbetto.importance import Importance
from sorbetto.importance._importance import _parse_importance
from sorbetto.math import (
    AbstractFunction,
    LinearFractionalTransformationTwoVariables,
)
from sorbetto.performance import (
    AbstractScore,
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)

# FIXME private import
from sorbetto.performance._finite_set_of_two_class_classification_performances import (
    _parse_performance,
)
from sorbetto.performance_distribution import (
    AbstractDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import (
    AbstractOperationOnTwoClassClassificationPerformances,
)

if TYPE_CHECKING:
    from ._transformed_ranking_score import TransformedRankingScore


def _getMessageConstraintNotSatisfied(
    score_name: str,
    constraint: Callable[[TwoClassClassificationPerformance], bool],
    performance: TwoClassClassificationPerformance,
) -> str:
    if isinstance(constraint, ConstraintFixedClassPriors):
        what = "prior of the positive class"
        expected = constraint.getPriorPos()
        actual = performance._prior_pos()
        argument = "priorPos"
    elif isinstance(constraint, ConstraintFixedPredictionRates):
        what = "prediction rate for the positive class"
        expected = constraint.getRatePos()
        actual = performance._rate_pos()
        argument = "ratePos"
    else:
        return (
            f"The score '{score_name}' cannot be used on the performance "
            f"{performance}, because this performance does not satisfy the "
            f"constraint of the score ({constraint})."
        )
    # The values are not rounded, because the difference between them can be small.
    return (
        f"The score '{score_name}' was built for a {what} equal to {expected}, but "
        f"the performance '{performance.name}' has a {what} equal to {actual}. "
        f"Build the score with {argument}={actual} to use it on this performance. "
        f"Note that performances with different values of the {what} cannot be "
        f"compared with this score."
    )


def _checkConstraintOnDistribution(
    score: "RankingScore | TransformedRankingScore",
    distribution: AbstractDistributionOfTwoClassClassificationPerformances,
) -> None:
    """
    Raises a ValueError if a score is only for fixed class priors, or for fixed prediction rates,
    that are not those of the performances of a distribution. The constraints of other types are
    not checked.
    """
    constraint = score.constraint
    if isinstance(constraint, ConstraintFixedClassPriors):
        coefficients = (0.0, 0.0, 1.0, 1.0)
        expected = constraint.getPriorPos()
    elif isinstance(constraint, ConstraintFixedPredictionRates):
        coefficients = (0.0, 1.0, 0.0, 1.0)
        expected = constraint.getRatePos()
    else:
        return
    # The constraint has to be satisfied with a probability of 1. The tolerance is the same as in
    # the constraints.
    tol = 1e-8
    probability = distribution.getProbabilityBelowHyperplane
    if not math.isclose(
        probability(*coefficients, -(expected + tol))
        - probability(*coefficients, -(expected - tol)),
        1.0,
    ):
        raise ValueError(
            f"The score '{score.name}' cannot be used with the distribution "
            f"'{distribution.name}', because the performances do not satisfy the constraint of "
            f"the score ({constraint})."
        )


class RankingScore(AbstractScore):
    r"""
    Implementation of the family of scores named *ranking scores* (:math:`R_I`),
    introduced in :cite:t:`Pierard2025Foundations`,
    in the particular case of problems assimilated to two-class crisp classification.
    More precisely, this is when the sample space contains four elements
    (:math:`\Omega=\{tn,fp,fn,tp\}`) and the random variable satisfaction is
    0.0 for two of them and 1.0 for the other two:

    * :math:`S(tn)=1`;
    * :math:`S(fp)=0`;
    * :math:`S(fn)=0`;
    * :math:`S(tp)=1`.

    The formula for the scores of this family is:

    .. math::
        R_I(P) = \frac{E_P[SI]}{E_P[I]} = \frac{ I(tn) P(\{tn\}) + I(tp) P(\{tp\}) }{ I(tn) P(\{tn\}) + I(fp) P(\{fp\}) + I(fn) P(\{fn\}) + I(tp) P(\{tp\}) }


    """

    class CDF(AbstractFunction):
        r"""
        The cumulative distribution function (CDF) of a ranking score :math:`R_I`, for the
        performances :math:`P` that follow a given distribution:

        .. math::
            F : \mathbb{R} \rightarrow [0,1] : x \mapsto \Pr[ R_I(P) \le x ]

        For :math:`x\in[0,1)`, this is the probability that a performance is below a hyperplane:

        .. math::
            R_I(P) \le x \Leftrightarrow (1-x) I(tn) P(\{tn\}) - x I(fp) P(\{fp\})
            - x I(fn) P(\{fn\}) + (1-x) I(tp) P(\{tp\}) \le 0

        See :meth:`sorbetto.performance_distribution.AbstractDistributionOfTwoClassClassificationPerformances.getProbabilityBelowHyperplane`.

        The performances for which the ranking score is undefined are ignored: the probability is
        conditional on the score being defined.
        """

        def __init__(
            self,
            rankingScore: "RankingScore",
            distribution: AbstractDistributionOfTwoClassClassificationPerformances,
        ):
            """
            Args:
                rankingScore (RankingScore): The ranking score.
                distribution (AbstractDistributionOfTwoClassClassificationPerformances): The
                    distribution of the performances.

            Raises:
                TypeError: if an argument has a wrong type.
                ValueError: if the ranking score is undefined for all the performances of the
                    distribution, or if it has a constraint (fixed class priors or fixed
                    prediction rates) that they do not satisfy. The constraints of other types
                    are not checked.
            """
            if not isinstance(rankingScore, RankingScore):
                raise TypeError(
                    f"rankingScore must be an instance of RankingScore, got {type(rankingScore)}"
                )
            if not isinstance(
                distribution, AbstractDistributionOfTwoClassClassificationPerformances
            ):
                raise TypeError(
                    "distribution must be an instance of "
                    "AbstractDistributionOfTwoClassClassificationPerformances, got "
                    f"{type(distribution)}"
                )
            self._rankingScore = rankingScore
            self._distribution = distribution
            _checkConstraintOnDistribution(rankingScore, distribution)

            # The score is undefined when E_P[I] = 0. As E_P[I] >= 0, this is E_P[I] <= 0.
            importance = rankingScore.importance
            itn, ifp, ifn, itp = (
                float(importance.itn),
                float(importance.ifp),
                float(importance.ifn),
                float(importance.itp),
            )
            self._values = (itn, ifp, ifn, itp)
            probability = distribution.getProbabilityBelowHyperplane
            self._probabilityUndefined = probability(itn, ifp, ifn, itp, 0.0)
            if self._probabilityUndefined >= 1.0:
                raise ValueError(
                    f"The score '{rankingScore.name}' is undefined for all the performances of "
                    f"the distribution '{distribution.name}'."
                )

            # The value of the score is the same for all performances only when it is 0, as
            # E_P[SI] is always zero, or when it is 1, as E_P[(1-S)I] is always zero. This
            # occurs when a prior or a rate is zero. For example, for a distribution in which
            # the prior of the positive class is zero, the precision is always zero.
            self._constant: float | None = None
            if probability(itn, 0.0, 0.0, itp, 0.0) >= 1.0:
                self._constant = 0.0
            elif probability(0.0, ifp, ifn, 0.0, 0.0) >= 1.0:
                self._constant = 1.0

            AbstractFunction.__init__(
                self,
                f"CDF of the score '{rankingScore.name}' for the distribution "
                f"'{distribution.name}'",
            )

        @property
        def rankingScore(self) -> "RankingScore":
            """
            The ranking score.
            """
            return self._rankingScore

        @property
        def distribution(
            self,
        ) -> AbstractDistributionOfTwoClassClassificationPerformances:
            """
            The distribution of the performances.
            """
            return self._distribution

        def __call__(self, x: float) -> float:
            """
            Computes the probability that the value taken by the ranking score is less than or
            equal to a threshold.

            Args:
                x (float): The threshold. It can be out of [0,1], and infinite.

            Returns:
                float: The probability, or NaN if the threshold is NaN.
            """
            assert isinstance(x, float)
            if math.isnan(x):
                return math.nan
            # The values of ranking scores are in [0,1].
            if x < 0.0:
                return 0.0
            if x >= 1.0:
                return 1.0

            # When the score is defined, its denominator is positive. So,
            #     ( itn ptn + itp ptp ) / ( itn ptn + ifp pfp + ifn pfn + itp ptp ) <= x
            # <=> itn ptn + itp ptp <= x ( itn ptn + ifp pfp + ifn pfn + itp ptp )
            # <=> (1-x) itn ptn - x ifp pfp - x ifn pfn + (1-x) itp ptp <= 0
            # When the score is undefined, the last inequality is satisfied, as 0 <= 0. So, we
            # have to subtract the probability of this case.
            itn, ifp, ifn, itp = self._values
            probability = self._distribution.getProbabilityBelowHyperplane(
                (1.0 - x) * itn, -x * ifp, -x * ifn, (1.0 - x) * itp, 0.0
            )
            undefined = self._probabilityUndefined
            return max(probability - undefined, 0.0) / (1.0 - undefined)

        def isIncreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
            """
            Tests if the function is increasing on an open interval. This is always the case for a
            cumulative distribution function. See
            :meth:`sorbetto.math.AbstractFunction.isIncreasing`.
            """
            self._checkInterval(low, hi)
            return True

        def isDecreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
            """
            Tests if the function is decreasing on an open interval. This is the case only when it is
            constant there, for example below the lowest value that the score can take. See
            :meth:`sorbetto.math.AbstractFunction.isDecreasing`. The assumption about the distribution
            is the same as for :meth:`isStrictlyIncreasing`.
            """
            self._checkInterval(low, hi)
            if self._constant is not None:
                # There is a step at the value of the score.
                return not (low < self._constant < hi)
            return hi <= 0.0 or low >= 1.0

        def isStrictlyIncreasing(
            self, low: float = -math.inf, hi: float = math.inf
        ) -> bool:
            r"""
            Tests if the function is strictly increasing on the open interval :math:`(low,hi)`.
            See :meth:`sorbetto.math.AbstractFunction.isStrictlyIncreasing`.

            It is assumed that the distribution covers all performances, or all those with some
            given class priors or prediction rates, without any performance that has a non-zero
            probability. This is the case for all the distributions of Sorbetto. The function is
            then strictly increasing on :math:`(0,1)`, unless the score is constant.
            """
            self._checkInterval(low, hi)
            return self._constant is None and low >= 0.0 and hi <= 1.0

        def isStrictlyDecreasing(
            self, low: float = -math.inf, hi: float = math.inf
        ) -> bool:
            """
            Tests if the function is strictly decreasing on an open interval. This is never the
            case for a cumulative distribution function. See
            :meth:`sorbetto.math.AbstractFunction.isStrictlyDecreasing`.
            """
            self._checkInterval(low, hi)
            return False

        def isContinuous(self, low: float = -math.inf, hi: float = math.inf) -> bool:
            """
            Tests if the function is continuous on an open interval. See
            :meth:`sorbetto.math.AbstractFunction.isContinuous`. The assumption about the
            distribution is the same as for :meth:`isStrictlyIncreasing`. The function is then
            continuous, unless the score is constant: there is a step at its value.
            """
            self._checkInterval(low, hi)
            return self._constant is None or not (low < self._constant < hi)

    def __init__(
        self,
        importance: Importance,
        constraint: Callable[[TwoClassClassificationPerformance], bool] | None = None,
        name: str | None = None,
        abbreviation: str | None = None,
        symbol: str | None = None,
    ):
        """
        Args:
            importance (Importance): Importance defining the application
                preferences that induce the ranking score.
            constraint (callable, optional): TODO. Must take a
                TwoClassClassificationPerformance as input, and return a bool.
                Defaults to None.
            name (str | None, optional): full name of the score. Defaults to None.
            abbreviation (str | None, optional): short name of the score.
                Defaults to None.
            symbol (str | None, optional): symbol used to represent the score.
                Defaults to None.

        Raises:
            TypeError: _description_
        """
        if not isinstance(importance, Importance):
            raise TypeError(
                f"importance must be an instance of Importance, got {type(importance)}"
            )
        self._importance = importance

        if constraint is not None:
            if not callable(constraint):
                raise TypeError(
                    f"constraint must be a callable, got {type(constraint)}"
                )
        self._constraint = constraint

        default_name = "Ranking Score R_I for I(tn)={:g}, I(fp)={:g}, I(fn)={:g}, I(tp)={:g}".format(
            importance.itn, importance.ifp, importance.ifn, importance.itp
        )
        default_abbreviation = "RS"
        default_symbol = "$R_I$"

        AbstractScore.__init__(
            self,
            default_name,
            default_abbreviation,
            default_symbol,
            name,
            abbreviation,
            symbol,
        )

    @property
    def importance(self) -> Importance:
        """
        A random variable Importance corresponding to this ranking score. The
        importance is defined up to a positive scaling.
        """
        return self._importance

    @property  # TODO: move this in parent class "AbstractScore".
    def constraint(self) -> Callable[[TwoClassClassificationPerformance], bool] | None:
        """
        The constraint over the performances for which this ranking score is.
        """
        return self._constraint

    # TODO: this method might not be in the right class. Should we move it in ParameterizationDefault ?
    @staticmethod
    def equivalent(
        p1: TwoClassClassificationPerformance,
        p2: TwoClassClassificationPerformance,
    ) -> Conic:
        """
        Computes, on the Tile with the default parameterization, the locus of performance orderings for which
        the performances `p1` and `p2` are equivalent. This locus is a curve, a conic section.

        Args:
            p1 (TwoClassClassificationPerformance): the first performance to compare
            p2 (TwoClassClassificationPerformance): the second performance to compare

        Returns:
            BilinearCurve: the conic section where p1 and p2 are equivalent.
        """

        # ( itn ptn1 + itp ptp1 ) / ( itn ptn1 + ifp pfp1 + ifn pfn1 + itp ptp1 ) = ( itn ptn2 + itp ptp2 ) / ( itn ptn2 + ifp pfp2 + ifn pfn2 + itp ptp2 )
        # ( itn ptn1 + itp ptp1 ) ( itn ptn2 + ifp pfp2 + ifn pfn2 + itp ptp2 ) = ( itn ptn2 + itp ptp2 ) ( itn ptn1 + ifp pfp1 + ifn pfn1 + itp ptp1 )
        # ( itn ptn1 + itp ptp1 ) ( ifp pfp2 + ifn pfn2 ) = ( itn ptn2 + itp ptp2 ) ( ifp pfp1 + ifn pfn1 )
        # ( itn ptn1 + itp ptp1 ) ( ifp pfp2 + ifn pfn2 ) - ( itn ptn2 + itp ptp2 ) ( ifp pfp1 + ifn pfn1 ) = 0
        # ( (1-a) ptn1 + a ptp1 ) ( (1-b) pfp2 + b pfn2 ) - ( (1-a) ptn2 + a ptp2 ) ( (1-b) pfp1 + b pfn1 ) = 0
        # ( ptn1 + a (ptp1-ptn1) ) ( pfp2 + b (pfn2-pfp2) ) - ( ptn2 + a (ptp2-ptn2) ) ( pfp1 + b (pfn1-pfp1) ) = 0
        #
        # K + Ka a + Kb b + Kab a b = 0
        #
        # With:
        # K = ptn1 pfp2 - ptn2 pfp1
        # Ka = (ptp1-ptn1)pfp2 - (ptp2-ptn2)pfp1
        # Kb = ptn1(pfn2-pfp2) - ptn2(pfn1-pfp1)
        # Kab = (ptp1-ptn1)(pfn2-pfp2) - (ptp2-ptn2)(pfn1-pfp1)

        ptn1 = p1.ptn
        pfp1 = p1.pfp
        pfn1 = p1.pfn
        ptp1 = p1.ptp

        ptn2 = p2.ptn
        pfp2 = p2.pfp
        pfn2 = p2.pfn
        ptp2 = p2.ptp

        K = ptn1 * pfp2 - ptn2 * pfp1
        Ka = (ptp1 - ptn1) * pfp2 - (ptp2 - ptn2) * pfp1
        Kb = ptn1 * (pfn2 - pfp2) - ptn2 * (pfn1 - pfp1)
        Kab = (ptp1 - ptn1) * (pfn2 - pfp2) - (ptp2 - ptn2) * (pfn1 - pfp1)

        # return Conic(0.0, Kab, 0.0, Ka, Kb, K, "equivalent")
        return BilinearCurve(Kab, Ka, Kb, K, "equivalent")

    def isCanonical(self, abs_tol: float = 1e-8) -> bool:
        r"""
        Tests if this Ranking Score is canonical. This property is related to
        the performance ordering induced by these scores: the ordering is
        insensitive to the relative importance given to the satisfying samples
        :math:`\{tn,tp\}` with respect to the unsatisfying samples
        :math:`\{fp,fn\}`. Therefore, a Ranking Score is said canonical if
        and only if

        .. math::
            I(tn)+I(tp) = I(fp)+I(fn)

        See :cite:t:`Pierard2024TheTile-arxiv`, Definition 1.

        Args:
            abs_tol (float, optional): The absolute tolerance to use for the comparison of :math:`I(tn)+I(tp)` with :math:`I(fp)+I(fn)`. Defaults to 1e-8.

        Returns:
            bool: True if the Ranking Score is canonical, False otherwise.
        """
        return self._importance.isCanonical(abs_tol=abs_tol)

    def drawInROC(
        self,
        fig: Figure,
        ax: Axes,
        priorPos: float,
        resolution: int = 1001,
        show_values_map: bool = True,
        show_iso_value_lines: bool = True,
        show_colorbar: bool = True,
        show_no_skills: bool = True,
        show_priors: bool = True,
        show_unbiased: bool = True,
        show_opposite_unbiased: bool = True,
    ) -> None:
        r"""
        Displays the ranking score in the ROC space.
        See https://en.wikipedia.org/wiki/Receiver_operating_characteristic

        Args:
            fig (Figure): The matplotlib.pyplot Figure to use for drawing.
            ax (Axes): The matplotlib.pyplot Axes to use for drawing.
            priorPos (float): prior of the positive class :math:`\pi_+ \in (0,1)`
            show_values_map (bool, optional): show values map. Defaults to True.
            show_iso_value_lines (bool, optional): show iso value lines. Defaults to True.
            show_colorbar (bool, optional): show the colorbar. Defaults to True.
            show_no_skills (bool, optional): show the no-skills diagonal. Defaults to True.
            show_priors (bool, optional): show the priors point in ROC. Defaults to True.
            show_unbiased (bool, optional): show unbiased point in ROC. Defaults to True.
            show_opposite_unbiased (bool, optional): show opposite unbiased point in ROC. Defaults to True.
        """

        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

        assert isinstance(show_values_map, bool)
        assert isinstance(show_iso_value_lines, bool)
        assert isinstance(show_colorbar, bool)
        assert isinstance(show_no_skills, bool)
        assert isinstance(show_priors, bool)
        assert isinstance(show_unbiased, bool)
        assert isinstance(show_opposite_unbiased, bool)

        # Check priors
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        # TNR, FPR, FNR, TPR
        assert isinstance(resolution, int)
        assert resolution > 0
        assert resolution <= 10000
        grid_size = resolution
        vec_fpr = vec_tpr = np.linspace(0, 1, num=grid_size)
        mat_fpr, mat_tpr = np.meshgrid(vec_fpr, vec_tpr, indexing="xy")
        mat_tnr = 1 - mat_fpr
        mat_fnr = 1 - mat_tpr

        # PTN, PFP, PFN, PTP
        mat_ptn = mat_tnr * priorNeg
        mat_pfp = mat_fpr * priorNeg
        mat_pfn = mat_fnr * priorPos
        mat_ptp = mat_tpr * priorPos

        # ITN, IFP, IFN, ITP
        itn = self._importance.itn
        ifp = self._importance.ifp
        ifn = self._importance.ifn
        itp = self._importance.itp

        # Values taken by the scores
        mat_satisfying = itn * mat_ptn + itp * mat_ptp
        mat_unsatisfying = ifp * mat_pfp + ifn * mat_pfn
        with np.errstate(invalid="ignore"):
            mat_values = mat_satisfying / (mat_satisfying + mat_unsatisfying)

        if show_values_map:
            extent = 0, 1, 0, 1
            cmap = plt.cm.bone  # type: ignore
            im = ax.imshow(
                mat_values,
                extent=extent,
                origin="lower",
                interpolation="bilinear",
                cmap=cmap,
            )

            if show_colorbar:
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad="5%")
                fig.colorbar(im, cax, label=self.longLabel)

        if show_iso_value_lines:
            cs = ax.contour(
                vec_fpr,
                vec_tpr,
                mat_values,
                levels=np.linspace(0, 1, 21),
                colors="cornflowerblue",
            )
            ax.clabel(cs, inline=True, fontsize=8)

        _setupROC(
            fig,
            ax,
            priorPos=priorPos,
            show_no_skills=show_no_skills,
            show_priors=show_priors,
            show_unbiased=show_unbiased,
            show_opposite_unbiased=show_opposite_unbiased,
        )

    def toROC(self, priorPos: float) -> LinearFractionalTransformationTwoVariables:
        r"""
        Returns the function :math:`f : \mathbb{R}^2 \rightarrow [0,1] : (fpr, tpr) \mapsto R_I(P)`,
        under the assumptions that :math:`P(Y=c_+)=\pi_+`, :math:`FPR(P)=fpr`, and
        :math:`TPR(P)=tpr`. Note that this function is extended to allow :math:`fpr` and :math:`tpr`
        to be out of the :math:`[0,1]` range.

        When the class priors are fixed and given by :math:`(\pi_-, \pi_+)`,
        the ranking scores

        .. math::
            R_I(P) = \frac{
                I(tn) P(\{tn\})
                + I(tp) P(\{tp\})
            }{
                I(tn) P(\{tn\})
                + I(fp) P(\{fp\})
                + I(fn) P(\{fn\})
                + I(tp) P(\{tp\})
            }

        can be rewritten as

        .. math::
            R_I(P) = \frac{
                I(tn) \, (1-fpr) \, \pi_-
                + I(tp) \, tpr \, \pi_+
            }{
                I(tn) \, (1-fpr) \, \pi_-
                + I(fp) \, fpr \ \pi_-
                + I(fn) \, (1-tpr) \, \pi_+
                + I(tp) \, tpr \, \pi_+
            }

        and

        .. math::
            R_I(P) = \frac{
                fpr [ - I(tn) \, \pi_- ]
                + tpr [ I(tp) \, \pi_+ ]
                + [ I(tn) \, \pi_- ]
            }{
                fpr [ - I(tn) \, \pi_- + I(fp) \, \pi_- ]
                + tpr [ I(tp) \, \pi_+ - I(fn) \, \pi_+ ]
                + [ I(tn) \, \pi_- + I(fn) \, \pi_+ ]
            }

        which is the returned function.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            LinearFractionalTransformationTwoVariables: The function :math:`f`.
        """
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        itn = self._importance.itn
        ifp = self._importance.ifp
        ifn = self._importance.ifn
        itp = self._importance.itp

        a = -itn * priorNeg
        b = itp * priorPos
        c = itn * priorNeg
        d = (ifp - itn) * priorNeg
        e = (itp - ifn) * priorPos
        f = itn * priorNeg + ifn * priorPos

        return LinearFractionalTransformationTwoVariables(a, b, c, d, e, f)

    def getPencilInROC(self, priorPos: float) -> PencilOfLines:
        r"""
        For given class priors :math:`(\pi_-,\pi_+)`, the locus of points in
        ROC where the ranking score takes a given value is a line, and all these
        lines form the pencil

        .. math::
            \lambda_0 ( a_0 FPR + b_0 TPR + c_0 ) + \lambda_1 ( a_1 FPR + b_1 TPR + c_1 ) = 0

        The line :math:`a_0 FPR + b_0 TPR + c_0 = 0` is the locus of performances for which the
        ranking score takes the value :math:`0`. The coefficients are given by

        * :math:`a_0 = - I(tn) \pi_-`
        * :math:`b_0 = I(tp) \pi_+`
        * :math:`c_0 = I(tn) \pi_-`

        The line :math:`a_1 FPR + b_1 TPR + c_1 = 0` is the locus of performances for which the
        ranking score takes the value :math:`1`. The coefficients are given by

        * :math:`a_1 = - I(fp) \pi_-`
        * :math:`b_1 = I(fn) \pi_+`
        * :math:`c_1 = - I(fn) \pi_+`

        By choosing :math:`(\lambda_0, \lambda_1) = (1-v, v)`, one obtains a line that is the
        locus of performances for which the ranking score takes the value :math:`v`.

        Args:
            priorPos (float): the prior of the positive class, :math:`\pi_+\in[0.0,1.0]`

        Returns:
            PencilOfLines: The pencil of lines.
        """
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        itn = self._importance.itn
        ifp = self._importance.ifp
        ifn = self._importance.ifn
        itp = self._importance.itp

        # For canonical ranking scores, (itn, ifp, ifn, itp)=(1-a, 1-b, b, a).
        # Thus,
        #     score = v
        # <=> [ itn ptn + itp ptp ] / [ itn ptn + ifp pfp + ifn pfn + itp ptp ] = v
        # <=> (1-v) [ itn ptn + itp ptp ] + (0-v) [ ifp pfp + ifn pfn ] = 0
        # <=> (1-v) [ itn ptn + itp ptp ] + v [ -ifp pfp + -ifn pfn ] = 0
        # <=> (1-v) line_0 + v line_1 = 0

        # When the score takes the value v=0, we have itn ptn + itp ptp = 0.
        # In ROC, for fixed class priors, thus is a line as:
        #     itn ptn + itp ptp
        #   = itn ( (1-fpr) priorNeg ) + itp ( tpr priorPos )
        #   = fpr ( - itn priorNeg ) + tpr ( itp priorPos ) + ( itn priorNeg )
        a = -itn * priorNeg
        b = itp * priorPos
        c = itn * priorNeg
        line_0 = Line(a, b, c, "line for value 0")

        # When the score takes the value v=1, we have -ifp pfp + -ifn pfn = 0
        # In ROC, for fixed class priors, thus is a line as:
        #     -ifp pfp + -ifn pfn
        #   = -ifp ( fpr priorNeg ) + -ifn ( (1-tpr) priorPos )
        #   = fpr ( - ifp priorNeg ) + tpr ( ifn priorPos ) + ( - ifn priorPos )
        a = -ifp * priorNeg
        b = ifn * priorPos
        c = -ifn * priorPos
        line_1 = Line(a, b, c, "line for value 1")

        name = "pencil in ROC for score {} and a prior of positive class of {}".format(
            self.name, priorPos
        )
        return PencilOfLines(line_0, line_1, name)

    @overload
    @staticmethod
    def _compute(
        importance: Importance,
        performance: TwoClassClassificationPerformance,
    ) -> float: ...

    # Importance + Performance mixed
    @overload
    @staticmethod
    def _compute(
        importance: Importance,
        performance: FiniteSetOfTwoClassClassificationPerformances | np.ndarray,
    ) -> np.ndarray: ...

    @overload
    @staticmethod
    def _compute(
        importance: list[Importance] | np.ndarray,
        performance: TwoClassClassificationPerformance,
    ) -> np.ndarray: ...

    # Importance + Performance array mode
    @overload
    @staticmethod
    def _compute(
        importance: list[Importance] | np.ndarray,
        performance: FiniteSetOfTwoClassClassificationPerformances | np.ndarray,
    ) -> np.ndarray: ...

    # I=float, P=float → float
    @overload
    @staticmethod
    def _compute(
        *,
        itn: float,
        ifp: float,
        ifn: float,
        itp: float,
        ptn: float,
        pfp: float,
        pfn: float,
        ptp: float,
    ) -> float: ...

    # I=float, P=np.ndarray → ndarray
    @overload
    @staticmethod
    def _compute(
        *,
        itn: float,
        ifp: float,
        ifn: float,
        itp: float,
        ptn: np.ndarray,
        pfp: np.ndarray,
        pfn: np.ndarray,
        ptp: np.ndarray,
    ) -> np.ndarray: ...

    # I=np.ndarray, P=float → ndarray
    @overload
    @staticmethod
    def _compute(
        *,
        itn: np.ndarray,
        ifp: np.ndarray,
        ifn: np.ndarray,
        itp: np.ndarray,
        ptn: float,
        pfp: float,
        pfn: float,
        ptp: float,
    ) -> np.ndarray: ...

    # I=np.ndarray, P=np.ndarray → ndarray
    @overload
    @staticmethod
    def _compute(
        *,
        itn: np.ndarray,
        ifp: np.ndarray,
        ifn: np.ndarray,
        itp: np.ndarray,
        ptn: np.ndarray,
        pfp: np.ndarray,
        pfn: np.ndarray,
        ptp: np.ndarray,
    ) -> np.ndarray: ...

    @staticmethod
    def _compute(
        importance: Importance | list[Importance] | np.ndarray | None = None,
        performance: TwoClassClassificationPerformance
        | FiniteSetOfTwoClassClassificationPerformances
        | np.ndarray
        | None = None,
        itn: float | np.ndarray | None = None,
        ifp: float | np.ndarray | None = None,
        ifn: float | np.ndarray | None = None,
        itp: float | np.ndarray | None = None,
        ptn: float | np.ndarray | None = None,
        pfp: float | np.ndarray | None = None,
        pfn: float | np.ndarray | None = None,
        ptp: float | np.ndarray | None = None,
    ):
        itn, ifp, ifn, itp = _parse_importance(
            importance=importance, itn=itn, ifp=ifp, ifn=ifn, itp=itp
        )
        ptn, pfp, pfn, ptp = _parse_performance(
            performance=performance, ptn=ptn, pfp=pfp, pfn=pfn, ptp=ptp
        )
        satisfying = ptn * itn + ptp * itp
        unsatisfying = pfp * ifp + pfn * ifn
        if (
            isinstance(satisfying, float)
            and satisfying == 0.0
            and isinstance(unsatisfying, float)
            and unsatisfying == 0.0
        ):
            return math.nan
        else:
            with np.errstate(invalid="ignore"):
                return satisfying / (satisfying + unsatisfying)

    def __call__(self, performance: TwoClassClassificationPerformance) -> float:
        """
        Computes the value taken by this ranking score for a performance.

        Args:
            performance (TwoClassClassificationPerformance): The performance.

        Raises:
            ValueError: if the performance does not satisfy the constraint of this
                ranking score. The computed value would be meaningless.

        Returns:
            float: The value of the score, or NaN when it is undefined.
        """
        if self._constraint is not None and not self._constraint(performance):
            raise ValueError(
                _getMessageConstraintNotSatisfied(
                    self.name, self._constraint, performance
                )
            )
        return cast(
            float,
            RankingScore._compute(
                itn=self._importance.itn,
                ifp=self._importance.ifp,
                ifn=self._importance.ifn,
                itp=self._importance.itp,
                ptn=performance.ptn,
                pfp=performance.pfp,
                pfn=performance.pfn,
                ptp=performance.ptp,
            ),
        )

    def composeWithOperation(
        self,
        operation: AbstractOperationOnTwoClassClassificationPerformances,
        name: str | None = None,
    ) -> "RankingScore | TransformedRankingScore":
        r"""
        Computes the score :math:`R_I \circ operation`, that is the score whose value for a
        performance :math:`P` is :math:`R_I(operation(P))`.

        * For a filtering, including the class priors shift and the prediction rates shift,
          the result is always a ranking score, :math:`R_{I'}`. With the filtering based on
          the importance :math:`J`, we have :math:`I'(\omega)=I(\omega)J(\omega)`.
        * For a linear operation, the result is, when it exists, :math:`m R_{I'} + p`. It is a
          ranking score when :math:`m=1` and :math:`p=0`, for example when the ground-truth
          and predicted classes are swapped. Otherwise, it is a
          :class:`sorbetto.ranking.TransformedRankingScore`. For example, when the predicted
          class is changed, the result is :math:`1-R_{I'}`.

        When the result is a ranking score, the position of the ordering that it induces on the
        Tile is given by
        :meth:`sorbetto.parameterization.AbstractParameterization.locateRankingScore`.

        **Constraint.** The result has a constraint if this score has one, as it must be
        satisfied after the operation, or if the operation is a strict shift. The values of the
        result are NaN when the operation is undefined for another reason.

        See :cite:t:`Pierard2024TheTile-arxiv`, Property 1 and Lemmas 1 to 5.

        Args:
            operation (AbstractOperationOnTwoClassClassificationPerformances): The operation,
                that is applied to the performance before the score.
            name (str | None, optional): The name of the result. Defaults to None, in which
                case it is built from the names of the score and of the operation.

        Raises:
            TypeError: if `operation` is not an operation on performances.
            NotImplementedError: if the operation is neither linear nor a filtering. This is
                the case of the no-skill operations.
            ValueError: if the result is not a transformation of a ranking score, or if the
                constraint of this score is never satisfied after the operation. A constraint
                is not used to find a solution: the result must be a transformation of a
                ranking score for all performances, not only for those satisfying it.

        Returns:
            RankingScore | TransformedRankingScore: The score :math:`R_I \circ operation`.
        """
        # Imported here to avoid a cycle.
        from ._composition_with_operation import composeRankingScoreWithOperation
        from ._transformed_ranking_score import TransformedRankingScore

        importance, linear, constraint = composeRankingScoreWithOperation(
            self._importance, self._constraint, operation
        )
        if name is None:
            name = f"{self.name} after {operation.name}"
        if linear is None:
            return RankingScore(importance, constraint, name=name)
        return TransformedRankingScore(
            RankingScore(importance, constraint), linear, name=name
        )

    def getCDF(
        self, distribution: AbstractDistributionOfTwoClassClassificationPerformances
    ) -> "RankingScore.CDF":
        """
        Returns the cumulative distribution function of this ranking score, for the performances
        that follow a given distribution. See :class:`RankingScore.CDF`.

        Args:
            distribution (AbstractDistributionOfTwoClassClassificationPerformances): The
                distribution of the performances.

        Raises:
            ValueError: if this ranking score is undefined for all the performances of the
                distribution, or has a constraint that they do not satisfy.

        Returns:
            RankingScore.CDF: The cumulative distribution function.
        """
        return RankingScore.CDF(self, distribution)

    @staticmethod
    def getTrueNegativeRate() -> "RankingScore":
        r"""
        True Negative Rate (TNR).

        .. math::
            TNR : P \mapsto P(\{tn\} | \{tn, fp\}) = P(S=1 | Y=c_-)

        This score is a particular case of canonical ranking score with the importance
        proportional to

        * :math:`I(tn)=1`,
        * :math:`I(fp)=1`,
        * :math:`I(fn)=0`,
        * and :math:`I(tp)=0`
          (see :cite:t:`Pierard2025Foundations`, Section A.7.3).

        The behavior of this score, in ROC, is as follows.

        .. image:: /figures/TrueNegativeRate_in_ROC.svg

        Synonyms: specificity, selectivity, inverse recall.

        Returns:
            RankingScore: the score as a RankingScore object
        """
        # See :cite:t:`Pierard2025Foundations`, Section A.7.3
        importance = Importance(itn=1, ifp=1, ifn=0, itp=0)
        name = "True Negative Rate"
        abbreviation = "TNR"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getSpecificity() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getTrueNegativeRate`.
        """
        rs = RankingScore.getTrueNegativeRate()
        rs.rename("Specificity", "Sp")
        return rs

    @staticmethod
    def getSelectivity() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getTrueNegativeRate`.
        """
        rs = RankingScore.getTrueNegativeRate()
        rs.rename("Selectivity")
        return rs

    @staticmethod
    def getInverseRecall() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getTrueNegativeRate`.
        """
        rs = RankingScore.getTrueNegativeRate()
        rs.rename("Inverse Recall", "Re-Inv")
        return rs

    @staticmethod
    def getTruePositiveRate() -> "RankingScore":
        r"""
        True Positive Rate (TPR).

        .. math::
            TPR : P \mapsto P(\{tp\} | \{fn, tp\}) = P(S=1 | Y=c_+)

        This score is a particular case of canonical ranking score with the importance
        proportional to

        * :math:`I(tn)=0`,
        * :math:`I(fp)=0`,
        * :math:`I(fn)=1`,
        * and :math:`I(tp)=1`
          (see :cite:t:`Pierard2025Foundations`, Section A.7.3).

        The behavior of this score, in ROC, is as follows.

        .. image:: /figures/TruePositiveRate_in_ROC.svg

        Synonyms: sensitivity, recall.

        Returns:
            RankingScore: the score as a RankingScore object
        """
        # See :cite:t:`Pierard2025Foundations`, Section A.7.3
        importance = Importance(itn=0, ifp=0, ifn=1, itp=1)
        name = "True Positive Rate"
        abbreviation = "TPR"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getSensitivity() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getTruePositiveRate`.
        """
        rs = RankingScore.getTruePositiveRate()
        rs.rename("Sensitivity")
        return rs

    @staticmethod
    def getRecall() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getTruePositiveRate`.
        """
        rs = RankingScore.getTruePositiveRate()
        rs.rename("Recall", "Re")
        return rs

    @staticmethod
    def getNegativePredictiveValue() -> "RankingScore":
        r"""
        Negative Predictive Value (NPV).

        .. math::
            NPV : P \mapsto P(\{tn\} | \{tn, fn\}) = P(S=1 | \hat{Y}=c_-)

        This score is a particular case of canonical ranking score with the importance
        proportional to

        * :math:`I(tn)=1`,
        * :math:`I(fp)=0`,
        * :math:`I(fn)=1`,
        * and :math:`I(tp)=0`
          (see :cite:t:`Pierard2025Foundations`, Section A.7.3).

        The behavior of this score, in ROC, is as follows.

        .. image:: /figures/NegativePredictiveValue_in_ROC.svg

        Synonym: inverse precision

        Returns:
            RankingScore: the score as a RankingScore object
        """
        # See :cite:t:`Pierard2025Foundations`, Section A.7.3
        importance = Importance(itn=1, ifp=0, ifn=1, itp=0)
        name = "Negative Predictive Value"
        abbreviation = "NPV"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getInversePrecision() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getNegativePredictiveValue`.
        """
        rs = RankingScore.getNegativePredictiveValue()
        rs.rename("Inverse Precision", "Pr-Inv")
        return rs

    @staticmethod
    def getStandardizedNegativePredictiveValue(
        priorPos: float,
    ) -> "RankingScore":
        r"""
        Returns the *Standardized Negative Predictive Value*.
        The Standardized Negative Predictive Value (SNPV) is defined in :cite:t:`Heston2011Standardizing` as

        .. math::
            SNPV=\frac{TNR}{TNR+FNR}=\frac{NPV \pi_+ }{NPV( \pi_+ - \pi_- )+ \pi_- }

        This score is a ranking score only when the class priors are fixed, with the
        importance proportional to

        * :math:`I(tn)=\pi_+`,
        * :math:`I(fp)=0`,
        * :math:`I(fn)=\pi_-`,
        * and :math:`I(tp)=0`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            RankingScore: the score as a RankingScore object that can be used only
              on performances satisfying the constraint of fixed priors.
        """

        assert isinstance(priorPos, float)
        # The score is undefined when one of the class priors is zero, as in this case
        # either TNR or FNR is undefined. Moreover, the importance would be invalid.
        assert priorPos > 0.0  # not >=, because we would have I(tn)=I(tp)=0
        assert priorPos < 1.0  # not <=, because we would have I(fp)=I(fn)=0
        priorNeg = 1.0 - priorPos

        constraint = ConstraintFixedClassPriors(priorPos=priorPos)
        importance = Importance(itn=priorPos, ifp=0, ifn=priorNeg, itp=0)
        name = "Standardized Negative Predictive Value"
        abbreviation = "SNPV"
        return RankingScore(
            importance, constraint=constraint, name=name, abbreviation=abbreviation
        )

    @staticmethod
    def getPositivePredictiveValue() -> "RankingScore":
        r"""
        Positive Predictive Value (PPV).

        .. math::
            PPV : P \mapsto P(\{tp\} | \{fp, tp\}) = P(S=1 | \hat{Y}=c_+)

        This score is a particular case of canonical ranking score with the importance
        proportional to

        * :math:`I(tn)=0`,
        * :math:`I(fp)=1`,
        * :math:`I(fn)=0`,
        * and :math:`I(tp)=1`
          (see :cite:t:`Pierard2025Foundations`, Section A.7.3).

        The behavior of this score, in ROC, is as follows.

        .. image:: /figures/PositivePredictiveValue_in_ROC.svg

        Synonym: precision

        Returns:
            RankingScore: the score as a RankingScore object
        """
        # See :cite:t:`Pierard2025Foundations`, Section A.7.3
        importance = Importance(itn=0, ifp=1, ifn=0, itp=1)
        name = "Positive Predictive Value"
        abbreviation = "PPV"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getPrecision() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getPositivePredictiveValue`.
        """
        rs = RankingScore.getPositivePredictiveValue()
        rs.rename("Precision", "Pr")
        return rs

    @staticmethod
    def getStandardizedPositivePredictiveValue(
        priorPos: float,
    ) -> "RankingScore":
        r"""
        Returns the *Standardized Positive Predictive Value*.
        Standardized Positive Predictive Value (SPPV) is defined in :cite:t:`Heston2011Standardizing` as

        .. math::
            SPPV=\frac{ TPR }{ FPR + TPR }=\frac{ PPV  \pi_- }{ PPV ( \pi_- - \pi_+ )+ \pi_+ }

        This score is a ranking score only when the class priors are fixed, with the
        importance proportional to

        * :math:`I(tn)=0`,
        * :math:`I(fp)=\pi_+`,
        * :math:`I(fn)=0`,
        * and :math:`I(tp)=\pi_-`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            RankingScore: the score as a RankingScore object that can be used only
              on performances satisfying the constraint of fixed priors.
        """

        assert isinstance(priorPos, float)
        # The score is undefined when one of the class priors is zero, as in this case
        # either FPR or TPR is undefined. Moreover, the importance would be invalid.
        assert priorPos > 0.0  # not >=, because we would have I(fp)=I(fn)=0
        assert priorPos < 1.0  # not <=, because we would have I(tn)=I(tp)=0
        priorNeg = 1.0 - priorPos

        constraint = ConstraintFixedClassPriors(priorPos=priorPos)
        importance = Importance(itn=0, ifp=priorPos, ifn=0, itp=priorNeg)
        name = "Standardized Positive Predictive Value"
        abbreviation = "SPPV"
        return RankingScore(
            importance, constraint=constraint, name=name, abbreviation=abbreviation
        )

    @staticmethod
    def getIntersectionOverUnion() -> "RankingScore":
        r"""
        Intersection over Union (IoU).

        .. math::
            IoU : P \mapsto P(\{tp\} | \{fp, fn, tp\}) = P(S=1 | Y=c_+ \vee \hat{Y}=c_+)

        This score is a particular case of (non-canonical) ranking score with the importance
        proportional to

        * :math:`I(tn)=0`,
        * :math:`I(fp)=1`,
        * :math:`I(fn)=1`,
        * and :math:`I(tp)=1`.

        The behavior of this score, in ROC, is as follows.

        .. image:: /figures/IntersectionOverUnion_in_ROC.svg

        Synonyms: Jaccard index, Jaccard similarity coefficient, Tanimoto coefficient, similarity, critical success index (CSI), threat score.

        Returns:
            RankingScore: the score as a RankingScore object
        """
        importance = Importance(itn=0, ifp=1, ifn=1, itp=1)
        name = "Intersection over Union"
        abbreviation = "IoU"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getJaccard() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getIntersectionOverUnion`.
        """
        rs = RankingScore.getIntersectionOverUnion()
        rs.rename("Jaccard", "J")
        return rs

    @staticmethod
    def getTanimotoCoefficient() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getIntersectionOverUnion`.
        """
        rs = RankingScore.getIntersectionOverUnion()
        rs.rename("Tanimoto Coefficient", "TC")
        return rs

    @staticmethod
    def getSimilarity() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getIntersectionOverUnion`.
        """
        rs = RankingScore.getIntersectionOverUnion()
        rs.rename("Similarity")
        return rs

    @staticmethod
    def getCriticalSuccessIndex() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getIntersectionOverUnion`.
        """
        rs = RankingScore.getIntersectionOverUnion()
        rs.rename("Critical Success Index", "CSI")
        return rs

    @staticmethod
    def getThreatScore() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getIntersectionOverUnion`.
        """
        rs = RankingScore.getIntersectionOverUnion()
        rs.rename("Threat Score")
        return rs

    @staticmethod
    def getInverseIntersectionOverUnion() -> "RankingScore":
        r"""
        Inverse Intersection over Union (IoU).

        .. math::
            IoU-Inv : P \mapsto P(\{tn\} | \{tn, fp, fn\}) = P(S=1 | Y=c_- \vee \hat{Y}=c_-)

        This score is a particular case of (non-canonical) ranking score with the importance
        proportional to

        * :math:`I(tn)=1`,
        * :math:`I(fp)=1`,
        * :math:`I(fn)=1`,
        * and :math:`I(tp)=0`.

        The behavior of this score, in ROC, is as follows.

        .. image:: /figures/InverseIntersectionOverUnion_in_ROC.svg

        Synonyms: inverse Jaccard index, inverse Jaccard similarity coefficient, inverse Tanimoto coefficient, inverse similarity, inverse critical success index, inverse threat score.

        Returns:
            RankingScore: the score as a RankingScore object
        """
        importance = Importance(itn=1, ifp=1, ifn=1, itp=0)
        name = "Inverse Intersection over Union"
        abbreviation = "IoU-Inv"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getInverseJaccard() -> "RankingScore":
        """
        See :meth:`sorbetto.ranking.RankingScore.getInverseIntersectionOverUnion`.
        """
        rs = RankingScore.getInverseIntersectionOverUnion()
        rs.rename("Inverse Jaccard", "J-Inv")
        return rs

    @staticmethod
    def getF(beta=1.0) -> "RankingScore":
        r"""
        The F-score. See https://en.wikipedia.org/wiki/F-score

        .. math::
            F_\beta : P \mapsto \frac{ (1+\beta^2) P(\{tp\}) }{ 1 P(\{fp\}) + \beta^2 P(\{fn\}) + (1+\beta^2) P(\{tp\}) }

        This score is a particular case of canonical ranking score with the importance
        proportional to

        * :math:`I(tn)=0`,
        * :math:`I(fp)=1`,
        * :math:`I(fn)=\beta^2`,
        * and :math:`I(tp)=1 + \beta^2`.

        Args:
            beta (float, optional): :math:`\beta \ge 0`. Defaults to 1.0.

        Returns:
            RankingScore: the score as a RankingScore object
        """
        if not isinstance(beta, float):
            raise ValueError(f"beta must be a real number, got {beta}")
        if math.isnan(beta) or beta < 0:
            raise ValueError(f"beta must be positive, got {beta}")
        # See :cite:t:`Pierard2025Foundations`, Section A.7.3
        if math.isinf(beta):
            itn = 0
            ifp = 0
            ifn = 1
            itp = 1
            importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
            name = "F-score for β=∞"
            abbreviation = "F∞"
            symbol = r"$F_{\infty}$"
        else:
            itn = 0
            ifp = 1
            ifn = beta**2
            itp = 1 + beta**2
            importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
            name = "F-score for β={:g}".format(beta)
            abbreviation = "F{:g}".format(beta)
            symbol = "$F_{" + "{:g}".format(beta) + "}$"
        return RankingScore(
            importance, name=name, abbreviation=abbreviation, symbol=symbol
        )

    @staticmethod
    def getDiceSorensenCoefficient() -> "RankingScore":
        r"""
        See :meth:`sorbetto.ranking.RankingScore.getF` with :math:`\beta=1`.
        """
        rs = RankingScore.getF(beta=1.0)
        rs.rename("Dice-Sørensen Coefficient", "DSC")
        return rs

    @staticmethod
    def getDiceSimilarityCoefficient() -> "RankingScore":
        r"""
        See :meth:`sorbetto.ranking.RankingScore.getF` with :math:`\beta=1`.
        """
        rs = RankingScore.getF(beta=1.0)
        rs.rename("Dice Similarity Coefficient", "DSC")
        return rs

    @staticmethod
    def getZijdenbosSimilarityIndex() -> "RankingScore":
        r"""
        See :meth:`sorbetto.ranking.RankingScore.getF` with :math:`\beta=1`.
        """
        rs = RankingScore.getF(beta=1.0)
        rs.rename("Zijdenbos Similarity Index", "ZSI")
        return rs

    @staticmethod
    def getCzekanowskiBinaryIndex() -> "RankingScore":
        r"""
        See :meth:`sorbetto.ranking.RankingScore.getF` with :math:`\beta=1`.
        """
        rs = RankingScore.getF(beta=1.0)
        rs.rename("Czekanowski Binary Index", "CBI")
        return rs

    @staticmethod
    def getInverseF(beta=1.0) -> "RankingScore":
        r"""
        The inverse F-score.

        .. math::
            F_\beta-inv : P \mapsto \frac{ (1+\beta^2) P(\{tn\}) }{ 1 P(\{fn\}) + \beta^2 P(\{fp\}) + (1+\beta^2) P(\{tn\}) }

        This score is a particular case of canonical ranking score with the importance
        proportional to

        * :math:`I(tn)=1 + \beta^2`,
        * :math:`I(fp)=\beta^2`,
        * :math:`I(fn)=1`,
        * and :math:`I(tp)=0`.

        Args:
            beta (float, optional): :math:`\beta`. Defaults to 1.0.

        Returns:
            RankingScore: the score as a RankingScore object
        """
        if not isinstance(beta, float):
            raise ValueError(f"beta must be a real number, got {beta}")
        if math.isnan(beta) or beta < 0:
            raise ValueError(f"beta must be positive, got {beta}")

        if math.isinf(beta):
            itn = 1
            ifp = 1
            ifn = 0
            itp = 0
            importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
            name = "Inverse F-score for β=∞"
            abbreviation = "F∞-Inv"
            symbol = r"$F_{\infty}$-Inv"
        else:
            itn = 1 + beta**2
            ifp = beta**2
            ifn = 1
            itp = 0
            importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
            name = "Inverse F-score for β={:g}".format(beta)
            abbreviation = "F{:g}-Inv".format(beta)
            symbol = "$F_{" + "{:g}".format(beta) + "}$-Inv"
        return RankingScore(
            importance, name=name, abbreviation=abbreviation, symbol=symbol
        )

    @staticmethod
    def getAccuracy() -> "RankingScore":
        r"""
        Accuracy (A).

        .. math::
            A : P \mapsto P(\{tn, tp\}) = P(S=1)

        This score is a particular case of canonical ranking score with the importance
        proportional to

        * :math:`I(tn)=1`,
        * :math:`I(fp)=1`,
        * :math:`I(fn)=1`,
        * and :math:`I(tp)=1` (see :cite:t:`Pierard2025Foundations`, Section A.7.3).

        The behavior of this score, in ROC, is as follows.

        .. image:: /figures/Accuracy_in_ROC.svg

        Returns:
            RankingScore: the score as a RankingScore object
        """
        # See :cite:t:`Pierard2025Foundations`, Section A.7.3
        importance = Importance(itn=1, ifp=1, ifn=1, itp=1)
        name = "Accuracy"
        abbreviation = "A"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getSimilarityCoefficientsS(theta: float) -> "RankingScore":
        r"""
        Similarity coefficients of the family :math:`S_\theta`, with :math:`\theta > 0`
        were defined in :cite:t:`Gower1986Metric` as

        .. math::
            S_\theta : P \mapsto \frac{ P(\{tn,tp\}) }{ P(\{tn,tp\}) + \theta P(\{fp,fn\}) }

        These scores are a particular case of (non-canonical, unless :math:`\theta=1`,
        in which case it is the accuracy) ranking score with the importance proportional to

        * :math:`I(tn)=1`,
        * :math:`I(fp)=\theta`,
        * :math:`I(fn)=\theta`,
        * and :math:`I(tp)=1`.

        See :cite:t:`Gower1986Metric` and :cite:t:`Pierard2024TheTile-arxiv`, Section 4.2.

        Args:
            theta (float): the parameter :math:`\theta > 0`

        Returns:
            RankingScore: the score as a RankingScore object
        """
        assert isinstance(theta, float)
        # With theta=0, the score would be equal to 1 wherever it is defined, which is
        # useless to establish a ranking. Moreover, the importance would be invalid.
        assert theta > 0.0  # not >=, because we would have I(fp)=I(fn)=0

        itn = 1.0
        ifp = theta
        ifn = theta
        itp = 1.0
        importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
        name = "Similarity Coefficients S({:g})".format(theta)
        abbreviation = "$S_{" + "{:g}".format(theta) + "}$"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    @staticmethod
    def getSimilarityCoefficientsT(theta: float) -> "RankingScore":
        r"""
        Similarity coefficients of the family :math:`T_\theta`, with :math:`\theta > 0`
        were defined in :cite:t:`Gower1986Metric` as

        .. math::
            T_\theta : P \mapsto \frac{ P(\{tp\}) }{ P(\{tp\}) + \theta P(\{fp,fn\}) }

        These scores are a particular case of (non-canonical, unless :math:`\theta=\frac12`,
        in which case it is the F1 score) ranking score with the importance proportional to

        * :math:`I(tn)=0`,
        * :math:`I(fp)=\theta`,
        * :math:`I(fn)=\theta`,
        * and :math:`I(tp)=1`.

        See :cite:t:`Gower1986Metric` and :cite:t:`Pierard2024TheTile-arxiv`, Section 4.2.

        Args:
            theta (float): the parameter :math:`\theta > 0`

        Returns:
            RankingScore: the score as a RankingScore object
        """
        assert isinstance(theta, float)
        # With theta=0, the score would be equal to 1 wherever it is defined, which is
        # useless to establish a ranking. Moreover, the importance would be invalid.
        assert theta > 0.0  # not >=, because we would have I(fp)=I(fn)=0

        itn = 0.0
        ifp = theta
        ifn = theta
        itp = 1.0
        importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
        name = "Similarity Coefficients T({:g})".format(theta)
        abbreviation = "$T_{" + "{:g}".format(theta) + "}$"
        return RankingScore(importance, name=name, abbreviation=abbreviation)

    # @staticmethod
    # def getMatchingCoefficient() -> "RankingScore":
    #     # SimpleMatchingCoefficient ??? Same as Jaccard ???
    #     rs = RankingScore.getAccuracy()
    #     rs.rename("MC")
    #     return rs

    # WARNING: In Flach2003TheGeometry, the skew-insensitive version has been
    # established only for beta=1. We could do it also for any beta, but in
    # that case, it is not anymore ( 2 TPR ) / ( TPR + FPR + 1 ), and not
    # anymore a score introduced in cite:t:`Flach2003TheGeometry`. So,
    # for now, we implement only the beta=1 case.
    @staticmethod
    def getSkewInsensitiveVersionOfF1(priorPos: float) -> "RankingScore":
        r"""
        The skew-insensitive version of :math:`F_1`,
        defined in :cite:t:`Flach2003TheGeometry`.

        .. math::
            SIVF = \frac{ 2 TPR }{ TPR + FPR + 1 }

        This score is clearly undefined when one of the class priors is zero,
        as in this case either FPR or TPR is undefined.

        When used on performances with the class priors, for the negative and positive
        classes of :math:`P(Y=c_-)=\pi_-` and :math:`P(Y=c_+)=\pi_+`, respectively,
        this score becomes a particular case of (non-canonical, unless :math:`\pi_- = \pi_+`,
        in which case it is the F1 score) ranking score with the importance proportional to

        * :math:`I(tn)=0`,
        * :math:`I(fp)=\pi_+`,
        * :math:`I(fn)=\pi_-`,
        * and :math:`I(tp)=2 \pi_-`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            RankingScore: the score as a RankingScore object that can be used only
              on performances satisfying the constraint of fixed priors.
        """
        # The argument `priorPos` is checked in the constructor of the constraint.
        constraint = ConstraintFixedClassPriors(priorPos=priorPos)
        # But the check performed over there allows priors to be zero.
        # So we need more checks.
        priorNeg = 1.0 - priorPos

        # FIXME return NaN or raise ValueError if one of the priors is zero?
        assert priorNeg != 0.0
        assert priorPos != 0.0

        # SIVF = ( 2 TPR ) / ( TPR + FPR + 1 )
        #      = ( 2 TPR ) / ( FPR + FNR + 2 TPR )
        #      = ( 2 PTP/priorPos ) / ( PFP/priorNeg + PFN/priorPos + 2 PTP/priorPos )
        #      = ( 2 PTP*priorNeg ) / ( PFP*priorPos + PFN*priorNeg + 2 PTP*priorNeg )

        itn = 0.0
        ifp = priorPos
        ifn = priorNeg
        itp = 2.0 * priorNeg
        importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
        name = "Skew-Insensitive Version of F"
        abbreviation = "SIVF"
        return RankingScore(
            importance, constraint=constraint, name=name, abbreviation=abbreviation
        )

    @staticmethod
    def getMacroAveragedRecall(
        priorPos: float, weightClassPos: float = 0.5
    ) -> "RankingScore":
        r"""
        The macro-averaged recall, with a weighted arithmetic mean, is defined as

        .. math::
            mRe = \lambda_- Re_- + \lambda_+ Re_+

        where :math:`Re_-` is the recall of the negative class (:math:`Re_- = TNR`),
        :math:`Re_+` is the recall of the positive class (:math:`Re_+ = TPR`),
        and :math:`(\lambda_-, \lambda_+)` are the class weights such that
        :math:`\lambda_- \ge 0`, :math:`\lambda_+ \ge 0`, :math:`\lambda_- + \lambda_+ = 1`.
        This score is clearly undefined when one of the class priors is zero,
        as in this case either :math:`Re_-` or :math:`Re_+` is undefined.

        When used on performances with the class priors, for the negative and positive
        classes of :math:`P(Y=c_-)=\pi_-` and :math:`P(Y=c_+)=\pi_+`, respectively,
        this score becomes a particular case of canonical ranking score with the
        importance proportional to

        * :math:`I(tn) = I(fp) = \frac{ \lambda_- }{ \pi_- }`
        * and :math:`I(fn) = I(tp) = \frac{ \lambda_+ }{ \pi_+ }`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.
            weightClassPos (float, optional): The weight for the positive class, :math:`\lambda_+\in[0,1]`. Defaults to 0.5.

        Returns:
            RankingScore: the score as a RankingScore object that can be used only
              on performances satisfying the constraint of fixed priors.
        """
        # The argument `priorPos` is checked in the constructor of the constraint.
        constraint = ConstraintFixedClassPriors(priorPos=priorPos)
        # But the check performed over there allows priors to be zero.
        # So we need more checks.
        priorNeg = 1.0 - priorPos
        assert priorNeg != 0.0
        assert priorPos != 0.0

        assert isinstance(weightClassPos, float)
        assert weightClassPos >= 0.0
        assert weightClassPos <= 1.0
        weightClassNeg = 1.0 - weightClassPos

        # macroRecall
        #    = wNeg TNR + wPos TPR
        #    = wNeg PTN/priorNeg + wPos PTP/priorPos
        #    = (wNeg/priorNeg) PTN + (wPos/priorPos) PTP
        #    = [ (wNeg/priorNeg) PTN + (wPos/priorPos) PTP ] / [ wNeg + wPos ]
        #    = [ (wNeg/priorNeg) PTN + (wPos/priorPos) PTP ] / [ wNeg (PTN+PFP)/priorNeg + wPos (PFN+PTP)/priorPos ]
        #    = [ (wNeg/priorNeg) PTN + (wPos/priorPos) PTP ] / [ (wNeg/priorNeg) PTN + (wNeg/priorNeg) PFP + (wPos/priorPos) PFN + (wPos/priorPos) PTP ]

        itn = ifp = weightClassNeg / priorNeg
        ifn = itp = weightClassPos / priorPos
        importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
        if weightClassPos == 0.5:
            name = "Arithmetically Macro-Averaged Recall"
            abbreviation = "mRe"
        else:
            name = "{:g} Re_- + {:g} Re_+".format(weightClassNeg, weightClassPos)
            abbreviation = "wmRe"
        return RankingScore(
            importance, constraint=constraint, name=name, abbreviation=abbreviation
        )

    @staticmethod
    def getWeightedAccuracy(priorPos: float, weightClassPos: float) -> "RankingScore":
        r"""
        The weighted accuracy is defined as

        .. math::
            WA = \lambda_- TNR + \lambda_+ TPR

        with :math:`\lambda_- \ge 0`, :math:`\lambda_+ \ge 0`, :math:`\lambda_- + \lambda_+ = 1`.
        This score is clearly undefined when one of the class priors is zero,
        as in this case either TNR or TPR is undefined.

        When used on performances with the class priors, for the negative and positive
        classes of :math:`P(Y=c_-)=\pi_-` and :math:`P(Y=c_+)=\pi_+`, respectively,
        this score becomes a particular case of canonical ranking score with the
        importance proportional to

        * :math:`I(tn) = I(fp) = \frac{ \lambda_- }{ \pi_- }`
        * and :math:`I(fn) = I(tp) = \frac{ \lambda_+ }{ \pi_+ }`.

        See :cite:t:`Pierard2024TheTile-arxiv`, Section A.3.4.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.
            weightClassPos (float): The weight for the positive class, :math:`\lambda_+\in[0,1]`.

        Returns:
            RankingScore: the score as a RankingScore object that can be used only
              on performances satisfying the constraint of fixed priors.
        """
        rs = RankingScore.getMacroAveragedRecall(priorPos, weightClassPos)
        if weightClassPos == priorPos:
            name = "Accuracy"
            abbreviation = "A"
        else:
            name = "Weighted Accuracy ({:g})".format(weightClassPos)
            abbreviation = "WA"
        rs.rename(name, abbreviation)
        return rs

    @staticmethod
    def getBalancedAccuracy(priorPos: float) -> "RankingScore":
        r"""
        The balanced accuracy (:math:`BA`).

        .. math::
            BA = \frac12 TNR + \frac12 TPR

        See :meth:`sorbetto.ranking.RankingScore.getMacroAveragedRecall`

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            RankingScore: the score as a RankingScore object that can be used only
              on performances satisfying the constraint of fixed priors.

        References:
            :cite:t:`Brodersen2010TheBalanced`
        """
        # See :cite:t:`Pierard2025Foundations`, Section A.7.4
        rs = RankingScore.getMacroAveragedRecall(priorPos, weightClassPos=0.5)
        if priorPos == 0.5:
            name = "Accuracy"
            abbreviation = "A"
        else:
            name = "Balanced Accuracy"
            abbreviation = "BA"
        rs.rename(name, abbreviation)
        return rs

    @staticmethod
    def getMacroAveragedPrecision(
        ratePos: float, weightClassPos: float = 0.5
    ) -> "RankingScore":
        r"""
        The macro-averaged precision, with a weighted arithmetic mean, is defined as

        .. math::
            mPr = \lambda_- Pr_- + \lambda_+ Pr_+

        where :math:`Pr_-` is the precision of the negative class (:math:`Pr_- = NPV`),
        :math:`Pr_+` is the precision of the positive class (:math:`Pr_+ = PPV`),
        and :math:`(\lambda_-, \lambda_+)` are the class weights such that
        :math:`\lambda_- \ge 0`, :math:`\lambda_+ \ge 0`, :math:`\lambda_- + \lambda_+ = 1`.
        This score is clearly undefined when one of the class prediction rates is zero,
        as in this case either :math:`Pr_-` or :math:`Pr_+` is undefined.

        When used on performances with the class prediction rates, for the negative and positive
        classes of :math:`P(\hat{Y}=c_-)=\tau_-` and :math:`P(\hat{Y}=c_+)=\tau_+`, respectively,
        this score becomes a particular case of canonical ranking score with the
        importance proportional to

        * :math:`I(tn) = I(fn) = \frac{ \lambda_- }{ \tau_- }`
        * and :math:`I(fp) = I(tp) = \frac{ \lambda_+ }{ \tau_+ }`.

        Args:
            ratePos (float): The prediction rate of the positive class, :math:`\tau_+\in(0,1)`.
            weightClassPos (float, optional): The weight for the positive class, :math:`\lambda_+\in[0,1]`. Defaults to 0.5.

        Returns:
            RankingScore: the score as a RankingScore object that can be used only
              on performances satisfying the constraint of fixed prediction rates.
        """
        # The argument `ratePos` is checked in the constructor of the constraint.
        constraint = ConstraintFixedPredictionRates(ratePos=ratePos)
        # But the check performed over there allows prediction rates to be zero.
        # So we need more checks.
        rateNeg = 1.0 - ratePos
        assert rateNeg != 0.0
        assert ratePos != 0.0

        assert isinstance(weightClassPos, float)
        assert weightClassPos >= 0.0
        assert weightClassPos <= 1.0
        weightClassNeg = 1.0 - weightClassPos

        # macroPrecision
        #    = wNeg NPV + wPos PPV
        #    = wNeg PTN/rateNeg + wPos PTP/ratePos
        #    = (wNeg/rateNeg) PTN + (wPos/ratePos) PTP
        #    = [ (wNeg/rateNeg) PTN + (wPos/ratePos) PTP ] / [ wNeg + wPos ]
        #    = [ (wNeg/rateNeg) PTN + (wPos/ratePos) PTP ] / [ wNeg (PTN+PFN)/rateNeg + wPos (PFP+PTP)/ratePos ]
        #    = [ (wNeg/rateNeg) PTN + (wPos/ratePos) PTP ] / [ (wNeg/rateNeg) PTN + (wPos/ratePos) PFP + (wNeg/rateNeg) PFN + (wPos/ratePos) PTP ]

        itn = ifn = weightClassNeg / rateNeg
        ifp = itp = weightClassPos / ratePos
        importance = Importance(itn=itn, ifp=ifp, ifn=ifn, itp=itp)
        if weightClassPos == 0.5:
            name = "Arithmetically Macro-Averaged Precision"
            abbreviation = "mPr"
        else:
            name = "{:g} Pr_- + {:g} Pr_+".format(weightClassNeg, weightClassPos)
            abbreviation = "wmPr"
        return RankingScore(
            importance, constraint=constraint, name=name, abbreviation=abbreviation
        )

    def __str__(self) -> str:
        return (
            f"Ranking Score: {self.longLabel} with importance {str(self._importance)}"
        )

    def __eq__(self, other):
        """
        Two ranking scores are equal if and only if the importance values
        associated to both are proportional.
        """
        if isinstance(other, RankingScore):
            self_itn = self.importance.itn
            self_ifp = self.importance.ifp
            self_ifn = self.importance.ifn
            self_itp = self.importance.itp
            self_i_sum = self_itn + self_ifp + self_ifn + self_itp

            other_itn = other.importance.itn
            other_ifp = other.importance.ifp
            other_ifn = other.importance.ifn
            other_itp = other.importance.itp
            i_sum = other_itn + other_ifp + other_ifn + other_itp
            other_itn *= self_i_sum / i_sum
            other_ifp *= self_i_sum / i_sum
            other_ifn *= self_i_sum / i_sum
            other_itp *= self_i_sum / i_sum

            comparison = Importance(other_itn, other_ifp, other_ifn, other_itp)

            return self._importance == comparison

        else:
            return NotImplemented
