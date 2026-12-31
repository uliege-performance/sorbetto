# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Callable

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sorbetto.core.matplotlib_utils import _drawValuesInROC, _setupROC
from sorbetto.importance import Importance
from sorbetto.math import (
    AbstractFunction,
    LinearFractionalTransformation,
    LinearTransformation,
)
from sorbetto.performance import (
    AbstractScore,
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    AbstractDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import (
    AbstractOperationOnTwoClassClassificationPerformances,
)

from ._composition_with_operation import (
    composeRankingScoreWithOperation,
    composeWithLinearTransformation,
)
from ._ranking_score import (
    RankingScore,
    _checkConstraintOnDistribution,
    _getMessageConstraintNotSatisfied,
)


def _parsePriorOrRate(
    priorPos: float | None, ratePos: float | None
) -> tuple[float, float, ConstraintFixedClassPriors | ConstraintFixedPredictionRates]:
    """
    Checks that exactly one argument is given, and that it is in (0,1).

    Returns:
        tuple: the value for the negative class, the value for the positive class, and the
            corresponding constraint on performances.
    """
    if priorPos is None and ratePos is None:
        raise RuntimeError("You should specify either ratePos or priorPos.")
    if priorPos is not None and ratePos is not None:
        raise RuntimeError("You should not specify both ratePos and priorPos.")
    if priorPos is not None:
        assert isinstance(priorPos, float)
        assert 0.0 < priorPos < 1.0
        return 1.0 - priorPos, priorPos, ConstraintFixedClassPriors(priorPos)
    assert isinstance(ratePos, float)
    assert 0.0 < ratePos < 1.0
    return 1.0 - ratePos, ratePos, ConstraintFixedPredictionRates(ratePos)


class TransformedRankingScore(AbstractScore):
    r"""
    A score :math:`X` that is a transformation of a ranking score :math:`R_I`:

    .. math::
        X = f \circ R_I

    where the transformation :math:`f` is any real function of one real variable, given by a
    :class:`sorbetto.math.AbstractFunction`. The score :math:`X` is undefined when either
    :math:`R_I` is undefined or :math:`f` is undefined for the value of :math:`R_I`.

    **Performance ordering.** When :math:`f` is strictly increasing on :math:`[0,1]`, the
    performance ordering induced by :math:`X` is the same as the one induced by :math:`R_I`.
    See :meth:`inducesSamePerformanceOrdering`. When :math:`f` is strictly decreasing on
    :math:`[0,1]`, it is the inverse one: the lower the value of :math:`X`, the better. See
    :meth:`inducesInversePerformanceOrdering`. This is, for example, the case of the false
    positive rate. Such a score should not be used directly to rank. For the other
    transformations, the ordering is neither the same nor the inverse one.

    **Constraint on performances.** Some scores are transformations of ranking
    scores only for the performances that satisfy a constraint, for example when the class
    priors are fixed. In this case, the score can be used only on these performances.

    This class has a static method for each score that is known, in Sorbetto, to be a linear
    transformation of a ranking score:

    * without constraint: Bennett's :math:`S`, the error rate, FPR, FNR, FOR, FDR, and the
      Jaccard distance;
    * for fixed class priors: Youden's :math:`J` and its synonyms;
    * for fixed prediction rates: the markedness and its synonym;
    * for either fixed class priors or fixed prediction rates: PTN, PFP, PFN, PTP, the
      determinant of the normalized confusion matrix, Cohen's :math:`\kappa` and its
      generalization to some other ranking scores, and the equitable threat score.

    There is also a static method for the likelihood ratios, NLR and PLR, for fixed class
    priors. They are linear fractional transformations of ranking scores. They cannot be linear
    ones, because they are not bounded, contrary to all linear transformations of ranking
    scores. In all formulas,
    :math:`\pi_-` and :math:`\pi_+` are the class priors, and :math:`\tau_-` and
    :math:`\tau_+` are the prediction rates.
    """

    class CDF(AbstractFunction):
        r"""
        The cumulative distribution function (CDF) of a transformed ranking score
        :math:`X = f \circ R_I`, for the performances :math:`P` that follow a given distribution:

        .. math::
            F_X : \mathbb{R} \rightarrow [0,1] : x \mapsto \Pr[ X(P) \le x ]

        It is computed with the one of the ranking score, :math:`F_{R_I}`, see
        :class:`sorbetto.ranking.RankingScore.CDF`. For the values :math:`x` that can be taken by
        :math:`X`:

        * when :math:`f` is strictly increasing, :math:`F_X(x) = F_{R_I}(f^{-1}(x))`;
        * when :math:`f` is strictly decreasing, :math:`F_X(x) = 1 - F_{R_I}(f^{-1}(x))`.

        When either :math:`f` or :math:`R_I` is constant, so is :math:`X`, and :math:`F_X` is a
        step. The other transformations are not supported.

        The performances for which the score is undefined are ignored: the probability is
        conditional on the score being defined.
        """

        def __init__(
            self,
            transformedRankingScore: "TransformedRankingScore",
            distribution: AbstractDistributionOfTwoClassClassificationPerformances,
        ):
            """
            Args:
                transformedRankingScore (TransformedRankingScore): The score.
                distribution (AbstractDistributionOfTwoClassClassificationPerformances): The
                    distribution of the performances.

            Raises:
                TypeError: if an argument has a wrong type.
                ValueError: if the score is undefined for all the performances of the
                    distribution, or if it has a constraint (fixed class priors or fixed
                    prediction rates) that they do not satisfy. The constraints of other types
                    are not checked.
                NotImplementedError: if the transformation is neither constant, nor continuous
                    and strictly monotonic on the open interval (0,1).
            """
            if not isinstance(transformedRankingScore, TransformedRankingScore):
                raise TypeError(
                    "transformedRankingScore must be an instance of TransformedRankingScore, "
                    f"got {type(transformedRankingScore)}"
                )
            score = transformedRankingScore
            self._score = score
            # This also checks the type of the distribution.
            self._cdf = score.rankingScore.getCDF(distribution)
            _checkConstraintOnDistribution(score, distribution)

            transformation = score.transformation
            self._constant: float | None = None
            if self._cdf._constant is not None:
                self._constant = score._transform(self._cdf._constant)
            elif transformation.isConstant(0.0, 1.0):
                # The function can be undefined at one point: its pole.
                self._constant = score._transform(0.5)
                if math.isnan(self._constant):
                    self._constant = score._transform(0.25)
            if self._constant is not None:
                if math.isnan(self._constant):
                    raise ValueError(
                        f"The score '{score.name}' is undefined for all the performances of "
                        f"the distribution '{distribution.name}'."
                    )
            else:
                self._isIncreasing = transformation.isStrictlyIncreasing(0.0, 1.0)
                if not (
                    transformation.isContinuous(0.0, 1.0)
                    and transformation.isStrictlyMonotonic(0.0, 1.0)
                ):
                    raise NotImplementedError(
                        "The cumulative distribution function is implemented only when the "
                        "transformation is either constant, or continuous and strictly "
                        f"monotonic on (0,1). This is not the case for the score '{score.name}'."
                    )
                limits = self._getLimit(0.0), self._getLimit(1.0)
                self._min, self._max = min(limits), max(limits)

            AbstractFunction.__init__(
                self,
                f"CDF of the score '{score.name}' for the distribution "
                f"'{distribution.name}'",
            )

        def _getLimit(self, bound: float) -> float:
            """
            Gives the limit of the transformation at 0 (from the right) or 1 (from the left).
            """
            value = self._score._transform(bound)
            if math.isnan(value):
                # We assume that the transformation is undefined there because it is unbounded.
                # This is the case for linear fractional transformations and for logarithms.
                return math.inf if self._isIncreasing == (bound == 1.0) else -math.inf
            # The transformation can be discontinuous at the bound.
            near = self._score._transform(abs(bound - 1e-15))
            if math.isclose(value, near, rel_tol=1e-6, abs_tol=1e-6):
                return value
            return near

        @property
        def transformedRankingScore(self) -> "TransformedRankingScore":
            """
            The score.
            """
            return self._score

        @property
        def distribution(
            self,
        ) -> AbstractDistributionOfTwoClassClassificationPerformances:
            """
            The distribution of the performances.
            """
            return self._cdf.distribution

        def __call__(self, x: float) -> float:
            """
            Computes the probability that the value taken by the score is less than or equal to a
            threshold.

            Args:
                x (float): The threshold. It can be infinite.

            Returns:
                float: The probability, or NaN if the threshold is NaN.
            """
            assert isinstance(x, float)
            if math.isnan(x):
                return math.nan
            if self._constant is not None:
                return 1.0 if x >= self._constant else 0.0
            # The probability that the score takes any given value is zero.
            if x <= self._min:
                return 0.0
            if x >= self._max:
                return 1.0

            # We need the value of the ranking score for which the score is x. We look for it by
            # bisection, as this works for all transformations that are continuous and strictly
            # monotonic. After 53 iterations, the precision is the one of the floats close to 1.
            low, hi = 0.0, 1.0
            for _ in range(53):
                middle = 0.5 * (low + hi)
                if (self._score._transform(middle) <= x) == self._isIncreasing:
                    low = middle
                else:
                    hi = middle
            probability = self._cdf(0.5 * (low + hi))
            return probability if self._isIncreasing else 1.0 - probability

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
            is the same as for :class:`sorbetto.ranking.RankingScore.CDF`.
            """
            self._checkInterval(low, hi)
            if self._constant is not None:
                # There is a step at the value of the score.
                return not (low < self._constant < hi)
            return hi <= self._min or low >= self._max

        def isStrictlyIncreasing(
            self, low: float = -math.inf, hi: float = math.inf
        ) -> bool:
            r"""
            Tests if the function is strictly increasing on the open interval :math:`(low,hi)`.
            This is the case when the score is not constant and can take all the values in this
            interval. See :meth:`sorbetto.math.AbstractFunction.isStrictlyIncreasing`. The
            assumption about the distribution is the same as for
            :class:`sorbetto.ranking.RankingScore.CDF`.
            """
            self._checkInterval(low, hi)
            if self._constant is not None:
                return False
            return low >= self._min and hi <= self._max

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
            Tests if the function is continuous on an open interval. This is the case, unless the
            score is constant: there is a step at its value. See
            :meth:`sorbetto.math.AbstractFunction.isContinuous`. The assumption about the
            distribution is the same as for :class:`sorbetto.ranking.RankingScore.CDF`.
            """
            self._checkInterval(low, hi)
            return self._constant is None or not (low < self._constant < hi)

    def __init__(
        self,
        rankingScore: RankingScore,
        transformation: AbstractFunction,
        constraint: Callable[[TwoClassClassificationPerformance], bool] | None = None,
        name: str | None = None,
        abbreviation: str | None = None,
        symbol: str | None = None,
    ):
        r"""
        Args:
            rankingScore (RankingScore): The ranking score, :math:`R_I`.
            transformation (AbstractFunction): The transformation, :math:`f`, that is
                applied to the values of the ranking score.
            constraint (callable, optional): The constraint on the performances for which
                the score can be used. Must take a TwoClassClassificationPerformance as
                input, and return a bool. Defaults to None, in which case it is the
                constraint of `rankingScore`, if any.
            name (str | None, optional): full name of the score. Defaults to None.
            abbreviation (str | None, optional): short name of the score.
                Defaults to None.
            symbol (str | None, optional): symbol used to represent the score.
                Defaults to None.

        Raises:
            TypeError: if an argument is not of the expected type.
            ValueError: if `constraint` is different from the constraint of `rankingScore`.
        """
        if not isinstance(rankingScore, RankingScore):
            raise TypeError(
                f"rankingScore must be an instance of RankingScore, got {type(rankingScore)}"
            )
        if not isinstance(transformation, AbstractFunction):
            raise TypeError(
                "transformation must be an instance of AbstractFunction, "
                f"got {type(transformation)}"
            )
        if constraint is None:
            constraint = rankingScore.constraint
        elif not callable(constraint):
            raise TypeError(f"constraint must be a callable, got {type(constraint)}")
        elif (
            rankingScore.constraint is not None
            and rankingScore.constraint != constraint
        ):
            raise ValueError(
                f"The constraint ({constraint}) is different from the one of the ranking "
                f"score ({rankingScore.constraint})."
            )

        self._rankingScore = rankingScore
        self._transformation = transformation
        self._constraint = constraint

        AbstractScore.__init__(
            self,
            f"{transformation.name} of [{rankingScore.name}]",
            None,
            None,
            name,
            abbreviation,
            symbol,
        )

    @property
    def rankingScore(self) -> RankingScore:
        """
        The ranking score that is transformed, :math:`R_I`.
        """
        return self._rankingScore

    @property
    def transformation(self) -> AbstractFunction:
        """
        The transformation that is applied to the values of the ranking score, :math:`f`.
        """
        return self._transformation

    @property
    def constraint(self) -> Callable[[TwoClassClassificationPerformance], bool] | None:
        """
        The constraint on the performances for which this score can be used.
        """
        return self._constraint

    def _transform(self, value: float) -> float:
        """
        Applies the transformation to a value of the ranking score. The result is NaN when
        the value is NaN, or when the transformation is undefined for it.
        """
        if math.isnan(value):
            return math.nan
        try:
            return self._transformation(value)
        except (ZeroDivisionError, ValueError):
            # This is how Python signals, for example, 1.0 / 0.0 and math.log(0.0).
            return math.nan

    def _isMonotonicAtBounds(self, increasing: bool) -> bool:
        """
        Tests if a transformation that is known to be strictly monotonic on the open interval
        (0,1) is also strictly monotonic on the closed interval [0,1].
        """
        # The bounds need a separate test, because the methods of AbstractFunction are about
        # open intervals, while the ranking scores take the values 0 and 1. As the function is
        # strictly monotonic inside, the only possible problems are that it is undefined at a
        # bound, or that it jumps there in the wrong direction. We compare the value at each
        # bound with the one at a point that is close to it. The tolerance is only there for
        # the rounding errors.
        epsilon = 1e-9
        for x1, x2 in ((0.0, epsilon), (1.0 - epsilon, 1.0)):
            y1 = self._transform(x1)
            y2 = self._transform(x2)
            if math.isnan(y1) or math.isnan(y2):
                return False
            if math.isclose(y1, y2, rel_tol=1e-12):
                continue
            if (y1 < y2) != increasing:
                return False
        return True

    def inducesSamePerformanceOrdering(self) -> bool:
        r"""
        Tells if this score induces the same performance ordering as the original ranking
        score, :math:`R_I`, on the performances that satisfy the constraint of this score, if
        any.

        This is the case when the transformation is defined and strictly increasing on
        :math:`[0,1]`, which is the interval of the values taken by the ranking scores. What
        happens out of this interval does not matter. The result is False if the
        transformation is undefined for either 0 or 1, because the performances with this
        value of :math:`R_I` are then not comparable with the other ones.

        Returns:
            bool: True if the two performance orderings are the same, False otherwise.
        """
        return self._transformation.isStrictlyIncreasing(
            0.0, 1.0
        ) and self._isMonotonicAtBounds(increasing=True)

    def inducesInversePerformanceOrdering(self) -> bool:
        r"""
        Tells if this score induces the inverse (also called dual, or converse) of the
        performance ordering induced by the original ranking score, :math:`R_I`, on the
        performances that satisfy the constraint of this score, if any. In this case, the
        lower the value of this score, the better.

        This is the case when the transformation is defined and strictly decreasing on
        :math:`[0,1]`. See :meth:`inducesSamePerformanceOrdering` for the role of this interval
        and of its bounds.

        Returns:
            bool: True if the performance ordering is the inverse one, False otherwise.
        """
        return self._transformation.isStrictlyDecreasing(
            0.0, 1.0
        ) and self._isMonotonicAtBounds(increasing=False)

    def __call__(self, performance: TwoClassClassificationPerformance) -> float:
        """
        Computes the value taken by this score for a performance.

        Args:
            performance (TwoClassClassificationPerformance): The performance.

        Raises:
            ValueError: if the performance does not satisfy the constraint of this score.
                The computed value would be meaningless.

        Returns:
            float: The value of the score, or NaN when it is undefined.
        """
        if self._constraint is not None and not self._constraint(performance):
            raise ValueError(
                _getMessageConstraintNotSatisfied(
                    self.name, self._constraint, performance
                )
            )
        return self._transform(self._rankingScore(performance))

    def composeWithOperation(
        self,
        operation: AbstractOperationOnTwoClassClassificationPerformances,
        name: str | None = None,
    ) -> "TransformedRankingScore":
        r"""
        Computes the score :math:`X \circ operation`, that is the score whose value for a
        performance :math:`P` is :math:`X(operation(P))`. As :math:`X = f \circ R_I`, we have
        :math:`X \circ operation = f \circ ( R_I \circ operation )`.

        See :meth:`sorbetto.ranking.RankingScore.composeWithOperation` for the supported
        operations and for the constraint of the result.

        Args:
            operation (AbstractOperationOnTwoClassClassificationPerformances): The operation,
                that is applied to the performance before the score.
            name (str | None, optional): The name of the result. Defaults to None, in which
                case it is built from the names of the score and of the operation.

        Raises:
            TypeError: if `operation` is not an operation on performances.
            NotImplementedError: if the operation is neither linear nor a filtering.
            ValueError: if the result is not a transformation of a ranking score, or if the
                constraint of this score is never satisfied after the operation.

        Returns:
            TransformedRankingScore: The score :math:`X \circ operation`.
        """
        # The constraint of this score includes the one of the ranking score.
        importance, linear, constraint = composeRankingScoreWithOperation(
            self._rankingScore.importance, self._constraint, operation
        )
        transformation = self._transformation
        if linear is not None:
            transformation = composeWithLinearTransformation(transformation, linear)
        if name is None:
            name = f"{self.name} after {operation.name}"
        return TransformedRankingScore(
            RankingScore(importance, constraint), transformation, name=name
        )

    def getCDF(
        self, distribution: AbstractDistributionOfTwoClassClassificationPerformances
    ) -> "TransformedRankingScore.CDF":
        """
        Returns the cumulative distribution function of this score, for the performances that
        follow a given distribution. See :class:`TransformedRankingScore.CDF`.

        Args:
            distribution (AbstractDistributionOfTwoClassClassificationPerformances): The
                distribution of the performances.

        Raises:
            ValueError: if this score is undefined for all the performances of the distribution,
                or has a constraint that they do not satisfy.
            NotImplementedError: if the transformation is neither constant, nor continuous and
                strictly monotonic on the open interval (0,1).

        Returns:
            TransformedRankingScore.CDF: The cumulative distribution function.
        """
        return TransformedRankingScore.CDF(self, distribution)

    # How to draw the values in ROC. The children classes can change this.
    _COLORMAP_IN_ROC = "bone"
    _COLOR_ISO_VALUE_LINES_IN_ROC = "cornflowerblue"

    def _getBoundsInROC(self) -> tuple[float, float]:
        """
        Gives the values of the score for the first and last colors, when it is drawn in ROC.
        """
        values = np.array(
            [self._transform(x) for x in np.linspace(0, 1, 1001).tolist()]
        )
        if not np.all(np.isfinite(values)):
            # For example, the likelihood ratios are unbounded. So, we ignore the extreme
            # values of the ranking score.
            values = values[50:-50]
            values = values[np.isfinite(values)]
            if len(values) == 0:
                return 0.0, 1.0
        vmin, vmax = float(np.min(values)), float(np.max(values))
        if math.isclose(vmin, vmax, abs_tol=1e-9):
            return vmin - 0.5, vmax + 0.5
        return vmin, vmax

    def drawInROC(
        self,
        fig: Figure,
        ax: Axes,
        priorPos: float | None = None,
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
        Displays the score in the ROC space, for given class priors.
        See https://en.wikipedia.org/wiki/Receiver_operating_characteristic

        The colors cover all the values that the score can take, unless it is unbounded or
        undefined for some values of the ranking score. In this case, the lowest and highest 5%
        of the values of the ranking score are ignored to choose the colors.

        Args:
            fig (Figure): The matplotlib.pyplot Figure to use for drawing.
            ax (Axes): The matplotlib.pyplot Axes to use for drawing.
            priorPos (float | None, optional): prior of the positive class
                :math:`\pi_+ \in (0,1)`. Defaults to None, in which case it is given by the
                constraint of this score, that must be for fixed class priors.
            resolution (int, optional): number of values of FPR and of TPR for which the score
                is computed. Defaults to 1001.
            show_values_map (bool, optional): show values map. Defaults to True.
            show_iso_value_lines (bool, optional): show iso value lines. Defaults to True.
            show_colorbar (bool, optional): show the colorbar. Defaults to True.
            show_no_skills (bool, optional): show the diagonal on which the performances are
                non-informative. Defaults to True.
            show_priors (bool, optional): show the priors point in ROC. Defaults to True.
            show_unbiased (bool, optional): show unbiased point in ROC. Defaults to True.
            show_opposite_unbiased (bool, optional): show opposite unbiased point in ROC. Defaults to True.

        Raises:
            ValueError: if `priorPos` is None and this score is not for fixed class priors, if
                `priorPos` is not the prior for which this score can be used, or if this score
                has another type of constraint, such as fixed prediction rates.
        """
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        assert isinstance(resolution, int)
        assert resolution > 1
        assert resolution <= 10000

        constraint = self._constraint
        if isinstance(constraint, ConstraintFixedClassPriors):
            expected = constraint.getPriorPos()
            if priorPos is None:
                priorPos = expected
            elif not math.isclose(priorPos, expected, abs_tol=1e-8):
                raise ValueError(
                    f"The score {self.name} can be used only when the prior of the positive "
                    f"class is {expected}, got {priorPos}"
                )
        elif constraint is not None:
            # For example, when the class priors and the prediction rates are fixed, the
            # performances are on a line in ROC.
            raise ValueError(
                f"The score {self.name} cannot be drawn in ROC, because of its constraint on "
                f"performances ({constraint})."
            )
        elif priorPos is None:
            raise ValueError(
                f"The score {self.name} is not specific to some class priors. You should "
                "specify priorPos."
            )
        assert isinstance(priorPos, float)
        assert 0.0 < priorPos < 1.0
        priorNeg = 1.0 - priorPos

        rates = np.linspace(0, 1, num=resolution)
        mat_fpr, mat_tpr = np.meshgrid(rates, rates, indexing="xy")
        with np.errstate(invalid="ignore", divide="ignore"):
            mat_values = RankingScore._compute(
                itn=self._rankingScore.importance.itn,
                ifp=self._rankingScore.importance.ifp,
                ifn=self._rankingScore.importance.ifn,
                itp=self._rankingScore.importance.itp,
                ptn=(1 - mat_fpr) * priorNeg,
                pfp=mat_fpr * priorNeg,
                pfn=(1 - mat_tpr) * priorPos,
                ptp=mat_tpr * priorPos,
            )
        # The transformation is not necessarily able to process arrays.
        mat_values = np.array(
            [self._transform(value) for value in np.ravel(mat_values).tolist()]
        ).reshape(mat_values.shape)

        vmin, vmax = self._getBoundsInROC()
        _drawValuesInROC(
            fig,
            ax,
            mat_values,
            vmin=vmin,
            vmax=vmax,
            label=self.longLabel,
            colormap=self._COLORMAP_IN_ROC,
            color_iso_value_lines=self._COLOR_ISO_VALUE_LINES_IN_ROC,
            show_values_map=show_values_map,
            show_iso_value_lines=show_iso_value_lines,
            show_colorbar=show_colorbar,
        )

        _setupROC(
            fig,
            ax,
            priorPos=priorPos,
            show_no_skills=show_no_skills,
            show_priors=show_priors,
            show_unbiased=show_unbiased,
            show_opposite_unbiased=show_opposite_unbiased,
        )

    def __str__(self) -> str:
        return (
            f"Transformed Ranking Score: {self.longLabel} = f(R_I) with "
            f"f = {self._transformation} and {self._rankingScore.importance}"
        )

    @staticmethod
    def getBennettS() -> "TransformedRankingScore":
        r"""
        Bennett's :math:`S`.

        Classical formula:

        .. math::
            S = 2 A - 1 = P(\{tn,tp\}) - P(\{fp,fn\})

        Without any constraint on the performances:

        .. math::
            X = 2 \, R_I - 1 \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 1 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        Reference: :cite:t:`Warrens2012TheEffect`.

        Returns:
            TransformedRankingScore: the score.
        """
        return TransformedRankingScore(
            RankingScore.getAccuracy(),
            LinearTransformation(m=2.0, p=-1.0),
            name="Bennett S",
            symbol="$B_S$",
        )

    @staticmethod
    def getErrorRate() -> "TransformedRankingScore":
        r"""
        Error rate, the complement of the accuracy :math:`A`.

        Classical formula:

        .. math::
            1 - A = P(\{fp,fn\}) = P(S=0)

        Without any constraint on the performances:

        .. math::
            X = -R_I + 1 \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 1 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        The lower, the better. See :cite:t:`Canbek2017Binary`.

        Returns:
            TransformedRankingScore: the score.
        """
        return TransformedRankingScore(
            RankingScore.getAccuracy(),
            LinearTransformation(m=-1.0, p=1.0),
            name="Error Rate",
            abbreviation="ER",
        )

    @staticmethod
    def getMisclassificationRate() -> "TransformedRankingScore":
        """
        Misclassification Rate. Synonym of :meth:`getErrorRate`, where the formulas are given.

        Returns:
            TransformedRankingScore: the score.
        """
        score = TransformedRankingScore.getErrorRate()
        score.rename("Misclassification Rate", "MR")
        return score

    @staticmethod
    def getFalsePositiveRate() -> "TransformedRankingScore":
        r"""
        False Positive Rate (FPR), the complement of the true negative rate, :math:`TNR`.

        Classical formula:

        .. math::
            FPR = P(\{fp\} | \{tn,fp\}) = \frac{ P(\{fp\}) }{ P(\{tn\}) + P(\{fp\}) } = 1 - TNR

        Without any constraint on the performances:

        .. math::
            X = -R_I + 1 \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 0
            \end{cases}

        The lower, the better.

        Returns:
            TransformedRankingScore: the score.
        """
        return TransformedRankingScore(
            RankingScore.getTrueNegativeRate(),
            LinearTransformation(m=-1.0, p=1.0),
            name="False Positive Rate",
            abbreviation="FPR",
        )

    @staticmethod
    def getFalseNegativeRate() -> "TransformedRankingScore":
        r"""
        False Negative Rate (FNR), the complement of the true positive rate, :math:`TPR`.

        Classical formula:

        .. math::
            FNR = P(\{fn\} | \{fn,tp\}) = \frac{ P(\{fn\}) }{ P(\{fn\}) + P(\{tp\}) } = 1 - TPR

        Without any constraint on the performances:

        .. math::
            X = -R_I + 1 \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        The lower, the better.

        Returns:
            TransformedRankingScore: the score.
        """
        return TransformedRankingScore(
            RankingScore.getTruePositiveRate(),
            LinearTransformation(m=-1.0, p=1.0),
            name="False Negative Rate",
            abbreviation="FNR",
        )

    @staticmethod
    def getFalseOmissionRate() -> "TransformedRankingScore":
        r"""
        False Omission Rate (FOR), the complement of the negative predictive value, :math:`NPV`.

        Classical formula:

        .. math::
            FOR = P(\{fn\} | \{tn,fn\}) = \frac{ P(\{fn\}) }{ P(\{tn\}) + P(\{fn\}) } = 1 - NPV

        Without any constraint on the performances:

        .. math::
            X = -R_I + 1 \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 0
            \end{cases}

        The lower, the better.

        Returns:
            TransformedRankingScore: the score.
        """
        return TransformedRankingScore(
            RankingScore.getNegativePredictiveValue(),
            LinearTransformation(m=-1.0, p=1.0),
            name="False Omission Rate",
            abbreviation="FOR",
        )

    @staticmethod
    def getFalseDiscoveryRate() -> "TransformedRankingScore":
        r"""
        False Discovery Rate (FDR), the complement of the positive predictive value, :math:`PPV`.

        Classical formula:

        .. math::
            FDR = P(\{fp\} | \{fp,tp\}) = \frac{ P(\{fp\}) }{ P(\{fp\}) + P(\{tp\}) } = 1 - PPV

        Without any constraint on the performances:

        .. math::
            X = -R_I + 1 \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 1
            \end{cases}

        The lower, the better.

        Returns:
            TransformedRankingScore: the score.
        """
        return TransformedRankingScore(
            RankingScore.getPositivePredictiveValue(),
            LinearTransformation(m=-1.0, p=1.0),
            name="False Discovery Rate",
            abbreviation="FDR",
        )

    @staticmethod
    def getJaccardDistance() -> "TransformedRankingScore":
        r"""
        Jaccard Distance (JD), the complement of the Jaccard's coefficient (intersection over
        union), :math:`J`.

        Classical formula:

        .. math::
            1 - J = \frac{ P(\{fp\}) + P(\{fn\}) }{ P(\{fp\}) + P(\{fn\}) + P(\{tp\}) }

        Without any constraint on the performances:

        .. math::
            X = -R_I + 1 \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 1 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        The lower, the better.

        Returns:
            TransformedRankingScore: the score.
        """
        return TransformedRankingScore(
            RankingScore.getJaccard(),
            LinearTransformation(m=-1.0, p=1.0),
            name="Jaccard Distance",
            abbreviation="JD",
        )

    @staticmethod
    def getYoudenJ(priorPos: float) -> "TransformedRankingScore":
        r"""
        Youden's :math:`J` statistic, also called Youden's index.

        Classical formula:

        .. math::
            J = TNR + TPR - 1 = 2 BA - 1

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            X = 2 \, R_I - 1 \text{ with }
            \begin{cases}
                I(tn) = \frac{ 1 }{ \pi_- } \\
                I(fp) = \frac{ 1 }{ \pi_- } \\
                I(fn) = \frac{ 1 }{ \pi_+ } \\
                I(tp) = \frac{ 1 }{ \pi_+ }
            \end{cases}

        In this case, :math:`R_I` is the balanced accuracy, :math:`BA`.

        References: :cite:t:`Youden1950Index,Fluss2005Estimation`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint of fixed class priors.
        """
        return TransformedRankingScore(
            RankingScore.getBalancedAccuracy(priorPos),
            LinearTransformation(m=2.0, p=-1.0),
            name="Youden J",
            symbol="$Y_J$",
        )

    @staticmethod
    def getTrueSkillStatistic(priorPos: float) -> "TransformedRankingScore":
        """
        True Skill Statistic. Synonym of :meth:`getYoudenJ`, where the formulas are given.

        See :cite:t:`Armistead2013Wagner`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getYoudenJ(priorPos)
        score.rename("True Skill Statistic", "TSS")
        return score

    @staticmethod
    def getPeirceSkillScore(priorPos: float) -> "TransformedRankingScore":
        """
        Peirce Skill Score. Synonym of :meth:`getYoudenJ`, where the formulas are given.

        See :cite:t:`Canbek2017Binary,Wilks2020Statistical`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getYoudenJ(priorPos)
        score.rename("Peirce Skill Score", "PSS")
        return score

    @staticmethod
    def getInformedness(priorPos: float) -> "TransformedRankingScore":
        """
        Informedness. Synonym of :meth:`getYoudenJ`, where the formulas are given.

        See :cite:t:`Powers2020Evaluation-arxiv`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getYoudenJ(priorPos)
        score.rename("Informedness", "INFO")
        return score

    @staticmethod
    def getNegativeLikelihoodRatio(priorPos: float) -> "TransformedRankingScore":
        r"""
        Negative Likelihood Ratio (NLR).

        Classical formula:

        .. math::
            NLR = \frac{ FNR }{ TNR } = \frac{ 1 - TPR }{ TNR }

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`NPV`:

        .. math::
            X = \frac{ \pi_- }{ \pi_+ } \, \frac{ 1 - R_I }{ R_I } \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 0
            \end{cases}

        The lower, the better. The score is undefined (NaN) when :math:`TNR=0`. For this reason,
        :meth:`inducesInversePerformanceOrdering` returns False, although the performance ordering
        is the inverse of the one induced by :math:`NPV` for all performances with
        :math:`TNR\ne0`.

        References: :cite:t:`Gardner2006Receiver-operating,Glas2003TheDiagnosticOddsRatio,Powers2020Evaluation-arxiv,Brown2006ROC`.
        See :cite:t:`Pierard2024TheTile-arxiv`, Section A.3.5.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint of fixed class priors.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, None)
        return TransformedRankingScore(
            RankingScore.getNegativePredictiveValue(),
            LinearFractionalTransformation(a=-neg / pos, b=neg / pos, c=1.0, d=0.0),
            constraint=constraint,
            name="Negative Likelihood Ratio",
            abbreviation="NLR",
        )

    @staticmethod
    def getPositiveLikelihoodRatio(priorPos: float) -> "TransformedRankingScore":
        r"""
        Positive Likelihood Ratio (PLR).

        Classical formula:

        .. math::
            PLR = \frac{ TPR }{ FPR } = \frac{ TPR }{ 1 - TNR }

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`PPV`:

        .. math::
            X = \frac{ \pi_- }{ \pi_+ } \, \frac{ R_I }{ 1 - R_I } \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 1
            \end{cases}

        The score is undefined (NaN) when :math:`FPR=0`, which includes the perfect performance.
        For this reason, :meth:`inducesSamePerformanceOrdering` returns False, although the
        performance ordering is the one induced by :math:`PPV` for all performances with
        :math:`FPR\ne0`.

        References: :cite:t:`Gardner2006Receiver-operating,Glas2003TheDiagnosticOddsRatio,Powers2020Evaluation-arxiv,Brown2006ROC,Altman1994Diagnostic`.
        See :cite:t:`Pierard2024TheTile-arxiv`, Section A.3.5.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint of fixed class priors.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, None)
        return TransformedRankingScore(
            RankingScore.getPositivePredictiveValue(),
            LinearFractionalTransformation(a=neg / pos, b=0.0, c=-1.0, d=1.0),
            constraint=constraint,
            name="Positive Likelihood Ratio",
            abbreviation="PLR",
        )

    @staticmethod
    def getMarkedness(ratePos: float) -> "TransformedRankingScore":
        r"""
        Markedness.

        Classical formula:

        .. math::
            MARK = NPV + PPV - 1

        For fixed prediction rates :math:`(\tau_-,\tau_+)`:

        .. math::
            X = 2 \, R_I - 1 \text{ with }
            \begin{cases}
                I(tn) = \frac{ 1 }{ \tau_- } \\
                I(fp) = \frac{ 1 }{ \tau_+ } \\
                I(fn) = \frac{ 1 }{ \tau_- } \\
                I(tp) = \frac{ 1 }{ \tau_+ }
            \end{cases}

        In this case, :math:`R_I` is the arithmetically macro-averaged precision.

        Reference: :cite:t:`Powers2020Evaluation-arxiv`.

        Args:
            ratePos (float): The prediction rate for the positive class, :math:`\tau_+\in(0,1)`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint of fixed prediction rates.
        """
        return TransformedRankingScore(
            RankingScore.getMacroAveragedPrecision(ratePos),
            LinearTransformation(m=2.0, p=-1.0),
            name="Markedness",
            abbreviation="MARK",
        )

    @staticmethod
    def getClaytonSkillScore(ratePos: float) -> "TransformedRankingScore":
        """
        Clayton Skill Score. Synonym of :meth:`getMarkedness`, where the formulas are given.

        See :cite:t:`Canbek2017Binary,Wilks2020Statistical`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getMarkedness(ratePos)
        score.rename("Clayton Skill Score", "CSS")
        return score

    @staticmethod
    def getProbabilityTrueNegative(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Probability of a True Negative (PTN).

        Classical formula:

        .. math::
            PTN = P(\{tn\})

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`TNR`:

        .. math::
            X = \pi_- \, R_I \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 0
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`, in which case :math:`R_I` is
        :math:`NPV`:

        .. math::
            X = \tau_- \, R_I \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 0
            \end{cases}

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if priorPos is not None:
            rankingScore, m, p = RankingScore.getTrueNegativeRate(), neg, 0.0
        else:
            rankingScore, m, p = RankingScore.getNegativePredictiveValue(), neg, 0.0
        return TransformedRankingScore(
            rankingScore,
            LinearTransformation(m=m, p=p),
            constraint=constraint,
            name="Probability of a True Negative",
            abbreviation="PTN",
        )

    @staticmethod
    def getRejectionRate(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        """
        Rejection Rate. Synonym of :meth:`getProbabilityTrueNegative`, where the formulas are given.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getProbabilityTrueNegative(
            priorPos=priorPos, ratePos=ratePos
        )
        score.rename("Rejection Rate", "RR")
        return score

    @staticmethod
    def getProbabilityFalsePositive(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Probability of a False Positive (PFP).

        Classical formula:

        .. math::
            PFP = P(\{fp\})

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`TNR`:

        .. math::
            X = -\pi_- \, R_I + \pi_- \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 0
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`, in which case :math:`R_I` is
        :math:`PPV`:

        .. math::
            X = -\tau_+ \, R_I + \tau_+ \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 1
            \end{cases}

        The lower, the better.

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if priorPos is not None:
            rankingScore, m, p = RankingScore.getTrueNegativeRate(), -neg, neg
        else:
            rankingScore, m, p = RankingScore.getPositivePredictiveValue(), -pos, pos
        return TransformedRankingScore(
            rankingScore,
            LinearTransformation(m=m, p=p),
            constraint=constraint,
            name="Probability of a False Positive",
            abbreviation="PFP",
        )

    @staticmethod
    def getProbabilityFalsePositiveComplement(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Complement of the Probability of a False Positive (1-PFP).

        Classical formula:

        .. math::
            1 - PFP = P(\{tn,fn,tp\})

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`TNR`:

        .. math::
            X = \pi_- \, R_I + \pi_+ \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 0
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`, in which case :math:`R_I` is
        :math:`PPV`:

        .. math::
            X = \tau_+ \, R_I + \tau_- \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 1
            \end{cases}

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if priorPos is not None:
            rankingScore, m, p = RankingScore.getTrueNegativeRate(), neg, pos
        else:
            rankingScore, m, p = RankingScore.getPositivePredictiveValue(), pos, neg
        return TransformedRankingScore(
            rankingScore,
            LinearTransformation(m=m, p=p),
            constraint=constraint,
            name="Complement of the Probability of a False Positive",
            abbreviation="1-PFP",
        )

    @staticmethod
    def getProbabilityFalseNegative(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Probability of a False Negative (PFN).

        Classical formula:

        .. math::
            PFN = P(\{fn\})

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`TPR`:

        .. math::
            X = -\pi_+ \, R_I + \pi_+ \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`, in which case :math:`R_I` is
        :math:`NPV`:

        .. math::
            X = -\tau_- \, R_I + \tau_- \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 0
            \end{cases}

        The lower, the better.

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if priorPos is not None:
            rankingScore, m, p = RankingScore.getTruePositiveRate(), -pos, pos
        else:
            rankingScore, m, p = RankingScore.getNegativePredictiveValue(), -neg, neg
        return TransformedRankingScore(
            rankingScore,
            LinearTransformation(m=m, p=p),
            constraint=constraint,
            name="Probability of a False Negative",
            abbreviation="PFN",
        )

    @staticmethod
    def getProbabilityFalseNegativeComplement(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Complement of the Probability of a False Negative (1-PFN).

        Classical formula:

        .. math::
            1 - PFN = P(\{tn,fp,tp\})

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`TPR`:

        .. math::
            X = \pi_+ \, R_I + \pi_- \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`, in which case :math:`R_I` is
        :math:`NPV`:

        .. math::
            X = \tau_- \, R_I + \tau_+ \text{ with }
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 0
            \end{cases}

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if priorPos is not None:
            rankingScore, m, p = RankingScore.getTruePositiveRate(), pos, neg
        else:
            rankingScore, m, p = RankingScore.getNegativePredictiveValue(), neg, pos
        return TransformedRankingScore(
            rankingScore,
            LinearTransformation(m=m, p=p),
            constraint=constraint,
            name="Complement of the Probability of a False Negative",
            abbreviation="1-PFN",
        )

    @staticmethod
    def getProbabilityTruePositive(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Probability of a True Positive (PTP).

        Classical formula:

        .. math::
            PTP = P(\{tp\})

        For fixed class priors :math:`(\pi_-,\pi_+)`, in which case :math:`R_I` is :math:`TPR`:

        .. math::
            X = \pi_+ \, R_I \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 0 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`, in which case :math:`R_I` is
        :math:`PPV`:

        .. math::
            X = \tau_+ \, R_I \text{ with }
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 1 \\
                I(fn) = 0 \\
                I(tp) = 1
            \end{cases}

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if priorPos is not None:
            rankingScore, m, p = RankingScore.getTruePositiveRate(), pos, 0.0
        else:
            rankingScore, m, p = RankingScore.getPositivePredictiveValue(), pos, 0.0
        return TransformedRankingScore(
            rankingScore,
            LinearTransformation(m=m, p=p),
            constraint=constraint,
            name="Probability of a True Positive",
            abbreviation="PTP",
        )

    @staticmethod
    def getDetectionRate(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        """
        Detection Rate. Synonym of :meth:`getProbabilityTruePositive`, where the formulas are given.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getProbabilityTruePositive(
            priorPos=priorPos, ratePos=ratePos
        )
        score.rename("Detection Rate", "DR")
        return score

    @staticmethod
    def getNormalizedConfusionMatrixDeterminant(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Determinant of the normalized confusion matrix.

        Classical formula:

        .. math::
            |\mathcal{C}| = P(\{tn\}) P(\{tp\}) - P(\{fp\}) P(\{fn\})

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            X = 2 \pi_- \pi_+ \, R_I - \pi_- \pi_+ \text{ with }
            \begin{cases}
                I(tn) = \frac{ 1 }{ \pi_- } \\
                I(fp) = \frac{ 1 }{ \pi_- } \\
                I(fn) = \frac{ 1 }{ \pi_+ } \\
                I(tp) = \frac{ 1 }{ \pi_+ }
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`:

        .. math::
            X = 2 \tau_- \tau_+ \, R_I - \tau_- \tau_+ \text{ with }
            \begin{cases}
                I(tn) = \frac{ 1 }{ \tau_- } \\
                I(fp) = \frac{ 1 }{ \tau_+ } \\
                I(fn) = \frac{ 1 }{ \tau_- } \\
                I(tp) = \frac{ 1 }{ \tau_+ }
            \end{cases}

        :math:`R_I` is the arithmetically macro-averaged recall (balanced accuracy) in the first
        case, and the arithmetically macro-averaged precision in the second one.

        See :cite:t:`Wimmer2006APerson`.

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if priorPos is not None:
            rankingScore = RankingScore.getMacroAveragedRecall(priorPos)
        else:
            rankingScore = RankingScore.getMacroAveragedPrecision(pos)
        return TransformedRankingScore(
            rankingScore,
            LinearTransformation(m=2.0 * neg * pos, p=-neg * pos),
            constraint=constraint,
            name="Normalized Confusion Matrix Determinant",
            symbol=r"$|\mathcal{C}|$",
        )

    @staticmethod
    def getCohenCorrected(
        rankingScore: RankingScore,
        *,
        priorPos: float | None = None,
        ratePos: float | None = None,
    ) -> "TransformedRankingScore":
        r"""
        The correction for chance that Cohen applied to the accuracy, but applied to a ranking
        score :math:`R_I`. This score has to be either canonical, or such that all no-skill
        performances are put on an equal footing. The reason is explained below.

        Classical formula:

        .. math::
            X = \frac{ R_I - R_I \circ noskill }{ 1 - R_I \circ noskill }

        where :math:`noskill` is the operation
        :class:`sorbetto.performance_operation.OperationNoSkillCohen`.

        **When the ranking score is canonical.**

        For fixed class priors :math:`(\pi_-,\pi_+)`, with
        :math:`d = \pi_-^2 I(fp) + \pi_+^2 I(fn)`:

        .. math::
            X = \frac{ \pi_- I(fp) + \pi_+ I(fn) }{ d } \, R_{I'} - \frac{ \pi_- \pi_+ [ I(fp) + I(fn) ] }{ d } \text{ with }
            \begin{cases}
                I'(tn) = \pi_+^2 I(fn) [ I(fp) + I(fn) ] \\
                I'(fp) = d \, I(fp) \\
                I'(fn) = d \, I(fn) \\
                I'(tp) = \pi_-^2 I(fp) [ I(fp) + I(fn) ]
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`, with
        :math:`d = \tau_+^2 I(fp) + \tau_-^2 I(fn)`:

        .. math::
            X = \frac{ \tau_+ I(fp) + \tau_- I(fn) }{ d } \, R_{I'} - \frac{ \tau_- \tau_+ [ I(fp) + I(fn) ] }{ d } \text{ with }
            \begin{cases}
                I'(tn) = \tau_+^2 I(fp) [ I(fp) + I(fn) ] \\
                I'(fp) = d \, I(fp) \\
                I'(fn) = d \, I(fn) \\
                I'(tp) = \tau_-^2 I(fn) [ I(fp) + I(fn) ]
            \end{cases}

        The result depends only on :math:`I(fp)` and :math:`I(fn)`.

        **When the ranking score puts all no-skill performances on an equal footing.** Its value
        for the no-skill performances, :math:`v = R_I \circ noskill`, is then a constant.
        So, :math:`X` is a linear transformation of :math:`R_I` itself, no matter if it is
        canonical or not:

        .. math::
            X = \frac{ 1 }{ 1 - v } \, R_I - \frac{ v }{ 1 - v }

        For fixed class priors, this happens when
        :math:`\pi_-^2 I(tn) I(fp) = \pi_+^2 I(fn) I(tp)`, and we have

        .. math::
            v = \frac{ \pi_- I(tn) + \pi_+ I(tp) }{ \pi_- I(tn) + \pi_- I(fp) + \pi_+ I(fn) + \pi_+ I(tp) }

        For fixed prediction rates, this happens when
        :math:`\tau_-^2 I(tn) I(fn) = \tau_+^2 I(fp) I(tp)`, and we have

        .. math::
            v = \frac{ \tau_- I(tn) + \tau_+ I(tp) }{ \tau_- I(tn) + \tau_+ I(fp) + \tau_- I(fn) + \tau_+ I(tp) }

        **In all other cases,** :math:`X` **is not a function of a ranking score, linear or not.**
        Let us show it for fixed class priors. A performance :math:`P` is then determined by the
        point :math:`(P(\{fp\}),P(\{fn\}))` of a plane.

        * The performances for which a ranking score takes a given value are on a line of this
          plane. Therefore, if :math:`X` was a function of a ranking score, the performances for
          which :math:`X` takes a given value would be on a union of lines.
        * The performances for which :math:`X` takes the value :math:`1-c` are on a conic, because
          the numerators and denominators of :math:`R_I` and :math:`R_I \circ noskill`
          are polynomials of degree one in :math:`P(\{fp\})` and :math:`P(\{fn\})`.

        A conic contains a line only if it is degenerate, that is only if the determinant of its
        :math:`3\times3` symmetric matrix is zero. Here, this determinant is

        .. math::
            \frac{ c (1-c) }{ 4 }
            \, [ I(fp) + I(fn) ]
            \, [ I(tn) + I(tp) - I(fp) - I(fn) ]
            \, [ \pi_-^2 I(tn) I(fp) - \pi_+^2 I(fn) I(tp) ]^2

        As :math:`I(fp) + I(fn) \ne 0`, it is zero for all values of :math:`c` if and only if
        the ranking score is canonical (third factor) or puts all no-skill performances on an
        equal footing (last factor). These are the two cases given above, in which :math:`X` is a
        linear transformation of a ranking score. In the other cases, the conics are not
        degenerate, except for :math:`c\in\{0,1\}`, and :math:`X` is thus not a function of a
        ranking score.

        For fixed prediction rates, the same reasoning holds after swapping the ground-truth and
        predicted classes. The last factor becomes
        :math:`[ \tau_-^2 I(tn) I(fn) - \tau_+^2 I(fp) I(tp) ]^2`.

        See :cite:t:`Cohen1960ACoefficient`, and :cite:t:`Pierard2024TheTile-arxiv`, Section 4.4.

        Args:
            rankingScore (RankingScore): The ranking score, :math:`R_I`. It must be
                canonical (see :meth:`sorbetto.ranking.RankingScore.isCanonical`) or put all
                no-skill performances on an equal footing.
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.

        Raises:
            ValueError: if the ranking score is neither canonical nor such that all no-skill
                performances are put on an equal footing, or if it has another constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        if not isinstance(rankingScore, RankingScore):
            raise TypeError(
                f"rankingScore must be an instance of RankingScore, got {type(rankingScore)}"
            )
        if (
            rankingScore.constraint is not None
            and rankingScore.constraint != constraint
        ):
            raise ValueError(
                f"The constraint ({constraint}) is different from the one of the ranking "
                f"score ({rankingScore.constraint})."
            )

        name = f"Cohen-corrected {rankingScore.name}"
        itn = rankingScore.importance.itn
        ifp = rankingScore.importance.ifp
        ifn = rankingScore.importance.ifn
        itp = rankingScore.importance.itp
        # For fixed prediction rates, swapping the ground-truth and predicted classes brings us
        # back to the case of fixed class priors, with ifp and ifn swapped.
        i_neg, i_pos = (ifp, ifn) if priorPos is not None else (ifn, ifp)

        if not rankingScore.isCanonical():
            # The tolerance is relative, as the importance is meaningful up to a scale factor.
            if not math.isclose(neg * neg * itn * i_neg, pos * pos * itp * i_pos):
                raise ValueError(
                    "The ranking score must be canonical, or put all no-skill performances on "
                    f"an equal footing, got {rankingScore}. Otherwise, the corrected score is "
                    "not a function of a ranking score."
                )
            # All no-skill performances have the same value v = ok / (ok+ko). It is computed for
            # the one with ratePos = 1/2 (or priorPos = 1/2 when the prediction rates are fixed),
            # as the denominator is never zero there. We have
            #    X = (R-v) / (1-v) = R (ok+ko) / ko - ok / ko
            ok = neg * itn + pos * itp
            ko = neg * i_neg + pos * i_pos
            return TransformedRankingScore(
                RankingScore(rankingScore.importance),
                LinearTransformation(m=(ok + ko) / ko, p=-ok / ko),
                constraint=constraint,
                name=name,
            )

        # Let us write R = 1 - U / T with
        #    U = ifp PFP + ifn PFN
        #    T = itn PTN + ifp PFP + ifn PFN + itp PTP
        # and let U0 and T0 be the values of U and T after the operation "noskill". We have
        #    X = 1 - (1-R) / (1-R0) = 1 - ( U T0 ) / ( T U0 )
        #
        # When the ranking score is canonical, itn - ifp = ifn - itp, and so
        #    T = itn priorNeg + itp priorPos + (ifp-itn) (PFP-PFN)
        # As PFP - PFN = ratePos - priorPos, T depends only on the priors and rates, that are not
        # affected by "noskill". Therefore, T0 = T and X = 1 - U / U0 with
        #    U0 = ifp priorNeg ratePos + ifn priorPos rateNeg
        #
        # For fixed priors, U0 is an affine function of the performance. We look for m and I' such
        # that U0 = E_P[I'] / m, I'(fp) = ifp, and I'(fn) = ifn, because we then have
        #    X = 1 - m U / E_P[I'] = 1 - m (1-R_{I'}) = m R_{I'} + (1-m)
        # Adding to U0 the null term L [ priorPos (PTN+PFP) - priorNeg (PFN+PTP) ], where L is
        # arbitrary, and identifying the coefficients of PTN, PFP, PFN, and PTP gives
        #    I'(tn) = m ( ifn priorPos + L priorPos )
        #    ifp   = m ( ifp priorNeg + L priorPos )
        #    ifn   = m ( ifn priorPos - L priorNeg )
        #    I'(tp) = m ( ifp priorNeg - L priorNeg )
        # The solution is, with d = priorNeg^2 ifp + priorPos^2 ifn,
        #    m = ( priorNeg ifp + priorPos ifn ) / d
        #    I'(tn) = priorPos^2 ifn (ifp+ifn) / d
        #    I'(tp) = priorNeg^2 ifp (ifp+ifn) / d
        # In the code, the importance is multiplied by d.
        #
        # Only the ratio between ifp and ifn matters.
        total = ifp + ifn
        ifp, ifn, i_neg, i_pos = ifp / total, ifn / total, i_neg / total, i_pos / total
        d = neg * neg * i_neg + pos * pos * i_pos
        importance = Importance(
            itn=pos * pos * i_pos, ifp=d * ifp, ifn=d * ifn, itp=neg * neg * i_neg
        )
        return TransformedRankingScore(
            RankingScore(importance),
            LinearTransformation(m=(neg * i_neg + pos * i_pos) / d, p=-neg * pos / d),
            constraint=constraint,
            name=name,
        )

    @staticmethod
    def getCohenKappa(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Cohen's :math:`\kappa` statistic.

        Classical formula:

        .. math::
            \kappa = \frac{ A - A_0 }{ 1 - A_0 } \text{ with } A_0 = \pi_- \tau_- + \pi_+ \tau_+

        where :math:`A` is the accuracy.

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            X = \frac{ 1 }{ \pi_-^2 + \pi_+^2 } \, R_I - \frac{ 2 \pi_- \pi_+ }{ \pi_-^2 + \pi_+^2 } \text{ with }
            \begin{cases}
                I(tn) = 2 \pi_+^2 \\
                I(fp) = \pi_-^2 + \pi_+^2 \\
                I(fn) = \pi_-^2 + \pi_+^2 \\
                I(tp) = 2 \pi_-^2
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`:

        .. math::
            X = \frac{ 1 }{ \tau_-^2 + \tau_+^2 } \, R_I - \frac{ 2 \tau_- \tau_+ }{ \tau_-^2 + \tau_+^2 } \text{ with }
            \begin{cases}
                I(tn) = 2 \tau_+^2 \\
                I(fp) = \tau_-^2 + \tau_+^2 \\
                I(fn) = \tau_-^2 + \tau_+^2 \\
                I(tp) = 2 \tau_-^2
            \end{cases}

        This is the particular case of :meth:`getCohenCorrected` for the accuracy.

        Reference: :cite:t:`Cohen1960ACoefficient`.

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getCohenCorrected(
            RankingScore.getAccuracy(), priorPos=priorPos, ratePos=ratePos
        )
        score.rename("Cohen's kappa", "Cohen", r"$\kappa$")
        return score

    @staticmethod
    def getHeidkeSkillScore(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        """
        Heidke Skill Score. Synonym of :meth:`getCohenKappa`, where the formulas are given.

        See :cite:t:`Canbek2017Binary,Wilks2020Statistical`.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getCohenKappa(
            priorPos=priorPos, ratePos=ratePos
        )
        score.rename("Heidke Skill Score", "HSS")
        return score

    @staticmethod
    def getEquitableThreatScore(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        r"""
        Equitable Threat Score (ETS).

        Classical formula:

        .. math::
            ETS = \frac{ P(\{tp\}) - \pi_+ \tau_+ }{ P(\{fp\}) + P(\{fn\}) + P(\{tp\}) - \pi_+ \tau_+ } = \frac{ \kappa }{ 2 - \kappa }

        where :math:`\kappa` is Cohen's kappa.

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            X = \frac{ 1 }{ 1 - \pi_- \pi_+ } \, R_I - \frac{ \pi_- \pi_+ }{ 1 - \pi_- \pi_+ } \text{ with }
            \begin{cases}
                I(tn) = \pi_+^2 \\
                I(fp) = 1 - \pi_- \pi_+ \\
                I(fn) = 1 - \pi_- \pi_+ \\
                I(tp) = \pi_-^2
            \end{cases}

        For fixed prediction rates :math:`(\tau_-,\tau_+)`:

        .. math::
            X = \frac{ 1 }{ 1 - \tau_- \tau_+ } \, R_I - \frac{ \tau_- \tau_+ }{ 1 - \tau_- \tau_+ } \text{ with }
            \begin{cases}
                I(tn) = \tau_+^2 \\
                I(fp) = 1 - \tau_- \tau_+ \\
                I(fn) = 1 - \tau_- \tau_+ \\
                I(tp) = \tau_-^2
            \end{cases}

        The ranking score is not the one of :meth:`getCohenKappa`, although both induce the same
        performance ordering.

        See :cite:t:`Hogan2010Equitability`.

        Args:
            priorPos (float | None): The prior of the positive class, :math:`\pi_+\in(0,1)`.
                Defaults to None.
            ratePos (float | None): The prediction rate for the positive class,
                :math:`\tau_+\in(0,1)`. Defaults to None.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        neg, pos, constraint = _parsePriorOrRate(priorPos, ratePos)
        # For fixed priors, the numerator is
        #    N = PTP - priorPos ratePos = PTN PTP - PFP PFN
        #      = priorPos PTN + priorNeg PTP - priorNeg priorPos
        # and the denominator is N + PFP + PFN. With u = 1 - priorNeg priorPos, and using
        # PFP + PFN = 1 - PTN - PTP, 1 - priorNeg = priorPos, and 1 - priorPos = priorNeg:
        #    N + PFP + PFN = u - priorNeg PTN - priorPos PTP
        #                  = priorPos^2 PTN + u PFP + u PFN + priorNeg^2 PTP
        # as u - priorNeg = priorPos^2 and u - priorPos = priorNeg^2. This is E_P[I]. So,
        #    ETS = 1 - (PFP+PFN) / E_P[I] = 1 - (1-R_I) / u = (1/u) R_I + (1-1/u)
        # The expressions are the same for fixed prediction rates, by symmetry.
        u = 1.0 - neg * pos
        importance = Importance(itn=pos * pos, ifp=u, ifn=u, itp=neg * neg)
        return TransformedRankingScore(
            RankingScore(importance),
            LinearTransformation(m=1.0 / u, p=-neg * pos / u),
            constraint=constraint,
            name="Equitable Threat Score",
            abbreviation="ETS",
        )

    @staticmethod
    def getGilbertSkillScore(
        *, priorPos: float | None = None, ratePos: float | None = None
    ) -> "TransformedRankingScore":
        """
        Gilbert Skill Score. Synonym of :meth:`getEquitableThreatScore`, where the formulas are given.

        Returns:
            TransformedRankingScore: the score, that can be used
                only on performances satisfying the constraint.
        """
        score = TransformedRankingScore.getEquitableThreatScore(
            priorPos=priorPos, ratePos=ratePos
        )
        score.rename("Gilbert Skill Score", "GSS")
        return score
