# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np

from sorbetto.flavor import ValueFlavor
from sorbetto.geometry import Line, PencilOfLines
from sorbetto.importance import (
    ConstraintCanonical,
    ConstraintLinearHomogeneousOnImportance,
)
from sorbetto.parameterization import (
    AbstractParameterization,
    ParameterizationDefault,
)
from sorbetto.performance import (
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore

from ._numeric_tile import NumericTile


def _vut_default_param(ptn, pfp, pfn, ptp):
    def x_log_x(x):
        # By continuity, 0 log(0) = 0. This is what gives the right value when a class
        # prior or a prediction rate is zero. In this case, the ranking scores are
        # undefined at one corner of the Tile only (or on one side of it), which does not
        # change the integral.
        if x == 0:
            return 0.0
        else:
            return x * np.log(x)

    # The analytical solution below is a 0/0 when ptn=ptp or pfp=pfn, and it is numerically
    # unstable close to that. An absolute tolerance is needed for the probabilities that are
    # (almost) zero. The two close probabilities are replaced by their mean.
    same_TN_TP = math.isclose(ptn, ptp, abs_tol=1e-8)
    same_FN_FP = math.isclose(pfn, pfp, abs_tol=1e-8)
    if same_TN_TP and same_FN_FP:
        return ptn + ptp
    elif same_TN_TP:
        mean = 0.5 * (ptn + ptp)
        if mean == 0.0:
            return 0.0  # All ranking scores are equal to 0, where they are defined.
        return mean / (pfn - pfp) * (np.log(mean + pfn) - np.log(mean + pfp))
    elif same_FN_FP:
        mean = 0.5 * (pfn + pfp)
        if mean == 0.0:
            return 1.0  # All ranking scores are equal to 1, where they are defined.
        return 1.0 - mean / (ptp - ptn) * (np.log(ptp + mean) - np.log(ptn + mean))
    else:
        # The analytical solution implemented here is due to Anthony Cioppa; many thanks to him.
        num = (
            (pfn - ptp) * x_log_x(pfn + ptp)
            + (ptn - pfn) * x_log_x(ptn + pfn)
            + (ptp - pfp) * x_log_x(pfp + ptp)
            + (pfp - ptn) * x_log_x(ptn + pfp)
        )
        den = (ptp - ptn) * (pfn - pfp)
        return 0.5 - 0.5 * num / den


class ValueTile(NumericTile):
    """
    The *Value Tile* shows the values taken, for a given performance, by ranking scores. At each
    point, there is an infinity of ranking scores that induce the same performance ordering, but
    that take different values. The one that is shown is the one that satisfies the constraint on
    importances of the Tile. By default, it is the canonical one.

    See :cite:t:`Pierard2024TheTile-arxiv`.
    """

    def __init__(
        self,
        parameterization: AbstractParameterization,
        flavor: ValueFlavor,
        name: str = "Value Tile",
        resolution: int = 1001,
        colorbar_mode: str = "default",
        base_constraint_on_importances: ConstraintLinearHomogeneousOnImportance
        | None = None,
    ):
        """
        Args:
            parameterization (AbstractParameterization): The parameterization of the Tile.
            flavor (ValueFlavor): The flavor.
            name (str, optional): The name of the Tile. Defaults to "Value Tile".
            resolution (int, optional): The resolution of the Tile. Defaults to 1001.
            colorbar_mode (str, optional): What to do with the colorbar, see
                :class:`NumericTile`. Defaults to "default".
            base_constraint_on_importances (ConstraintLinearHomogeneousOnImportance | None, optional):
                The constraint that determines which ranking score is shown at each point, among
                all those that induce the same performance ordering. For example,
                :class:`sorbetto.importance.ConstraintImportanceAdaptedToClassPriors`. If it is
                None, the canonical ranking scores are shown. Defaults to None.
        """
        assert isinstance(parameterization, AbstractParameterization)
        assert isinstance(flavor, ValueFlavor)
        assert isinstance(name, str)
        assert isinstance(resolution, int)
        assert resolution > 0

        if base_constraint_on_importances is None:
            base_constraint_on_importances = ConstraintCanonical()

        super().__init__(
            parameterization=parameterization,
            flavor=flavor,
            name=name,
            resolution=resolution,
            colorbar_mode=colorbar_mode,
            base_constraint_on_importances=base_constraint_on_importances,
        )
        self._performance = self.flavor.performance

    @property
    def flavor(self) -> ValueFlavor:
        # We override the property's getter to ensure the right type of flavor.
        flavor = super().flavor
        assert isinstance(flavor, ValueFlavor)
        return flavor

    @property
    def performance(self) -> TwoClassClassificationPerformance:
        return self._performance

    def _showsCanonicalRankingScores(self) -> bool:
        return self._getConstraintForValues() == ConstraintCanonical()

    def getVUT(self) -> float:
        """
        Computes the Volume Under Tile (VUT), that is the mean value of the canonical
        ranking scores over the Tile. This is implemented only for the default
        parameterization.

        Be careful, the VUT should not be used to rank.

        See :cite:t:`Pierard2024TheTile-arxiv`, Sections 3.2 and A.6.

        Returns:
            float: The Volume Under Tile.

        Raises:
            NotImplementedError: if the parameterization is not the default one, or if the
                constraint on importances is not the canonical one.
        """
        if not self._showsCanonicalRankingScores():
            raise NotImplementedError(
                "VUT is only implemented for the canonical ranking scores."
            )
        if isinstance(self.parameterization, ParameterizationDefault):
            return _vut_default_param(
                self._performance.ptn,
                self._performance.pfp,
                self._performance.pfn,
                self._performance.ptp,
            )
        else:
            raise NotImplementedError(
                "VUT is not implemented for other parameterization for now."
            )

    def getLineForValue(self, value) -> Line:
        if not isinstance(self.parameterization, ParameterizationDefault):
            raise NotImplementedError(
                "`getLineForValue` requires a default parameterization."
            )

        if not self._showsCanonicalRankingScores():
            # In general, the isovalue curves are not lines for the other constraints.
            raise NotImplementedError(
                "`getLineForValue` is only implemented for the canonical ranking scores."
            )

        ptn = self._performance.ptn
        pfp = self._performance.pfp
        pfn = self._performance.pfn
        ptp = self._performance.ptp

        # The value taken by the ranking scores is v if and only if
        #     ( itn ptn + itp ptp ) / ( itn ptn + ifp pfp + ifn pfn + itp ptp ) = v
        # <=> ( itn ptn + itp ptp ) - v ( itn ptn + ifp pfp + ifn pfn + itp ptp ) = 0
        # <=> itn ptn(1-v) + ifp pfp(0-v) + ifn pfn(0-v) + itp ptp(1-v) = 0

        # For the default parameterization, we have thus
        # <=> (1-a) ptn(1-v) + (1-b) pfp(0-v) + b pfn(0-v) + a ptp(1-v) = 0
        # <=> a [ (ptp-ptn) (1-v) ] + b [ (pfp-pfn) v ] + [ ptn(1-v) + pfp(0-v) ] = 0

        Ka = (ptp - ptn) * (1.0 - value)
        Kb = (pfp - pfn) * value
        K = ptn * (1.0 - value) + pfp * (0.0 - value)

        name = "Line where the rankings scores take the value {:g} for the performance {}".format(
            value, self._performance
        )
        return Line(Ka, Kb, K, name)

    def getPencil(self) -> PencilOfLines:
        if not isinstance(self.parameterization, ParameterizationDefault):
            raise NotImplementedError(
                "`getPencil` requires a default parameterization."
            )

        line_1 = self.getLineForValue(0.0)
        line_2 = self.getLineForValue(1.0)
        pencil = PencilOfLines(
            line_1, line_2, "pencil for performance {}".format(self._performance)
        )
        return pencil

    def minimize(self, precision: float = 1e-6) -> tuple[float, float, float]:
        assert isinstance(precision, float)
        assert precision >= 0.0

        # With the default parameterization, it has been demonstrated in
        # :cite:t:`Pierard2024TheTile-arxiv` that the values taken by the
        # canonical ranking scores on horizontal and vertical lines
        # correspond to some f-means. So, at the extremities, on has the
        # minimal and maximal values. As a consequence, to find a point
        # of the Tile at which the value is minimal or maximal, it suffices
        # to look at the four corners. This can be generalized to all
        # parameterizations: the value taken by any canonical ranking score
        # is bounded by TNR, TPR, NPV, and PPV.
        # This also holds for the other constraints on importances, with the
        # scores satisfying them, see `_getRankingScoresAtCorners`.

        # This is also correct when the value is undefined at some corners. These corners are
        # ignored, because the result of a comparison with NaN is always False, and the
        # other corners are sufficient:
        # - If only one of the four probabilities is non-zero, then the value is the same
        #   (either 0 or 1) wherever it is defined, including at two corners.
        # - Otherwise, a corner is undefined only if the two probabilities involved in it are
        #   zero, and the two others are positive. For example, if PPV is undefined, then
        #   pfp = ptp = 0, and thus TNR = 1 and TPR = 0. These are the maximal and minimal
        #   values that a ranking score can take. If TNR is undefined, then PPV = 1 and
        #   NPV = 0. If TPR is undefined, then NPV = 1 and PPV = 0. If NPV is undefined,
        #   then TPR = 1 and TNR = 0.

        best_x = math.nan
        best_y = math.nan
        best_val = math.inf

        def update_for_min(x, y, ranking_score):
            val = ranking_score(self._performance)

            nonlocal best_x
            nonlocal best_y
            nonlocal best_val

            if val < best_val:
                best_x = x
                best_y = y
                best_val = val

        for x, y, ranking_score in self._getRankingScoresAtCorners():
            update_for_min(x, y, ranking_score)

        return best_x, best_y, best_val

    def maximize(self, precision: float = 1e-6) -> tuple[float, float, float]:
        assert isinstance(precision, float)
        assert precision >= 0.0

        # With the default parameterization, it has been demonstrated in
        # :cite:t:`Pierard2024TheTile-arxiv` that the values taken by the
        # canonical ranking scores on horizontal and vertical lines
        # correspond to some f-means. So, at the extremities, on has the
        # minimal and maximal values. As a consequence, to find a point
        # of the Tile at which the value is minimal or maximal, it suffices
        # to look at the four corners. This can be generalized to all
        # parameterizations: the value taken by any canonical ranking score
        # is bounded by TNR, TPR, NPV, and PPV.
        # This also holds for the other constraints on importances, with the
        # scores satisfying them, see `_getRankingScoresAtCorners`.

        # This is also correct when the value is undefined at some corners. These corners are
        # ignored, because the result of a comparison with NaN is always False, and the
        # other corners are sufficient:
        # - If only one of the four probabilities is non-zero, then the value is the same
        #   (either 0 or 1) wherever it is defined, including at two corners.
        # - Otherwise, a corner is undefined only if the two probabilities involved in it are
        #   zero, and the two others are positive. For example, if PPV is undefined, then
        #   pfp = ptp = 0, and thus TNR = 1 and TPR = 0. These are the maximal and minimal
        #   values that a ranking score can take. If TNR is undefined, then PPV = 1 and
        #   NPV = 0. If TPR is undefined, then NPV = 1 and PPV = 0. If NPV is undefined,
        #   then TPR = 1 and TNR = 0.

        best_x = math.nan
        best_y = math.nan
        best_val = -math.inf

        def update_for_max(x, y, ranking_score):
            val = ranking_score(self._performance)

            nonlocal best_x
            nonlocal best_y
            nonlocal best_val

            if val > best_val:
                best_x = x
                best_y = y
                best_val = val

        for x, y, ranking_score in self._getRankingScoresAtCorners():
            update_for_max(x, y, ranking_score)

        return best_x, best_y, best_val

    def getExplanation(self) -> str:
        flavor_name = self.flavor.name
        performance = self.flavor.performance
        performance_name = performance.name
        ptn = performance.ptn
        pfp = performance.pfp
        pfn = performance.pfn
        ptp = performance.ptp

        parameterization = self.parameterization
        min_x, max_x, min_y, max_y = parameterization.getExtent()
        explanation = f"This Tile displays the flavor '{flavor_name}' for the performance '{performance_name}' (probabilities of a true negative, false positive, false negative, and true positive of, respectively, {ptn}, {pfp}, {pfn}, {ptp}), with the parameterization '{parameterization.name}'."

        if not self._showsCanonicalRankingScores():
            return explanation + self._explainForNonCanonicalConstraint()

        no_horizontal_gradient = math.isclose(ptn, ptp, abs_tol=1e-6)
        no_vertical_gradient = math.isclose(pfp, pfn, abs_tol=1e-6)

        score_tnr = RankingScore.getTrueNegativeRate()
        score_tpr = RankingScore.getTruePositiveRate()
        score_npv = RankingScore.getNegativePredictiveValue()
        score_ppv = RankingScore.getPositivePredictiveValue()
        score_a = RankingScore.getAccuracy()

        value_tnr = score_tnr(performance)
        value_tpr = score_tpr(performance)
        value_npv = score_npv(performance)
        value_ppv = score_ppv(performance)
        value_a = score_a(performance)

        def is_higher_or_equal(value_1, value_2):
            # Undefined values cannot be compared. The tolerance is for rounding errors.
            if math.isnan(value_1) or math.isnan(value_2):
                return True
            return value_1 >= value_2 - 1e-9

        for probability, what, score in (
            (performance._prior_neg(), "prior of the negative class", score_tnr),
            (performance._prior_pos(), "prior of the positive class", score_tpr),
            (
                performance._rate_neg(),
                "prediction rate for the negative class",
                score_npv,
            ),
            (
                performance._rate_pos(),
                "prediction rate for the positive class",
                score_ppv,
            ),
        ):
            if probability == 0.0:
                explanation += (
                    f" The {what} is zero, so the score '{score.name}' is undefined."
                )

        if (not no_horizontal_gradient) or (not no_vertical_gradient):
            # What is inside this "if" statement is correct. But this information is redundant
            # with what is already output hereinafter. So let's skip.

            _, _, minimized_val = self.minimize()
            _, _, maximized_val = self.maximize()
            explanation += f" The value taken by canonical ranking scores is between {minimized_val} and {maximized_val}."

            if isinstance(parameterization, ParameterizationDefault):
                volume_under_tile = _vut_default_param(ptn, pfp, pfn, ptp)
                explanation += f" The mean value over the Tile, called 'Volume Under Tile' (VUT) with the default parameterization, is equal to {volume_under_tile} (be careful as the score VUT cannot be used to rank)."

        # TODO: quels scores minimisent ? Quels sont leurs positions et noms ?
        # TODO: quels scores maximisent ? Quels sont leurs positions et noms ?
        # TODO: demander aux annotations les explanations de ce qu'elles ont dessiné.
        # TODO: quid du biais ?
        # TODO: quid du classificateur opposé (inverse?) obtenu en inversant les décisions ?

        if no_horizontal_gradient and no_vertical_gradient:
            explanation += "\nThis Tile is constant. This is because it is a very particular case in which the probabilities of a true negative and of a true positive are equal and the probabilities of a false positive and of a false negative are also equal. In other words, both class priors are equal to 0.5, the classifier is unbiased, and the opposite classifier is also unbiased."
            assert math.isclose(performance._prior_neg(), 0.5, abs_tol=1e-5)
            assert math.isclose(performance._prior_pos(), 0.5, abs_tol=1e-5)
            assert math.isclose(
                performance._prior_neg(), performance._rate_neg(), abs_tol=1e-5
            )
            assert math.isclose(
                performance._prior_pos(), performance._rate_pos(), abs_tol=1e-5
            )
            sentence = f" The value taken by all canonical ranking scores is {value_a}."
            explanation += sentence
            assert math.isclose(value_tnr, value_a, abs_tol=1e-5)
            assert math.isclose(value_tpr, value_a, abs_tol=1e-5)
            assert math.isclose(value_npv, value_a, abs_tol=1e-5)
            assert math.isclose(value_ppv, value_a, abs_tol=1e-5)
        elif ptn == 0.0 and ptp == 0.0:
            explanation += "\nThis Tile is constant. This is because all decisions are incorrect: the value taken by all canonical ranking scores is 0, wherever they are defined."
        elif pfp == 0.0 and pfn == 0.0:
            explanation += "\nThis Tile is constant. This is because all decisions are correct: the value taken by all canonical ranking scores is 1, wherever they are defined."
        elif no_horizontal_gradient:
            explanation += "\nThis Tile does not show any horizontal variation. This is because it is a very particular case in which the probabilities of a true negative and of a true positive are equal. The opposite classifier is unbiased. However, the classifier is biased."
            if pfn > pfp:
                explanation += "\nAs the probability of a false negative is higher than the probability of a false positive, the value taken by the canonical ranking scores"
                assert is_higher_or_equal(value_tnr, value_npv)
                assert is_higher_or_equal(value_ppv, value_tpr)
                explanation += " is minimized at the top of the Tile, where no importance is given to the false positives and is maximized at the bottom of the Tile, where no importance is given to the false negatives."
            if pfn < pfp:
                explanation += "\nAs the probability of a false negative is lower than the probability of a false positive, the value taken by the canonical ranking scores"
                assert is_higher_or_equal(value_npv, value_tnr)
                assert is_higher_or_equal(value_tpr, value_ppv)
                explanation += " is minimized at the bottom of the Tile, where no importance is given to the false negatives and is maximized at the top of the Tile, where no importance is given to the false positives."
        elif no_vertical_gradient:
            explanation += "\nThis Tile does not show any vertical variation. This is because it is a very particular case in which the probabilities of a false positive and of a false negative are equal. The classifier is unbiased. However, the opposite classifier is biased."
            if ptn > ptp:
                explanation += "\nAs the probability of a true negative is higher than the probability of a true positive, the value taken by the canonical ranking scores"
                assert is_higher_or_equal(value_npv, value_tpr)
                assert is_higher_or_equal(value_tnr, value_ppv)
                explanation += " is minimized at the right of the Tile, where no importance is given to the true negatives and is maximized at the left of the Tile, where no importance is given to the true positives."
            if ptn < ptp:
                explanation += "\nAs the probability of a true negative is lower than the probability of a true positive, the value taken by the canonical ranking scores"
                assert is_higher_or_equal(value_tpr, value_npv)
                assert is_higher_or_equal(value_ppv, value_tnr)
                explanation += " is minimized at the left of the Tile, where no importance is given to the true positives and is maximized at the right of the Tile, where no importance is given to the true negatives."
        else:
            explanation += "\nThere are some horizontal and some vertical variations. This means that both the classifier and its opposite are biased."
            if ptn < ptp:
                assert is_higher_or_equal(value_tpr, value_npv)
                assert is_higher_or_equal(value_ppv, value_tnr)
                explanation += " Values of canonical ranking scores increase towards the right of the Tile, which means that the probability of a true negative is lower that the probability of a true positive."
            if ptn > ptp:
                assert is_higher_or_equal(value_npv, value_tpr)
                assert is_higher_or_equal(value_tnr, value_ppv)
                explanation += " Values of canonical ranking scores increase towards the left of the Tile, which means that the probability of a true negative is higher that the probability of a true positive."
            if pfp < pfn:
                assert is_higher_or_equal(value_tnr, value_npv)
                assert is_higher_or_equal(value_ppv, value_tpr)
                explanation += " Values of canonical ranking scores increase towards the bottom of the Tile, which means that the probability of a false positive is lower that the probability of a false negative."
            if pfp > pfn:
                assert is_higher_or_equal(value_npv, value_tnr)
                assert is_higher_or_equal(value_tpr, value_ppv)
                explanation += " Values of canonical ranking scores increase towards the top of the Tile, which means that the probability of a false positive is higher that the probability of a false negative."

            if isinstance(parameterization, ParameterizationDefault):
                pencil = self.getPencil()
                vertex = pencil.getVertex()
                vertex_x = vertex.x
                vertex_y = vertex.y
                explanation += f"\nWith the parameterization '{parameterization}', the canonical ranking scores that take any given value are aligned, and these lines form a pencil whose vertex is located at ({vertex_x}, {vertex_y})."
                if ptn < ptp:
                    assert vertex_x <= min_x
                    explanation += " The fact that the vertex is on the left of the Tile means that the probability of a true negative is lower than the probability of a true positive."
                if ptn > ptp:
                    assert vertex_x >= max_x
                    explanation += " The fact that the vertex is on the right of the Tile means that the probability of a true negative is higher than the probability of a true positive."
                if pfp < pfn:
                    assert vertex_y <= min_y
                    explanation += " The fact that the vertex is below the Tile means that the probability of a false positive is lower than the probability of a false negative."
                if pfp > pfn:
                    assert vertex_y >= max_y
                    explanation += " The fact that the vertex is above the Tile means that the probability of a false positive is higher than the probability of a false negative."
            else:
                # TODO: how can we have an explanation for another parameterization?
                pass

        return explanation

    def _explainForNonCanonicalConstraint(self) -> str:
        performance = self.flavor.performance
        constraint = self._getConstraintForValues()
        scores = "ranking scores that satisfy this constraint"
        explanation = (
            " The importances of the ranking scores shown on this Tile satisfy a constraint that "
            f"is not the canonical one ({constraint})."
        )

        if performance.ptn == 0.0 and performance.ptp == 0.0:
            return explanation + (
                "\nThis Tile is constant. This is because all decisions are incorrect: the value "
                f"taken by all {scores} is 0, wherever they are defined."
            )
        if performance.pfp == 0.0 and performance.pfn == 0.0:
            return explanation + (
                "\nThis Tile is constant. This is because all decisions are correct: the value "
                f"taken by all {scores} is 1, wherever they are defined."
            )

        _, _, min_val = self.minimize()
        _, _, max_val = self.maximize()

        # See the comments in _getRankingScoresAtCorners. The value depends on the first
        # parameter through a weighted mean of P(tn)/w_tn and P(tp)/w_tp, and on the second one
        # through a weighted mean of P(fp)/w_fp and P(fn)/w_fn.
        w_tn, w_fp, w_fn, w_tp = (abs(c) for c in constraint.components)
        tn = performance.ptn / w_tn
        fp = performance.pfp / w_fp
        fn = performance.pfn / w_fn
        tp = performance.ptp / w_tp
        no_horizontal_gradient = math.isclose(tn, tp, rel_tol=1e-6)
        no_vertical_gradient = math.isclose(fp, fn, rel_tol=1e-6)

        if no_horizontal_gradient and no_vertical_gradient:
            return explanation + (
                f"\nThis Tile is constant. The value taken by all {scores} is {max_val}."
            )

        explanation += (
            f" The value taken by the {scores} is between {min_val} and {max_val}.\n"
        )
        if no_horizontal_gradient:
            explanation += "This Tile does not show any horizontal variation."
        else:
            side = "right" if tn < tp else "left"
            explanation += f"The values increase towards the {side} of the Tile."
        if no_vertical_gradient:
            explanation += " This Tile does not show any vertical variation."
        else:
            side = "bottom" if fp < fn else "top"
            explanation += f" The values increase towards the {side} of the Tile."
        return explanation
