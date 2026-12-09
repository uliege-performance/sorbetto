# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np

from sorbetto.geometry._linear_fractional_transformation import (
    LinearFractionalTransformation,
)
from sorbetto.performance._constraint_fixed_class_priors import (
    ConstraintFixedClassPriors,
)
from sorbetto.performance._constraint_fixed_prediction_rates import (
    ConstraintFixedPredictionRates,
)
from sorbetto.performance._finite_set_of_two_class_classification_performances import (
    FiniteSetOfTwoClassClassificationPerformances,
)
from sorbetto.performance._performance_ordering_induced_by_one_score import (
    PerformanceOrderingInducedByOneScore,
)
from sorbetto.performance._two_class_classification_performance import (
    TwoClassClassificationPerformance,
)
from sorbetto.ranking._constraint_canonical import ConstraintCanonical
from sorbetto.ranking._constraint_importance_adapted_to_class_priors import (
    ConstraintImportanceAdaptedToClassPriors,
)
from sorbetto.ranking._constraint_importance_adapted_to_prediction_rates import (
    ConstraintImportanceAdaptedToPredictionRates,
)
from sorbetto.ranking._constraint_linear_homogeneous_on_importance import (
    ConstraintLinearHomogeneousOnImportance,
)
from sorbetto.ranking._importance import Importance
from sorbetto.ranking._ranking_score import RankingScore


class PerformanceOrderingsInterpolator:
    """
    This class implements the theory developed in :cite:t:`Pierard2026TheOptimal-arxiv`
    to interpolate between two performance orderings induced by two ranking scores.
    """

    # TODO: add a method to retrieve the weight from a score on the shortest path.
    # TODO: how can we draw it as an annotation?

    def __init__(
        self,
        ordering_1: PerformanceOrderingInducedByOneScore,
        ordering_2: PerformanceOrderingInducedByOneScore,
        constraint_on_performances: ConstraintFixedClassPriors
        | ConstraintFixedPredictionRates
        | None,
    ):
        self._constraint_on_performances = constraint_on_performances
        self._constraint_on_importances = self._chooseConstraintOnImportances()
        self._importance_1 = self._getImportances(ordering_1)
        self._importance_2 = self._getImportances(ordering_2)
        if constraint_on_performances is None:
            i_1 = self._importance_1
            a_1 = i_1.itp / (i_1.itn + i_1.itp)
            b_1 = i_1.ifn / (i_1.ifp + i_1.ifn)
            i_2 = self._importance_2
            a_2 = i_2.itp / (i_2.itn + i_2.itp)
            b_2 = i_2.ifn / (i_2.ifp + i_2.ifn)
            same_a = math.isclose(a_1, a_2, abs_tol=1e-6)
            same_b = math.isclose(b_1, b_2, abs_tol=1e-6)
            assert same_a or same_b
        self._generator = self._getMeanGenerator()

    def _chooseConstraintOnImportances(self) -> ConstraintLinearHomogeneousOnImportance:
        constraint = self._constraint_on_performances
        if constraint is None:
            return ConstraintCanonical()
        elif isinstance(constraint, ConstraintFixedClassPriors):
            return ConstraintImportanceAdaptedToClassPriors(constraint.getPriorPos())
        elif isinstance(constraint, ConstraintFixedPredictionRates):
            return ConstraintImportanceAdaptedToPredictionRates(constraint.getRatePos())
        else:
            assert False, "Constraint type not supported"

    def _getImportances(
        self,
        ordering: PerformanceOrderingInducedByOneScore,
    ) -> Importance:
        """
        Returns the importances corresponding to the given ordering and constraint.
        """
        constraint_on_performances = self._constraint_on_performances
        assert isinstance(ordering, PerformanceOrderingInducedByOneScore)
        score = ordering.score
        assert isinstance(score, RankingScore)
        importance = score.importance
        itn = importance.itn
        ifp = importance.ifp
        ifn = importance.ifn
        itp = importance.itp
        if constraint_on_performances is None:
            # We have a constraint on the importance values as we want to be in
            # the plane Itn + Itp = Ifp + Ifn. This is not strictly necessary,
            # but like this the interpolation is independent of which score has
            # been chosen to induce the ordering.
            a = itp / (itn + itp)
            b = ifn / (ifp + ifn)
            itn = 1.0 - a
            ifp = 1.0 - b
            ifn = b
            itp = a
        elif isinstance(constraint_on_performances, ConstraintFixedClassPriors):
            prior_neg = constraint_on_performances.getPriorNeg()
            prior_pos = constraint_on_performances.getPriorPos()
            # We have a constraint on the importance values as we want to be in
            # the plane Itn prior_neg + Itp prior_pos = Ifp prior_neg + Ifn prior_pos.
            adapted_a = (itp * prior_pos) / (itn * prior_neg + itp * prior_pos)
            adapted_b = (ifn * prior_pos) / (ifp * prior_neg + ifn * prior_pos)
            itn = prior_pos * (1.0 - adapted_a)
            ifp = prior_pos * (1.0 - adapted_b)
            ifn = prior_neg * adapted_b
            itp = prior_neg * adapted_a
        elif isinstance(constraint_on_performances, ConstraintFixedPredictionRates):
            rate_neg = constraint_on_performances.getRateNeg()
            rate_pos = constraint_on_performances.getRatePos()
            # We have a constraint on the importance values as we want to be in
            # the plane Itn rate_neg + Itp rate_pos = Ifp rate_pos + Ifn rate_neg.
            adapted_a = (itp * rate_pos) / (itn * rate_neg + itp * rate_pos)
            adapted_b = (ifn * rate_neg) / (ifp * rate_pos + ifn * rate_neg)
            itn = rate_pos * (1.0 - adapted_a)
            ifp = rate_neg * (1.0 - adapted_b)
            ifn = rate_pos * adapted_b
            itp = rate_neg * adapted_a
        else:
            assert False, "Constraint type not supported"
        good_importance = Importance(itn, ifp, ifn, itp)
        assert self._constraint_on_importances(good_importance)
        return good_importance

    def getImportance1(self) -> Importance:
        """
        Returns the first chosen importance.
        """
        return self._importance_1

    def getImportance2(self) -> Importance:
        """
        Returns the second chosen importance.
        """
        return self._importance_2

    def getInterpolatedImportance(self, weight: float) -> Importance:
        """
        Returns the interpolated importance between the two importances
        corresponding to the two orderings, with the given weight. A weight
        out of the :math:`[0,1]` range can be given. In this case, it is
        an extrapolation. Note that an exception is raised when the extrapolated
        importance is not licit (it has negative values).
        """
        assert isinstance(weight, float)
        itn = (1.0 - weight) * self._importance_1.itn + weight * self._importance_2.itn
        ifp = (1.0 - weight) * self._importance_1.ifp + weight * self._importance_2.ifp
        ifn = (1.0 - weight) * self._importance_1.ifn + weight * self._importance_2.ifn
        itp = (1.0 - weight) * self._importance_1.itp + weight * self._importance_2.itp
        importance = Importance(itn, ifp, ifn, itp)
        assert self._constraint_on_importances(importance)
        return importance

    def getPerformanceOrdering1(self) -> PerformanceOrderingInducedByOneScore:
        """
        Returns the first performance ordering.
        """
        score = RankingScore(self._importance_1)
        ordering = PerformanceOrderingInducedByOneScore(score)
        return ordering

    def getPerformanceOrdering2(self) -> PerformanceOrderingInducedByOneScore:
        """
        Returns the second performance ordering.
        """
        score = RankingScore(self._importance_2)
        ordering = PerformanceOrderingInducedByOneScore(score)
        return ordering

    def getInterpolatedPerformanceOrdering(
        self, weight: float
    ) -> PerformanceOrderingInducedByOneScore:
        """
        Returns the interpolated performance ordering between the two orderings, with the given weight.
        """
        importance = self.getInterpolatedImportance(weight)
        score = RankingScore(importance)
        ordering = PerformanceOrderingInducedByOneScore(score)
        return ordering

    def _getMeanGenerator(self) -> LinearFractionalTransformation:
        """
        Returns the linear fractional transformation (a.k.a. homography) :math:`f`
        that generates the :math:`f`-mean for this interpolation.
        """
        i_1 = self._importance_1
        a_1 = i_1.itp / (i_1.itn + i_1.itp)
        b_1 = i_1.ifn / (i_1.ifp + i_1.ifn)
        i_2 = self._importance_2
        a_2 = i_2.itp / (i_2.itn + i_2.itp)
        b_2 = i_2.ifn / (i_2.ifp + i_2.ifn)

        constraint_on_performances = self._constraint_on_performances
        if constraint_on_performances is None:
            if math.isclose(a_1, a_2, abs_tol=1e-6):
                # Returns the function f such that f(x)=1/x
                a = 0.0
                b = 1.0
                c = 1.0
                d = 0.0
                return LinearFractionalTransformation(a, b, c, d)
            if math.isclose(b_1, b_2, abs_tol=1e-6):
                # Returns the function f such that f(x)=1/(1-x)
                a = 0.0
                b = 1.0
                c = -1.0
                d = 1.0
                return LinearFractionalTransformation(a, b, c, d)
            assert False
        if isinstance(constraint_on_performances, ConstraintFixedClassPriors):
            prior_neg = constraint_on_performances.getPriorNeg()
            prior_pos = constraint_on_performances.getPriorPos()
            adapted_a_1 = a_1 * prior_pos / ((1.0 - a_1) * prior_neg + a_1 * prior_pos)
            adapted_b_1 = b_1 * prior_pos / ((1.0 - b_1) * prior_neg + b_1 * prior_pos)
            adapted_a_2 = a_2 * prior_pos / ((1.0 - a_2) * prior_neg + a_2 * prior_pos)
            adapted_b_2 = b_2 * prior_pos / ((1.0 - b_2) * prior_neg + b_2 * prior_pos)
            da = adapted_a_2 - adapted_a_1
            db = adapted_b_2 - adapted_b_1
            a = da
            b = da - db
            c = db - da
            d = da
            return LinearFractionalTransformation(a, b, c, d)
        if isinstance(constraint_on_performances, ConstraintFixedPredictionRates):
            rate_neg = constraint_on_performances.getRateNeg()
            rate_pos = constraint_on_performances.getRatePos()
            adapted_a_1 = a_1 * rate_pos / ((1.0 - a_1) * rate_neg + a_1 * rate_pos)
            adapted_b_1 = b_1 * rate_neg / ((1.0 - b_1) * rate_pos + b_1 * rate_neg)
            adapted_a_2 = a_2 * rate_pos / ((1.0 - a_2) * rate_neg + a_2 * rate_pos)
            adapted_b_2 = b_2 * rate_neg / ((1.0 - b_2) * rate_pos + b_2 * rate_neg)
            da = adapted_a_2 - adapted_a_1
            db = adapted_b_2 - adapted_b_1
            a = da
            b = da + db
            c = -da - db
            d = da
            return LinearFractionalTransformation(a, b, c, d)
        assert False, "Constraint type not supported"

    def getMeanGenerator(self) -> LinearFractionalTransformation:
        """
        Returns the linear fractional transformation (a.k.a. homography) :math:`f`
        that generates the :math:`f`-mean for this interpolation.
        """
        return self._generator

    def getWeightForEquivalence(
        self,
        pi: TwoClassClassificationPerformance,
        pj: TwoClassClassificationPerformance,
    ) -> float:
        """
        Returns the interpolation weight for which the performance ordering puts
        the performances :math:`P_i` and :math:`P_j` on an equal footing.

        If the two performances are put on an equal footing by both initial orderings,
        then the two performances are equivalent for all interpolated or extrapolated
        orderings, and any weight is a solution. In this case, not a number is returned.

        Otherwise, the solution is unique. A weight out of the :math:`[0,1]` range
        means that it is an extrapolation rather than an interpolation.

        In some cases, there is no useful solution. In such a case, the returned
        weight leads to an extrapolated importance with some negative value(s).
        """
        score_1 = RankingScore(self._importance_1)
        score_2 = RankingScore(self._importance_2)
        f = self.getMeanGenerator()
        f_s1_pi = f(score_1(pi))
        f_s1_pj = f(score_1(pj))
        f_s2_pi = f(score_2(pi))
        f_s2_pj = f(score_2(pj))
        psi = (f_s1_pi - f_s1_pj) / (f_s2_pi - f_s2_pj)
        return psi / (psi - 1.0)

    def getKendallOptimalTradeoffWeight(
        self, performances: FiniteSetOfTwoClassClassificationPerformances, q: float = 50
    ) -> float:
        """_summary_

        Args:
            performances (FiniteSetOfTwoClassClassificationPerformances): the performances to rank.
            q (float, optional): Percentage for the percentile to compute, between 0 and 100 inclusive. Defaults to 50.

        Returns:
            float: an interpolation weight.
        """
        assert isinstance(performances, FiniteSetOfTwoClassClassificationPerformances)
        score_1 = RankingScore(self._importance_1)
        score_2 = RankingScore(self._importance_2)
        f = self.getMeanGenerator()
        f_s1_p = [f(score_1(p)) for p in performances]
        f_s2_p = [f(score_2(p)) for p in performances]
        N = len(performances)
        ws = list()
        ws.append(0.0)
        ws.append(1.0)
        for i in range(N):
            for j in range(i):
                f_s1_pi = f_s1_p[i]
                f_s1_pj = f_s1_p[j]
                f_s2_pi = f_s2_p[i]
                f_s2_pj = f_s2_p[j]
                psi = (f_s1_pi - f_s1_pj) / (f_s2_pi - f_s2_pj)
                w = psi / (psi - 1.0)
                if not math.isfinite(w):
                    continue
                if w < 0:
                    continue
                if w > 1:
                    continue
                ws.append(w)
        return np.percentile(ws, q)
