# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

from sorbetto.importance._importance import Importance
from sorbetto.importance._linear_interpolation_of_importances import (
    LinearInterpolationOfImportances,
)
from sorbetto.performance._performance_ordering_induced_by_one_score import (
    PerformanceOrderingInducedByOneScore,
)
from sorbetto.ranking._ranking_score import RankingScore


class PerformanceOrderingInducedByRankingScores(PerformanceOrderingInducedByOneScore):
    """
    This class represents the performance ordering induced by all the ranking
    scores :math:`R_I` sharing the same values for :math:`a(I)=\\frac{I(tp)}{I(tn)+I(tp)}`
    and :math:`b(I)=\\frac{I(fn)}{I(fp)+I(fn)}`.
    """

    # TODO: add rank correlations for a given finite set of performances
    # .     or a given distribution of performances (or in the parent class?)
    # TODO: add Kendall distance for a given finite set of performances
    # .     or a given distribution of performances (or in the parent class?)
    # TODO: add Spearman distance for a given finite set of performances
    # .     or a given distribution of performances (or in the parent class?)

    # TODO: add our (yet unpublished) estimators for Kendall tau and Kendall distance
    # .     for the uniform distribution of performances, the uniform distribution of
    # .     performances with fixed priors, and the uniform distribution of performances
    # .     with fixed rates.

    def __init__(self, *args):
        """
        Instantiates a performance ordering based on either a ranking score
        or coordinates :math:`(a,b)`.
        """
        if len(args) == 1:
            (score,) = args
            assert isinstance(score, RankingScore)
            importance = score.importance
            itn = importance.itn
            ifp = importance.ifp
            ifn = importance.ifn
            itp = importance.itp
            a = itp / (itn + itp)
            b = ifn / (ifp + ifn)
        elif len(args) == 2:
            a, b = args
            assert isinstance(a, float)
            assert 0.0 <= a and a <= 1.0
            assert isinstance(b, float)
            assert 0.0 <= b and b <= 1.0
        else:
            assert False

        self._a = a
        self._b = b
        score = self.getCanonicalRankingScore()
        name = "performance ordering for (a,b)=({:g},{:g})".format(a, b)
        PerformanceOrderingInducedByOneScore.__init__(self, score, name)

    def getCanonicalRankingScore(self) -> RankingScore:
        """
        Construct the ranking score with canonical importance values (ie,
        :math:`I(tn)+I(tp)=I(fp)+I(fn)`) that induces this performance ordering.

        Returns:
            RankingScore: _description_
        """
        a = self._a
        b = self._b
        itn = 1.0 - a
        ifp = 1.0 - b
        ifn = b
        itp = a
        canonical_importance = Importance(itn, ifp, ifn, itp)
        name = "canonical ranking score for (a,b)=({:g},{:g})".format(a, b)
        return RankingScore(canonical_importance, name=name)

    @property
    def a(self) -> float:
        """
        The value of :math:`a(I)=\\frac{I(tp)}{I(tn)+I(tp)}` corresponding to this performance ordering.
        """
        return self._a

    @property
    def b(self) -> float:
        """
        The value of :math:`b(I)=\\frac{I(fn)}{I(fp)+I(fn)}`` corresponding to this performance ordering.
        """
        return self._b

    def getImportances(self) -> LinearInterpolationOfImportances:
        a = self._a
        b = self._b
        importance_1 = Importance(1.0 - a, 0.0, 0.0, a)
        importance_2 = Importance(0.0, 1.0 - b, b, 0.0)
        return LinearInterpolationOfImportances(importance_1, importance_2)

    def __eq__(self, other):
        if not isinstance(other, PerformanceOrderingInducedByRankingScores):
            return False
        if not math.isclose(self.a, other.a, abs_tol=1e-6):
            return False
        if not math.isclose(self.b, other.b, abs_tol=1e-6):
            return False
        return True
