# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from sorbetto.importance import (
    ConstraintImportanceAdaptedToClassPriors,
    ConstraintLinearHomogeneousOnImportance,
    Importance,
)

from ._parameterization_focused import ParameterizationFocused


class ParameterizationAdaptedToClassPriors(ParameterizationFocused):
    r"""
    This parameterization is adapted to given class priors :math:`(\pi_-, \pi_+)`. It is
    the particular case of :class:`ParameterizationFocused` in which the focus is

    .. math::
        \left( I_{focus}(tn), I_{focus}(fp), I_{focus}(fn), I_{focus}(tp) \right)
        = \left( \pi_+, \pi_+, \pi_-, \pi_- \right)

    For the performances with these class priors, the ranking score
    :math:`R_{I_{focus}}`, placed at the center of the Tile, is the balanced accuracy.
    See :meth:`sorbetto.ranking.RankingScore.getBalancedAccuracy`.

    When :math:`\pi_- = \pi_+`, the two parameters are those of
    :class:`ParameterizationDefault`.
    """

    def __init__(self, priorPos: float, name: str | None = None):
        r"""
        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.
            name (str | None, optional): the name of the parameterization. By default,
                it is based on the class priors.
        """
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        self._priorPos = priorPos
        priorNeg = 1.0 - priorPos

        # When P(tn) + P(fp) = priorNeg and P(fn) + P(tp) = priorPos, we have:
        #     I_focus(tn) P(tn) + I_focus(tp) P(tp)
        #         = priorPos P(tn) + priorNeg P(tp)
        #         = priorNeg priorPos ( TNR + TPR )
        #     I_focus(fp) P(fp) + I_focus(fn) P(fn)
        #         = priorPos P(fp) + priorNeg P(fn)
        #         = priorNeg priorPos ( ( 1 - TNR ) + ( 1 - TPR ) )
        # The sum of both is 2 priorNeg priorPos. So, the ranking score at the center of
        # the Tile is ( TNR + TPR ) / 2, that is, the balanced accuracy.
        suffix = "class priors ({:g}, {:g})".format(priorNeg, priorPos)
        focus = Importance(
            priorPos,
            priorPos,
            priorNeg,
            priorNeg,
            name="importance adapted to the {}".format(suffix),
        )
        if name is None:
            name = "adapted to the {}".format(suffix)
        ParameterizationFocused.__init__(self, focus, name)

    def getPriorNeg(self):
        return 1.0 - self._priorPos

    def getPriorPos(self):
        return self._priorPos

    def getImportanceVectorized(
        self,
        param1: np.ndarray,
        param2: np.ndarray,
        constraintOnImportances: ConstraintLinearHomogeneousOnImportance,
    ) -> np.ndarray:
        # This method is overridden for performance only. The parent class gives the same
        # result, up to rounding errors. The optimization is only valid when the constraint
        # and the parameterization are adapted to the same class priors.
        if (
            not isinstance(
                constraintOnImportances, ConstraintImportanceAdaptedToClassPriors
            )
            or constraintOnImportances.getPriorPos() != self._priorPos
        ):
            return super().getImportanceVectorized(
                param1, param2, constraintOnImportances
            )

        assert isinstance(param1, np.ndarray)
        assert isinstance(param2, np.ndarray)
        assert np.all(param1 >= 0.0)
        assert np.all(param1 <= 1.0)
        assert np.all(param2 >= 0.0)
        assert np.all(param2 <= 1.0)
        assert param1.shape == param2.shape

        # The importance ( I_focus(tn) (1-param1), I_focus(fp) (1-param2),
        # I_focus(fn) param2, I_focus(tp) param1 ) has the given parameters. It already
        # satisfies the constraint, as both sides are constant and equal:
        #     priorNeg I(tn) + priorPos I(tp)
        #         = priorNeg priorPos (1-param1) + priorPos priorNeg param1
        #         = priorNeg priorPos
        #     priorNeg I(fp) + priorPos I(fn)
        #         = priorNeg priorPos (1-param2) + priorPos priorNeg param2
        #         = priorNeg priorPos
        # So, we only have to choose the scale, such that the importance values sum up to 2.
        itn = self._focus.itn * (1.0 - param1)
        ifp = self._focus.ifp * (1.0 - param2)
        ifn = self._focus.ifn * param2
        itp = self._focus.itp * param1
        scale = 2.0 / (itn + ifp + ifn + itp)
        return np.stack([itn * scale, ifp * scale, ifn * scale, itp * scale], axis=-1)
