# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from sorbetto.importance import (
    ConstraintImportanceAdaptedToPredictionRates,
    ConstraintLinearHomogeneousOnImportance,
    Importance,
)

from ._parameterization_focused import ParameterizationFocused


class ParameterizationAdaptedToPredictionRates(ParameterizationFocused):
    r"""
    This parameterization is adapted to given prediction rates :math:`(\tau_-, \tau_+)`.
    It is the particular case of :class:`ParameterizationFocused` in which the focus is

    .. math::
        \left( I_{focus}(tn), I_{focus}(fp), I_{focus}(fn), I_{focus}(tp) \right)
        = \left( \tau_+, \tau_-, \tau_+, \tau_- \right)

    For the performances with these prediction rates, the ranking score
    :math:`R_{I_{focus}}`, placed at the center of the Tile, is the macro-averaged
    precision with equal class weights, :math:`\frac12 NPV + \frac12 PPV`.
    See :meth:`sorbetto.ranking.RankingScore.getMacroAveragedPrecision`.

    When :math:`\tau_- = \tau_+`, the two parameters are those of
    :class:`ParameterizationDefault`.
    """

    def __init__(self, ratePos: float, name: str | None = None):
        r"""
        Args:
            ratePos (float): The rate of positive predictions, :math:`\tau_+\in(0,1)`.
            name (str | None, optional): the name of the parameterization. By default,
                it is based on the prediction rates.
        """
        assert isinstance(ratePos, float)
        assert ratePos > 0.0
        assert ratePos < 1.0
        self._ratePos = ratePos
        rateNeg = 1.0 - ratePos

        # When P(tn) + P(fn) = rateNeg and P(fp) + P(tp) = ratePos, we have:
        #     I_focus(tn) P(tn) + I_focus(tp) P(tp)
        #         = ratePos P(tn) + rateNeg P(tp)
        #         = rateNeg ratePos ( NPV + PPV )
        #     I_focus(fp) P(fp) + I_focus(fn) P(fn)
        #         = rateNeg P(fp) + ratePos P(fn)
        #         = rateNeg ratePos ( ( 1 - PPV ) + ( 1 - NPV ) )
        # The sum of both is 2 rateNeg ratePos. So, the ranking score at the center of
        # the Tile is ( NPV + PPV ) / 2, that is, the macro-averaged precision.
        suffix = "prediction rates ({:g}, {:g})".format(rateNeg, ratePos)
        focus = Importance(
            ratePos,
            rateNeg,
            ratePos,
            rateNeg,
            name="importance adapted to the {}".format(suffix),
        )
        if name is None:
            name = "adapted to the {}".format(suffix)
        ParameterizationFocused.__init__(self, focus, name)

    def getRateNeg(self):
        return 1.0 - self._ratePos

    def getRatePos(self):
        return self._ratePos

    def getImportanceVectorized(
        self,
        param1: np.ndarray,
        param2: np.ndarray,
        constraintOnImportances: ConstraintLinearHomogeneousOnImportance,
    ) -> np.ndarray:
        # This method is overridden for performance only. The parent class gives the same
        # result, up to rounding errors. The optimization is only valid when the constraint
        # and the parameterization are adapted to the same prediction rates.
        if (
            not isinstance(
                constraintOnImportances, ConstraintImportanceAdaptedToPredictionRates
            )
            or constraintOnImportances.getRatePos() != self._ratePos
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
        #     rateNeg I(tn) + ratePos I(tp)
        #         = rateNeg ratePos (1-param1) + ratePos rateNeg param1
        #         = rateNeg ratePos
        #     ratePos I(fp) + rateNeg I(fn)
        #         = ratePos rateNeg (1-param2) + rateNeg ratePos param2
        #         = rateNeg ratePos
        # So, we only have to choose the scale, such that the importance values sum up to 2.
        itn = self._focus.itn * (1.0 - param1)
        ifp = self._focus.ifp * (1.0 - param2)
        ifn = self._focus.ifn * param2
        itp = self._focus.itp * param1
        scale = 2.0 / (itn + ifp + ifn + itp)
        return np.stack([itn * scale, ifp * scale, ifn * scale, itp * scale], axis=-1)
