# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from sorbetto.importance import Importance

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
