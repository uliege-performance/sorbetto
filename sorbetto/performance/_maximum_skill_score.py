# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sorbetto.core.matplotlib_utils import _drawValuesInROC, _setupROC

from ._abstract_score import AbstractScore
from ._two_class_classification_performance import TwoClassClassificationPerformance


class MaximumSkillScore(AbstractScore):
    r"""
    The maximum value of the skill over all application-specific preferences, that is over all
    importances :math:`I`:

    .. math::
        P \mapsto \max_I Skill_I(P) = 2 \max ( SNPV(P), SPPV(P) ) - 1

    where :math:`Skill_I` is the skill score (see :class:`sorbetto.ranking.SkillScore`) for which
    the trivially achievable performances are all the non-informative ones with the same class
    priors as :math:`P`, and where :math:`SNPV` and :math:`SPPV` are the standardized negative
    and positive predictive values.

    It depends only on the true negative and true positive rates. With Youden's index
    :math:`J = TNR + TPR - 1`:

    .. math::
        \max_I Skill_I = \begin{cases}
            \frac{ J }{ 1 - | TPR - TNR | } & \text{if } J > 0 \\
            \frac{ J }{ 1 + | TPR - TNR | } & \text{if } J \le 0
        \end{cases}

    So, contrary to the skill scores themselves, there is no need to fix the class priors: this
    score can be used on all performances. The values are in :math:`[-1,1]`. They are zero for
    the non-informative performances, positive for those that are above them in ROC, and
    negative for those that are below.

    **Degenerate cases.** When one of the class priors is zero, always predicting the other class
    is perfect. The score is then :math:`-1`, or undefined (NaN) if the performance is also
    perfect, because the skill is then undefined for all preferences.

    **This score should not be used to rank.** The preferences for which the skill is maximal
    are not the same for all performances. As a consequence, combining two performances can
    give a performance whose value is lower than both. For example, with balanced class priors,
    the value is 1 for both :math:`(TNR,TPR)=(1,0.3)` and :math:`(TNR,TPR)=(0.3,1)`, but 0.3 for
    their mean, :math:`(TNR,TPR)=(0.65,0.65)`.

    See :cite:t:`Pierard2026Skill-arxiv`, Theorem 15, and
    :meth:`sorbetto.tile.SkillTile.getMaximumSkill`.
    """

    def __init__(
        self,
        name: str | None = None,
        abbreviation: str | None = None,
        symbol: str | None = None,
    ):
        """
        Args:
            name (str | None, optional): full name of the score. Defaults to None.
            abbreviation (str | None, optional): short name of the score.
                Defaults to None.
            symbol (str | None, optional): symbol used to represent the score.
                Defaults to None.
        """
        AbstractScore.__init__(
            self,
            "Maximum Skill",
            None,
            r"$\max_I Skill_I$",
            name,
            abbreviation,
            symbol,
        )

    @staticmethod
    def _compute(
        fpr: float | np.ndarray, tpr: float | np.ndarray
    ) -> float | np.ndarray:
        """
        Computes the values of the score for some point(s) in ROC.
        """
        # SNPV = TNR / ( TNR + FNR )  =>  2 SNPV - 1 = ( TNR - FNR ) / ( TNR + FNR )
        # SPPV = TPR / ( TPR + FPR )  =>  2 SPPV - 1 = ( TPR - FPR ) / ( TPR + FPR )
        #
        # With J = TNR + TPR - 1 and D = TPR - TNR, we have
        #     TNR - FNR = TPR - FPR = J
        #     TNR + FNR = 1 - D
        #     TPR + FPR = 1 + D
        #
        # So, max ( 2 SNPV - 1 , 2 SPPV - 1 ) = max ( J / ( 1 - D ) , J / ( 1 + D ) ), and
        #     - if J > 0, the maximum is for the smallest denominator, 1 - |D|
        #     - if J < 0, the maximum is for the largest denominator, 1 + |D|
        #
        # When |D| = 1, the predicted class is always the same, J = 0, and one of SNPV and SPPV
        # is undefined. The other one gives 0, as does the formula for J <= 0.
        tnr = 1.0 - fpr
        J = tpr - fpr
        D = np.abs(tpr - tnr)
        value = J / np.where(J > 0.0, 1.0 - D, 1.0 + D)
        # Because of rounding errors, the value can be slightly out of the bounds.
        return np.clip(value, -1.0, 1.0)

    def __call__(self, performance: TwoClassClassificationPerformance) -> float:
        """
        Computes the value taken by this score for a performance.

        Args:
            performance (TwoClassClassificationPerformance): The performance.

        Returns:
            float: The value of the score, or NaN when it is undefined.
        """
        assert isinstance(performance, TwoClassClassificationPerformance)
        pfp = performance.pfp
        pfn = performance.pfn
        priorNeg = performance.ptn + pfp
        priorPos = pfn + performance.ptp
        if priorNeg == 0.0 or priorPos == 0.0:
            return math.nan if pfp == 0.0 and pfn == 0.0 else -1.0
        return float(
            MaximumSkillScore._compute(pfp / priorNeg, performance.ptp / priorPos)
        )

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
        Displays the score in the ROC space.
        See https://en.wikipedia.org/wiki/Receiver_operating_characteristic

        The values do not depend on the class priors.

        Args:
            fig (Figure): The matplotlib.pyplot Figure to use for drawing.
            ax (Axes): The matplotlib.pyplot Axes to use for drawing.
            priorPos (float | None, optional): prior of the positive class
                :math:`\pi_+ \in (0,1)`. It is used only to show the priors, unbiased, and
                opposite unbiased points. Defaults to None, in which case they are not shown.
            resolution (int, optional): number of values of FPR and of TPR for which the score
                is computed. Defaults to 1001.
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
        if priorPos is not None:
            assert isinstance(priorPos, float)
            assert priorPos > 0.0
            assert priorPos < 1.0
        assert isinstance(resolution, int)
        assert resolution > 1
        assert resolution <= 10000

        vec_fpr = vec_tpr = np.linspace(0, 1, num=resolution)
        mat_fpr, mat_tpr = np.meshgrid(vec_fpr, vec_tpr, indexing="xy")
        mat_values = MaximumSkillScore._compute(mat_fpr, mat_tpr)

        _drawValuesInROC(
            fig,
            ax,
            mat_values,
            vmin=-1.0,
            vmax=1.0,
            label=self.longLabel,
            colormap="RdYlGn",
            color_iso_value_lines="black",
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
        return f"Maximum Skill Score: {self.longLabel}"
