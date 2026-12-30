# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

from sorbetto.importance import Importance
from sorbetto.math import LinearFractionalTransformation
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)

from ._ranking_score import RankingScore
from ._transformed_ranking_score import TransformedRankingScore, _parsePriorOrRate


class SkillScore(TransformedRankingScore):
    r"""
    The skill score :math:`Skill_I` tailored to the application-specific preferences given by
    the importance :math:`I`. It is obtained by correcting the ranking score :math:`R_I` with
    the help of a reference value :math:`r\in[0,1]`:

    .. math::
        Skill_I = \frac{ (1-r) R_I - r (1-R_I) }{ (1-r) R_I + r (1-R_I) }
        = \frac{ R_I - r }{ (1-2r) R_I + r }

    This is a three-point correction: the values :math:`0`, :math:`r`, and :math:`1` of
    :math:`R_I` are mapped to, respectively, :math:`-1`, :math:`0`, and :math:`1`.

    **Reference value.** It is the value of :math:`R_I` for the best performance(s) among those
    that are considered as trivially achievable, :math:`\mathbb{P}_{trivial}`:

    .. math::
        r = \max_{P \in \mathbb{P}_{trivial}} R_I(P)

    The performances for which :math:`R_I` is undefined are ignored.

    **Performance ordering.** When :math:`0<r<1`, the skill score induces the same performance
    ordering as :math:`R_I`. Moreover, it depends on the importance only through this ordering:
    correcting any other ranking score that induces the same ordering, for the same trivially
    achievable performances, gives the same skill score.

    **Degenerate cases.** When :math:`r=1`, the skill score is :math:`-1` for all performances
    such that :math:`R_I<1`, and undefined (NaN) when :math:`R_I=1`. When :math:`r=0`, it is
    :math:`1` for all performances such that :math:`R_I>0`, and undefined (NaN) when
    :math:`R_I=0`. The ordering is then not the one induced by :math:`R_I`, see
    :meth:`sorbetto.ranking.TransformedRankingScore.inducesSamePerformanceOrdering`. For
    example, :math:`r=1` for the true negative rate when the class priors are fixed, because
    it is maximized by always predicting the negative class.

    There is a static method for each of the skill scores that have their own symbol in the paper:
    :meth:`getAlpha`, :meth:`getBeta`, :meth:`getVarkappa`, and :meth:`getPhi`. They are for fixed
    class priors.

    See :cite:t:`Pierard2026Skill-arxiv`.
    """

    def __init__(
        self,
        importance: Importance,
        reference: float
        | FiniteSetOfTwoClassClassificationPerformances
        | ConstraintFixedClassPriors
        | ConstraintFixedPredictionRates,
        name: str | None = None,
        abbreviation: str | None = None,
        symbol: str | None = None,
    ):
        r"""
        Args:
            importance (Importance): The application-specific preferences, :math:`I`.
            reference (float | FiniteSetOfTwoClassClassificationPerformances | ConstraintFixedClassPriors | ConstraintFixedPredictionRates):
                What determines the reference value, :math:`r`. It can be

                * the reference value itself, in :math:`[0,1]`;
                * the finite set of the performances that are considered as trivially
                  achievable;
                * a constraint for fixed class priors, in which case the trivially achievable
                  performances are all the non-informative ones with these priors;
                * a constraint for fixed prediction rates, in which case the trivially
                  achievable performances are all the non-informative ones with these rates.

                When it is a constraint, the skill score can be used only on the performances
                that satisfy it.
            name (str | None, optional): full name of the score. Defaults to None.
            abbreviation (str | None, optional): short name of the score.
                Defaults to None.
            symbol (str | None, optional): symbol used to represent the score.
                Defaults to None.

        Raises:
            TypeError: if either `importance` or `reference` is not of the expected type.
            ValueError: if the reference value is not in :math:`[0,1]`, or if the ranking score
                is undefined for all the trivially achievable performances.
        """
        if not isinstance(importance, Importance):
            raise TypeError(
                f"importance must be an instance of Importance, got {type(importance)}"
            )
        rankingScore = RankingScore(importance)
        r = SkillScore._computeReferenceValue(rankingScore, reference)
        self._referenceValue = r

        constraint = None
        if isinstance(
            reference, (ConstraintFixedClassPriors, ConstraintFixedPredictionRates)
        ):
            constraint = reference

        TransformedRankingScore.__init__(
            self,
            rankingScore,
            LinearFractionalTransformation(
                a=1.0,
                b=-r,
                c=1.0 - 2.0 * r,
                d=r,
                name=f"skill correction with reference value {r:g}",
            ),
            constraint=constraint,
            name=name,
            abbreviation=abbreviation,
            symbol=symbol,
        )

    @staticmethod
    def _getReferencePerformances(
        reference: FiniteSetOfTwoClassClassificationPerformances
        | ConstraintFixedClassPriors
        | ConstraintFixedPredictionRates,
    ) -> list[TwoClassClassificationPerformance]:
        """
        Gives trivially achievable performances that are sufficient to compute the reference
        value, for all importances: it is the maximum of the ranking score on them, ignoring
        those for which it is undefined.
        """
        # For fixed class priors, the non-informative performances are on a line segment in the
        # space of performances, whose endpoints are the performances of the classifiers always
        # predicting the same class. On it, the numerator and the denominator of R_I are affine
        # functions of ratePos. So, R_I is monotonic, and its maximum is at an endpoint. If R_I
        # is undefined at one endpoint, its numerator and denominator are both zero there, and
        # proportional elsewhere on the segment: R_I is constant, and we can ignore this
        # endpoint. For fixed prediction rates, the same holds with priorPos instead of ratePos.
        if isinstance(reference, ConstraintFixedClassPriors):
            return [
                TwoClassClassificationPerformance.getNonInformative(
                    priorPos=reference.getPriorPos(), ratePos=ratePos
                )
                for ratePos in (0.0, 1.0)
            ]
        elif isinstance(reference, ConstraintFixedPredictionRates):
            return [
                TwoClassClassificationPerformance.getNonInformative(
                    priorPos=priorPos, ratePos=reference.getRatePos()
                )
                for priorPos in (0.0, 1.0)
            ]
        elif isinstance(reference, FiniteSetOfTwoClassClassificationPerformances):
            return list(reference)
        else:
            raise TypeError(
                "reference must be a float, or an instance of either "
                "FiniteSetOfTwoClassClassificationPerformances, ConstraintFixedClassPriors, "
                f"or ConstraintFixedPredictionRates, got {type(reference)}"
            )

    @staticmethod
    def _computeReferenceValue(
        rankingScore: RankingScore,
        reference: float
        | FiniteSetOfTwoClassClassificationPerformances
        | ConstraintFixedClassPriors
        | ConstraintFixedPredictionRates,
    ) -> float:
        """
        Computes the reference value. See the constructor for the meaning of the arguments and
        for the exceptions.
        """
        if isinstance(reference, float):
            # This condition also rejects NaN.
            if not (0.0 <= reference <= 1.0):
                raise ValueError(
                    f"The reference value must be between 0 and 1, got {reference}"
                )
            return float(reference)

        performances = SkillScore._getReferencePerformances(reference)
        values = [float(rankingScore(performance)) for performance in performances]
        values = [value for value in values if not math.isnan(value)]
        if not values:
            raise ValueError(
                "The reference value is undefined, because the ranking score is undefined for "
                "all the trivially achievable performances."
            )
        return max(values)

    # Red for a negative skill, yellow for no skill, and green for a positive skill.
    _COLORMAP_IN_ROC = "RdYlGn"
    _COLOR_ISO_VALUE_LINES_IN_ROC = "black"

    def _getBoundsInROC(self) -> tuple[float, float]:
        return -1.0, 1.0

    @property
    def importance(self) -> Importance:
        """
        The application-specific preferences, :math:`I`.
        """
        return self._rankingScore.importance

    @property
    def referenceValue(self) -> float:
        """
        The reference value, :math:`r`, that is the value of the ranking score :math:`R_I` for
        which the skill is zero.
        """
        return self._referenceValue

    @staticmethod
    def getAlpha(priorPos: float) -> "SkillScore":
        r"""
        The skill score :math:`\alpha`, for which the same importance is given to all outcomes.

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            \alpha = 2 \min_{\pi\in\{\pi_-,\pi_+\}} \frac{ (1-\pi) A }{ (1-\pi) A + \pi (1-A) } - 1

        This is the skill score :math:`Skill_I` with

        .. math::
            \begin{cases}
                I(tn) = 1 \\
                I(fp) = 1 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        In these formulas, :math:`A` is the accuracy. It induces the same performance ordering as the
        accuracy, see :meth:`sorbetto.ranking.RankingScore.getAccuracy`.

        See :cite:t:`Pierard2026Skill-arxiv`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            SkillScore: the score, that can be used only on performances satisfying the
                constraint of fixed class priors.
        """
        _, _, constraint = _parsePriorOrRate(priorPos, None)
        return SkillScore(
            Importance(itn=1.0, ifp=1.0, ifn=1.0, itp=1.0),
            constraint,
            name="skill score alpha",
            symbol=r"$\alpha$",
        )

    @staticmethod
    def getBeta(priorPos: float) -> "SkillScore":
        r"""
        The skill score :math:`\beta`, for which the importance is inversely proportional to the
        class priors.

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            \beta = 2 BA - 1 = TNR + TPR - 1

        This is the skill score :math:`Skill_I` with

        .. math::
            \begin{cases}
                I(tn) = \frac{ 1 }{ \pi_- } \\
                I(fp) = \frac{ 1 }{ \pi_- } \\
                I(fn) = \frac{ 1 }{ \pi_+ } \\
                I(tp) = \frac{ 1 }{ \pi_+ }
            \end{cases}

        In these formulas, :math:`BA` is the balanced accuracy. It induces the same performance ordering as
        the balanced accuracy, see :meth:`sorbetto.ranking.RankingScore.getBalancedAccuracy`. It
        takes the same values as Youden's :math:`J`, see
        :meth:`sorbetto.ranking.TransformedRankingScore.getYoudenJ`.

        See :cite:t:`Pierard2026Skill-arxiv`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            SkillScore: the score, that can be used only on performances satisfying the
                constraint of fixed class priors.
        """
        priorNeg, priorPos, constraint = _parsePriorOrRate(priorPos, None)
        return SkillScore(
            Importance(
                itn=1.0 / priorNeg,
                ifp=1.0 / priorNeg,
                ifn=1.0 / priorPos,
                itp=1.0 / priorPos,
            ),
            constraint,
            name="skill score beta",
            symbol=r"$\beta$",
        )

    @staticmethod
    def getVarkappa(priorPos: float) -> "SkillScore":
        r"""
        The skill score :math:`\varkappa`, for which the same importance is given to all erroneous
        outcomes, and that puts all non-informative performances on an equal footing.

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            \varkappa = \frac{ J }{ J + 2 (1-A) } \text{ with } J = TNR + TPR - 1

        This is the skill score :math:`Skill_I` with

        .. math::
            \begin{cases}
                I(tn) = \frac{ \pi_+ }{ \pi_- } \\
                I(fp) = 1 \\
                I(fn) = 1 \\
                I(tp) = \frac{ \pi_- }{ \pi_+ }
            \end{cases}

        In these formulas, :math:`A` is the accuracy. It induces the same performance ordering as Cohen's
        :math:`\kappa` for these class priors, see
        :meth:`sorbetto.ranking.TransformedRankingScore.getCohenKappa`. With
        :math:`\eta=(\pi_--\pi_+)^2`, we have

        .. math::
            \varkappa = \frac{ \kappa }{ \eta \kappa + (1-\eta) }

        So, :math:`\varkappa=\kappa` when the class priors are uniform.

        See :cite:t:`Pierard2026Skill-arxiv`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            SkillScore: the score, that can be used only on performances satisfying the
                constraint of fixed class priors.
        """
        priorNeg, priorPos, constraint = _parsePriorOrRate(priorPos, None)
        return SkillScore(
            Importance(
                itn=priorPos / priorNeg,
                ifp=1.0,
                ifn=1.0,
                itp=priorNeg / priorPos,
            ),
            constraint,
            name="skill score varkappa",
            symbol=r"$\varkappa$",
        )

    @staticmethod
    def getPhi(priorPos: float) -> "SkillScore":
        r"""
        The skill score :math:`\varphi`, for which the same importance is given to all erroneous
        outcomes, and no importance is given to the true negatives.

        For fixed class priors :math:`(\pi_-,\pi_+)`:

        .. math::
            \varphi = 2 \, \frac{ \pi_- P(\{tp\}) }{ \pi_+ P(\{fn\}) + \pi_+ P(\{fp\}) + \pi_- P(\{tp\}) } - 1

        This is the skill score :math:`Skill_I` with

        .. math::
            \begin{cases}
                I(tn) = 0 \\
                I(fp) = 1 \\
                I(fn) = 1 \\
                I(tp) = 1
            \end{cases}

        It induces the same performance ordering as :math:`F_1` and Jaccard's index, also called
        intersection over union, see :meth:`sorbetto.ranking.RankingScore.getF` and
        :meth:`sorbetto.ranking.RankingScore.getJaccard`.

        See :cite:t:`Pierard2026Skill-arxiv`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            SkillScore: the score, that can be used only on performances satisfying the
                constraint of fixed class priors.
        """
        _, _, constraint = _parsePriorOrRate(priorPos, None)
        return SkillScore(
            Importance(itn=0.0, ifp=1.0, ifn=1.0, itp=1.0),
            constraint,
            name="skill score phi",
            symbol=r"$\varphi$",
        )
