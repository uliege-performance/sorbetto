# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np

from sorbetto.flavor import SkillFlavor
from sorbetto.importance import Importance
from sorbetto.parameterization import (
    AbstractParameterization,
    ParameterizationFocused,
)
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore, SkillScore

from ._numeric_tile import NumericTile

# Differences of skill that are below this tolerance are considered as rounding errors.
_TOL = 1e-9


def _format(value: float) -> str:
    text = f"{value:.3f}"
    return "0.000" if text == "-0.000" else text


class SkillTile(NumericTile):
    r"""
    The *Skill Tile* shows how the skill of a given performance varies with the
    application-specific preferences. See :class:`sorbetto.flavor.SkillFlavor` for the
    definition of what is shown.

    Contrary to :class:`ValueTile`, there is no constraint on the importances, because the
    skill depends on them only through the performance ordering induced by the ranking score.

    See :cite:t:`Pierard2026Skill-arxiv`.
    """

    def __init__(
        self,
        parameterization: AbstractParameterization,
        flavor: SkillFlavor,
        name: str = "Skill Tile",
        resolution: int = 1001,
        colorbar_mode: str = "default",
    ):
        """
        Args:
            parameterization (AbstractParameterization): The parameterization of the Tile.
            flavor (SkillFlavor): The flavor, that gives the skill for any importance.
            name (str, optional): The name of the Tile. Defaults to "Skill Tile".
            resolution (int, optional): The resolution of the Tile. Defaults to 1001.
            colorbar_mode (str, optional): What to do with the colorbar, see
                :class:`NumericTile`. Defaults to "default".
        """
        assert isinstance(parameterization, AbstractParameterization)
        assert isinstance(flavor, SkillFlavor)
        assert isinstance(name, str)
        assert isinstance(resolution, int)
        assert resolution > 0

        super().__init__(
            parameterization=parameterization,
            flavor=flavor,
            name=name,
            resolution=resolution,
            colorbar_mode=colorbar_mode,
            base_constraint_on_importances=None,
        )

    @property
    def flavor(self) -> SkillFlavor:
        # We override the property's getter to ensure the right type of flavor.
        flavor = super().flavor
        assert isinstance(flavor, SkillFlavor)
        return flavor

    @property
    def performance(self) -> TwoClassClassificationPerformance:
        """
        The performance whose skill is shown.
        """
        return self.flavor.performance

    def getMaximumSkill(self) -> float:
        r"""
        Computes the maximum value of the skill for all application-specific preferences,
        :math:`\max_I Skill_I(P)`. It depends neither on the parameterization nor on the zoom.

        **For fixed class priors.** When the trivially achievable performances are all the
        non-informative ones with the same class priors as the performance (the default for
        :class:`sorbetto.flavor.SkillFlavor`), the maximum is

        .. math::
            \max_I Skill_I = 2 \max ( SNPV, SPPV ) - 1

        where :math:`SNPV` and :math:`SPPV` are the standardized negative and positive
        predictive values, see
        :meth:`sorbetto.ranking.RankingScore.getStandardizedNegativePredictiveValue` and
        :meth:`sorbetto.ranking.RankingScore.getStandardizedPositivePredictiveValue`. It is
        achieved for the preferences corresponding to one of these two scores.

        **For fixed prediction rates.** The same holds after swapping the ground-truth and
        predicted classes. The maximum is then achieved for the preferences corresponding to
        either the true negative rate or the true positive rate.

        The maximum is zero for the non-informative performances, positive for those that are
        above them in ROC, and negative for those that are below.

        **Degenerate cases.** When one of the fixed priors (or rates) is zero, some trivially
        achievable performance is perfect. The maximum is then :math:`-1`, or NaN if the
        performance is also perfect, because the skill is then undefined for all preferences.

        See :cite:t:`Pierard2026Skill-arxiv`, Theorem 15.

        Returns:
            float: The maximum skill, in :math:`[-1,1]`, or NaN if the skill is undefined for
                all preferences.

        Raises:
            NotImplementedError: if the trivially achievable performances are given by a finite
                set.
        """
        performance = self.performance
        reference = self.flavor.reference
        if isinstance(reference, ConstraintFixedClassPriors):
            is_degenerate = (
                performance.pfn + performance.ptp == 0.0
                or performance.ptn + performance.pfp == 0.0
            )
            # The preferences corresponding to NPV and PPV.
            candidates = (
                Importance(itn=1.0, ifp=0.0, ifn=1.0, itp=0.0),
                Importance(itn=0.0, ifp=1.0, ifn=0.0, itp=1.0),
            )
        elif isinstance(reference, ConstraintFixedPredictionRates):
            is_degenerate = (
                performance.pfp + performance.ptp == 0.0
                or performance.ptn + performance.pfn == 0.0
            )
            # Swapping the ground-truth and predicted classes swaps the false positives and
            # the false negatives. So, NPV and PPV become TNR and TPR.
            candidates = (
                Importance(itn=1.0, ifp=1.0, ifn=0.0, itp=0.0),
                Importance(itn=0.0, ifp=0.0, ifn=1.0, itp=1.0),
            )
        else:
            raise NotImplementedError(
                "The maximum skill is not implemented when the trivially achievable "
                "performances are given by a finite set."
            )

        if is_degenerate:
            is_perfect = performance.pfp == 0.0 and performance.pfn == 0.0
            return math.nan if is_perfect else -1.0

        # The skill can be undefined for one of the two candidates, for example for NPV when
        # the predicted class is always positive. Contrary to max, np.fmax ignores NaN.
        return float(np.fmax(*(self.flavor(candidate) for candidate in candidates)))

    def getExplanation(self) -> str:
        r"""
        Describes this Tile with a text: the performance and the trivially achievable
        performances, how the former is located with respect to the non-informative
        performances, the extreme values of the skill, and the preferences for which the skill
        is positive.

        The description is more detailed when the trivially achievable performances are the
        non-informative ones with the same class priors as the performance, which is the
        default for :class:`sorbetto.flavor.SkillFlavor`. It then includes the values of the
        skill scores :math:`\alpha`, :math:`\beta`, :math:`\varkappa`, and
        :math:`\varphi`. It relies on the results of :cite:t:`Pierard2026Skill-arxiv`.

        Returns:
            str: the description.
        """
        performance = self.performance
        reference = self.flavor.reference
        ptn = performance.ptn
        pfp = performance.pfp
        pfn = performance.pfn
        ptp = performance.ptp

        explanation = (
            f"This Tile displays the flavor '{self.flavor.name}' for the performance "
            f"'{performance.name}' (probabilities of a true negative, false positive, false "
            f"negative, and true positive of, respectively, {ptn:.4g}, {pfp:.4g}, "
            f"{pfn:.4g}, {ptp:.4g}), with the parameterization "
            f"'{self.parameterization.name}'."
        )
        if isinstance(reference, ConstraintFixedClassPriors):
            explanation += (
                " The performances considered as trivially achievable are all the "
                "non-informative ones with the same class priors (the prior of the positive "
                f"class is {reference.getPriorPos():.4g})."
            )
        elif isinstance(reference, ConstraintFixedPredictionRates):
            explanation += (
                " The performances considered as trivially achievable are all the "
                "non-informative ones with the same prediction rates (the rate of positive "
                f"predictions is {reference.getRatePos():.4g})."
            )
        else:
            assert isinstance(reference, FiniteSetOfTwoClassClassificationPerformances)
            explanation += (
                " The performances considered as trivially achievable are those of a finite "
                f"set of {len(reference.performance_list)} performance(s)."
            )
        explanation += (
            " The skill is positive when the performance is better than all of them, and "
            "negative when it is worse than at least one of them."
        )

        if isinstance(reference, ConstraintFixedClassPriors):
            if performance.pfn + performance.ptp == 0.0:
                absent, present = "positive", "negative"
            elif performance.ptn + performance.pfp == 0.0:
                absent, present = "negative", "positive"
            else:
                absent, present = None, None
            if absent is not None:
                return explanation + (
                    f"\nThe prior of the {absent} class is zero. Always predicting the "
                    f"{present} class is thus perfect, and the skill is never positive."
                )

        explanation += "\n" + self._explainPositionWithRespectToNonInformatives()
        if pfp == 0.0 and pfn == 0.0:
            return explanation + (
                "\nAll decisions are correct: the skill is 1 for all preferences, except "
                "those for which it is undefined because some trivially achievable "
                "performance is also perfect."
            )
        if isinstance(reference, ConstraintFixedClassPriors):
            explanation += "\n" + self._explainExtremaForFixedClassPriors()
            explanation += "\n" + self._explainParticularSkillScores()
        else:
            explanation += "\n" + self._explainExtremaOnGrid()
        explanation += "\n" + self._explainWhereSkillIsPositive()
        return explanation

    def _explainPositionWithRespectToNonInformatives(self) -> str:
        performance = self.performance
        # For a finite set of performances, nothing can be deduced about the skill.
        is_finite_set = isinstance(
            self.flavor.reference, FiniteSetOfTwoClassClassificationPerformances
        )
        if performance.isNonInformative():
            explanation = "The performance is non-informative: the predicted class is independent of the ground-truth class."
            if not is_finite_set:
                explanation += " So, the skill is never positive."
        elif performance.isAboveNonInformatives():
            explanation = "The performance is above the non-informative ones in ROC."
            if not is_finite_set:
                explanation += (
                    " So, there are preferences for which the skill is positive."
                )
        else:
            explanation = "The performance is below the non-informative ones in ROC."
            if not is_finite_set:
                explanation += " So, the skill is negative for all preferences."
        return explanation

    def _explainExtremaForFixedClassPriors(self) -> str:
        performance = self.performance
        if performance.ptn == 0.0 and performance.ptp == 0.0:
            return "All decisions are incorrect: the skill is -1 for all preferences."

        # The skill is maximal on the curve where all non-informative performances are
        # equivalent. It is monotonic along this curve, that goes from NPV to PPV. See the
        # lemmas about the maximal skill in Pierard2026Skill-arxiv.
        on_curve = "where all the non-informative performances are equivalent"
        if performance.isNonInformative():
            explanation = f"The highest skill is 0.000, for the preferences {on_curve}."
        else:
            skill_npv = self.flavor(Importance(itn=1.0, ifp=0.0, ifn=1.0, itp=0.0))
            skill_ppv = self.flavor(Importance(itn=0.0, ifp=1.0, ifn=0.0, itp=1.0))
            highest = _format(self.getMaximumSkill())
            if math.isclose(skill_npv, skill_ppv, abs_tol=_TOL):
                explanation = f"The highest skill is {highest}, for all the preferences {on_curve}."
            else:
                if skill_npv > skill_ppv:
                    outcomes = "true negatives and the false negatives"
                    score, corner = "negative predictive value (NPV)", "upper-left"
                else:
                    outcomes = "false positives and the true positives"
                    score, corner = "positive predictive value (PPV)", "lower-right"
                explanation = (
                    f"The highest skill is {highest}, when only the {outcomes} matter, as "
                    f"for the {score}"
                )
                if isinstance(self.parameterization, ParameterizationFocused):
                    explanation += f": it is at the {corner} corner of the full Tile"
                explanation += "."

        # When I(fn)=0 and I(tn)>0, always predicting the negative class is perfect: the
        # reference value is 1. The skill is then -1, unless the performance is also perfect
        # for these preferences, that is when there is no false positive. The same holds after
        # swapping the classes.
        cases = []
        if performance.pfp > 0.0:
            cases.append(
                "when the false negatives do not matter but the true negatives do, because "
                "always predicting the negative class is then perfect"
            )
        if performance.pfn > 0.0:
            cases.append(
                "when the false positives do not matter but the true positives do, because "
                "always predicting the positive class is then perfect"
            )
        # There is at least one case, as the perfect performance has been handled before.
        explanation += f" The lowest skill is -1.000, {', and '.join(cases)}."
        return explanation

    def _explainParticularSkillScores(self) -> str:
        performance = self.performance
        priorPos = performance.pfn + performance.ptp
        texts = []
        for symbol, getter, what in (
            ("α", SkillScore.getAlpha, "the accuracy"),
            ("β", SkillScore.getBeta, "the balanced accuracy"),
            ("ϰ", SkillScore.getVarkappa, "Cohen's kappa for these class priors"),
            ("φ", SkillScore.getPhi, "F1 and the intersection over union"),
        ):
            value = getter(priorPos)(performance)
            texts.append(f"{symbol} = {_format(value)} (it ranks as {what})")
        return f"Some particular skill scores are {', '.join(texts[:-1])}, and {texts[-1]}."

    def _explainExtremaOnGrid(self) -> str:
        # The precomputed values are not used, because they do not include the borders of the
        # Tile, where the extreme values often are.
        x_min, x_max, y_min, y_max = self.parameterization.getExtent()
        mat_x, mat_y = np.meshgrid(
            np.linspace(x_min, x_max, self.resolution),
            np.linspace(y_min, y_max, self.resolution),
        )
        values = np.asarray(
            self.flavor(
                self.parameterization.getCanonicalImportanceVectorized(mat_x, mat_y)
            )
        )
        if np.all(np.isnan(values)):
            return "The skill is undefined on the whole Tile."
        texts = []
        for index in (np.nanargmin(values), np.nanargmax(values)):
            i, j = np.unravel_index(index, values.shape)
            texts.append(
                f"{_format(values[i, j])} (for example at "
                f"({mat_x[i, j]:.3f}, {mat_y[i, j]:.3f}))"
            )
        return f"On the full Tile, the skill is between {texts[0]} and {texts[1]}."

    def _explainWhereSkillIsPositive(self) -> str:
        values = np.asarray(self.mat_value)
        nb_defined = np.count_nonzero(~np.isnan(values))
        if nb_defined == 0:
            return "There is thus no point where the skill is positive."
        nb_positive = np.count_nonzero(values > _TOL)
        if nb_positive == 0:
            explanation = "The skill is positive nowhere on the Tile."
        else:
            explanation = (
                f"The skill is positive on about {100.0 * nb_positive / nb_defined:.1f}% of "
                "the Tile (such percentages depend on the parameterization)."
            )
        if not isinstance(self.flavor.reference, ConstraintFixedClassPriors):
            return explanation

        # For fixed class priors, the best trivially achievable performance is always the one
        # of a classifier that always predicts the same class.
        performance = self.performance
        importances = self.importances
        values = RankingScore._compute(importance=importances, performance=performance)
        percentages = []
        for ratePos in (0.0, 1.0):
            trivial = TwoClassClassificationPerformance.getNonInformative(
                priorPos=performance.pfn + performance.ptp, ratePos=ratePos
            )
            trivial_values = RankingScore._compute(
                importance=importances, performance=trivial
            )
            is_better = trivial_values > values + _TOL
            percentages.append(100.0 * np.count_nonzero(is_better) / nb_defined)
        explanation += (
            " The classifier that always predicts the negative class is better on about "
            f"{percentages[0]:.1f}% of the Tile, and the one that always predicts the "
            f"positive class on about {percentages[1]:.1f}%."
        )
        return explanation
