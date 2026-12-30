# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import numpy as np

from sorbetto.importance import (
    ConstraintRelativeImportanceSatisfyingUnsatisfying,
    Importance,
)
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore, SkillScore

from ._abstract_numeric_flavor import AbstractNumericFlavor


class SkillFlavor(AbstractNumericFlavor):
    r"""
    For a given performance :math:`P`, the *Skill Flavor* is the mathematical function that
    gives, to any importance :math:`I` (that is, some application-specific preferences), the
    value taken by the skill score :math:`Skill_I` corresponding to this importance:

    .. math::
        I \mapsto Skill_I(P) = \frac{ R_I(P) - r_I }{ (1-2r_I) R_I(P) + r_I }
        \text{ with } r_I = \max_{P' \in \mathbb{P}_{trivial}} R_I(P')

    where :math:`R_I` is the ranking score and :math:`\mathbb{P}_{trivial}` is the set of the
    performances that are considered as trivially achievable. By default, these are all the
    non-informative performances with the same class priors as :math:`P`.

    The skill is in :math:`[-1,1]`. It is positive when :math:`P` is better than all trivially
    achievable performances, zero when it is equivalent to the best of them, and negative when
    it is worse than at least one of them.

    Contrary to the values given by :class:`ValueFlavor`, the skill depends on the importance
    only through the performance ordering that is induced by the ranking score. So, what is
    shown at a given point of a Tile would be the same with importances that are not canonical.

    The skill is undefined (NaN) in the same cases as for :class:`sorbetto.ranking.SkillScore`.

    It is the flavor of the *skill tile* of :cite:t:`Pierard2026Skill-arxiv`, see
    :class:`sorbetto.tile.SkillTile`.
    """

    def __init__(
        self,
        performance: TwoClassClassificationPerformance,
        reference: FiniteSetOfTwoClassClassificationPerformances
        | ConstraintFixedClassPriors
        | ConstraintFixedPredictionRates
        | None = None,
        name: str = "Skill Flavor",
        colormap: Any = None,
    ):
        r"""
        Args:
            performance (TwoClassClassificationPerformance): The performance, :math:`P`.
            reference (FiniteSetOfTwoClassClassificationPerformances | ConstraintFixedClassPriors | ConstraintFixedPredictionRates | None, optional):
                The performances that are considered as trivially achievable,
                :math:`\mathbb{P}_{trivial}`. It can be

                * a finite set of performances;
                * a constraint for fixed class priors, for all the non-informative
                  performances with these priors;
                * a constraint for fixed prediction rates, for all the non-informative
                  performances with these rates;
                * None, for all the non-informative performances with the same class priors as
                  `performance`.

                Contrary to :class:`sorbetto.ranking.SkillScore`, it cannot be a reference
                value, because this value depends on the importance. Defaults to None.
            name (str, optional): The name of the flavor. Defaults to "Skill Flavor".
            colormap (Any, optional): The colormap. Defaults to None, in which case it goes
                from red (negative skill) to green (positive skill).

        Raises:
            TypeError: if either `performance` or `reference` is not of the expected type.
            ValueError: if `reference` is a constraint that `performance` does not satisfy.
        """
        if not isinstance(performance, TwoClassClassificationPerformance):
            raise TypeError(
                "performance must be an instance of TwoClassClassificationPerformance, "
                f"got {type(performance)}"
            )
        if reference is None:
            reference = ConstraintFixedClassPriors(performance.pfn + performance.ptp)
        elif isinstance(
            reference, (ConstraintFixedClassPriors, ConstraintFixedPredictionRates)
        ):
            if not reference(performance):
                raise ValueError(
                    f"The performance ({performance}) does not satisfy the constraint "
                    f"({reference})."
                )
        elif not isinstance(reference, FiniteSetOfTwoClassClassificationPerformances):
            raise TypeError(
                "reference must be None, or an instance of either "
                "FiniteSetOfTwoClassClassificationPerformances, ConstraintFixedClassPriors, "
                f"or ConstraintFixedPredictionRates, got {type(reference)}"
            )
        super().__init__(name=name, colormap=colormap)
        self._performance = performance
        self._reference = reference
        self._reference_performances = FiniteSetOfTwoClassClassificationPerformances(
            SkillScore._getReferencePerformances(reference)
        )

    @property
    def performance(self) -> TwoClassClassificationPerformance:
        """
        The performance whose skill is given by this flavor, :math:`P`.
        """
        return self._performance

    @property
    def reference(
        self,
    ) -> (
        FiniteSetOfTwoClassClassificationPerformances
        | ConstraintFixedClassPriors
        | ConstraintFixedPredictionRates
    ):
        r"""
        What determines the trivially achievable performances, :math:`\mathbb{P}_{trivial}`. See
        the constructor.
        """
        return self._reference

    def __call__(
        self,
        importance: Importance | np.ndarray,
    ) -> float | np.ndarray:
        """
        Computes the skill for the given importance value(s).

        Args:
            importance (Importance | np.ndarray): Either a single importance, or an array of
                shape (..., 4), whose last axis corresponds to (itn, ifp, ifn, itp).

        Returns:
            float | np.ndarray: The skill, or an array of shape (...). The values are NaN where
                the skill is undefined.
        """
        if isinstance(importance, Importance):
            itn, ifp, ifn, itp = (
                np.float64(value)
                for value in (
                    importance.itn,
                    importance.ifp,
                    importance.ifn,
                    importance.itp,
                )
            )
        else:
            assert isinstance(importance, np.ndarray)
            assert importance.shape[-1] == 4
            itn, ifp, ifn, itp = np.moveaxis(importance, -1, 0)

        value = RankingScore._compute(
            itn=itn,
            ifp=ifp,
            ifn=ifn,
            itp=itp,
            ptn=self._performance.ptn,
            pfp=self._performance.pfp,
            pfn=self._performance.pfn,
            ptp=self._performance.ptp,
        )

        # The first axis is for the trivially achievable performances.
        performances = self._reference_performances
        shape = (-1,) + (1,) * np.ndim(itn)
        reference_values = RankingScore._compute(
            itn=itn,
            ifp=ifp,
            ifn=ifn,
            itp=itp,
            ptn=np.reshape(performances.ptn, shape),
            pfp=np.reshape(performances.pfp, shape),
            pfn=np.reshape(performances.pfn, shape),
            ptp=np.reshape(performances.ptp, shape),
        )
        # Contrary to np.max, np.fmax ignores NaN, unless all values are NaN.
        r = np.fmax.reduce(reference_values, axis=0)

        with np.errstate(invalid="ignore", divide="ignore"):
            skill = (value - r) / ((1.0 - 2.0 * r) * value + r)
        return float(skill) if isinstance(importance, Importance) else skill

    def getDefaultColormap(self) -> str:
        """
        The default colormap, the one of :cite:t:`Pierard2026Skill-arxiv`. It is red for a
        negative skill, yellow for no skill, and green for a positive skill.
        """
        return "RdYlGn"

    def getLowerBound(self) -> float:
        return -1.0

    def getUpperBound(self) -> float:
        return 1.0

    def isCompatibleWithConstraintOnImportances(
        self, constraint: ConstraintRelativeImportanceSatisfyingUnsatisfying
    ) -> bool:
        """
        There are no known compatibility issues.

        Args:
            constraint (ConstraintRelativeImportanceSatisfyingUnsatisfying): a constraint on importances.

        Returns:
            bool: True
        """
        assert isinstance(
            constraint, ConstraintRelativeImportanceSatisfyingUnsatisfying
        )
        return True

    def isCompatibleWithConstraintOnClassPriors(
        self, constraint: ConstraintFixedClassPriors
    ) -> bool:
        """
        Checks if all performances used in the Flavor's definition, including the trivially
        achievable ones, satisfy the given constraint on performances.

        Args:
            constraint (ConstraintFixedClassPriors): a constraint on performances.

        Returns:
            bool: True if the constraint is satisfied, and False otherwise.
        """
        assert isinstance(constraint, ConstraintFixedClassPriors)
        prior_pos = constraint.getPriorPos()
        return all(
            math.isclose(value, prior_pos, abs_tol=1e-9)
            for value in (
                self._performance.pfn + self._performance.ptp,
                self._reference_performances.getMinPriorPos(),
                self._reference_performances.getMaxPriorPos(),
            )
        )

    def isCompatibleWithConstraintOnPredictionRates(
        self, constraint: ConstraintFixedPredictionRates
    ) -> bool:
        """
        Checks if all performances used in the Flavor's definition, including the trivially
        achievable ones, satisfy the given constraint on performances.

        Args:
            constraint (ConstraintFixedPredictionRates): a constraint on performances.

        Returns:
            bool: True if the constraint is satisfied, and False otherwise.
        """
        assert isinstance(constraint, ConstraintFixedPredictionRates)
        rate_pos = constraint.getRatePos()
        return all(
            math.isclose(value, rate_pos, abs_tol=1e-9)
            for value in (
                self._performance.pfp + self._performance.ptp,
                self._reference_performances.getMinRatePos(),
                self._reference_performances.getMaxRatePos(),
            )
        )
