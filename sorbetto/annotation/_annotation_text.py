# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sorbetto.core.matplotlib_utils import (
    filter_properties_for_plot,
    filter_properties_for_text,
)
from sorbetto.geometry import Point
from sorbetto.importance import (
    ConstraintLinearHomogeneousOnImportance,
    ConstraintRelativeImportanceSatisfyingUnsatisfying,
    Importance,
)
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    PerformanceOrderingInducedByScores,
)
from sorbetto.ranking import RankingScore, TransformedRankingScore

from ._abstract_annotation import AbstractAnnotation

if TYPE_CHECKING:
    from sorbetto.tile import Tile


class AnnotationText(AbstractAnnotation):
    r"""
    This type of annotation can be used to place a text on the Tile, next to the point
    corresponding to given importance values.

    The location can be given by a :class:`~sorbetto.ranking.TransformedRankingScore`, that is
    a score :math:`X = f \circ R_I` (this includes the skill scores, see
    :class:`~sorbetto.ranking.SkillScore`), if the transformation :math:`f` is strictly
    increasing on :math:`(0,1)`. The text is then placed where the performance ordering induced
    by :math:`R_I` is, because :math:`X` ranks in the same way. Be careful, the value shown by a
    :class:`~sorbetto.tile.ValueTile` at this point is not the value of :math:`X`.

    The performance orderings on Tiles are those induced by a single ranking score, or by a
    strictly increasing transformation of it. So, the location can be given by a
    :class:`~sorbetto.performance.PerformanceOrderingInducedByScores` only if it is induced by
    a single score, for which the conditions are the same as here above.
    """

    def __init__(
        self,
        location: Importance
        | RankingScore
        | TransformedRankingScore
        | PerformanceOrderingInducedByScores
        | Point,
        label: str | None = None,
        **plt_kwargs,
    ):
        """
        Initializes a new annotation for a text object.

        Args:
            location (Importance | RankingScore | TransformedRankingScore | PerformanceOrderingInducedByScores | Point): where to write the label
            label (str | None, optional): what text to write (if None, will
                attempt to use the shortName of the location). Defaults to None.

        Tip: 'color' affects both the text color and the marker color. You can
        override the marker color using 'markerfacecolor' and 'markeredgecolor'.

        Raises:
            ValueError: if the location is a performance ordering induced by several scores.
            ValueError: if the location is, or is the performance ordering induced by, a
                TransformedRankingScore whose transformation is not strictly increasing on the
                open interval (0, 1).
        """

        assert isinstance(
            location,
            (
                Importance,
                RankingScore,
                TransformedRankingScore,
                PerformanceOrderingInducedByScores,
                Point,
            ),
        )
        if isinstance(location, PerformanceOrderingInducedByScores):
            if len(location.scores) != 1:
                raise ValueError(
                    f'The "{location.name}" cannot be placed on a Tile, because it is induced '
                    f"by {len(location.scores)} scores, and not by a single one."
                )
            score = location.score
            assert isinstance(score, (RankingScore, TransformedRankingScore))
        else:
            score = location
        if isinstance(score, TransformedRankingScore):
            # We do not use score.inducesSamePerformanceOrdering(), as it also requires the
            # transformation to be defined at 0 and 1. This would exclude the positive
            # likelihood ratio, although it ranks as PPV wherever it is defined.
            if not score.transformation.isStrictlyIncreasing(0.0, 1.0):
                raise ValueError(
                    f'The score "{score.name}" cannot be placed on a Tile, because its '
                    "transformation is not strictly increasing on (0, 1)."
                )
        self._location = location

        if label is not None:
            if not isinstance(label, str):
                label = str(label)
        elif isinstance(location, Importance):
            importance = location
            label = importance.name
        elif isinstance(location, (RankingScore, TransformedRankingScore)):
            score = location
            label = score.shortLabel
        elif isinstance(location, PerformanceOrderingInducedByScores):
            ordering = location
            score = ordering.score
            label = "≲[" + score.shortLabel + "]"

        self._plt_kwargs = plt_kwargs

        AbstractAnnotation.__init__(self, label)

    def getLocationAsPoint(self, tile: "Tile") -> Point:
        from sorbetto.tile import ValueTile

        parameterization = tile.parameterization
        location = self._location

        if isinstance(location, PerformanceOrderingInducedByScores):
            location = location.score

        if isinstance(location, Importance):
            importance = location
            rankingScore = RankingScore(importance)
            x = parameterization.getValueParameter1(rankingScore)
            y = parameterization.getValueParameter2(rankingScore)
        elif isinstance(location, (RankingScore, TransformedRankingScore)):
            score = location
            constraint = score.constraint
            # TODO: implement something more generic than this.
            if constraint is not None and isinstance(tile, ValueTile):
                if not constraint(tile.performance):
                    raise RuntimeError(
                        f"Trying to place a marker for the score {score} with the constraint {constraint} on a Value Tile corresponding to the Performance {tile.performance} incompatible with the constraint."
                    )
            if isinstance(score, TransformedRankingScore):
                rankingScore = score.rankingScore
            else:
                rankingScore = score
            x = parameterization.getValueParameter1(rankingScore)
            y = parameterization.getValueParameter2(rankingScore)
        elif isinstance(location, Point):
            point = location
            x = point.x
            y = point.y
        else:
            assert False  # This should never happen

        return Point(x, y)

    def getLabel(self) -> str:
        return self.name

    def _whatShouldWeDraw(self, tile: "Tile") -> tuple[float, float, str]:
        point = self.getLocationAsPoint(tile)
        label = self.getLabel()
        return point.x, point.y, label

    def draw(self, tile: "Tile", fig: Figure, ax: Axes) -> None:
        from sorbetto.tile import Tile

        assert isinstance(tile, Tile)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

        options_for_text = filter_properties_for_text(self._plt_kwargs)
        options_for_plot = filter_properties_for_plot(self._plt_kwargs)

        x, y, label = self._whatShouldWeDraw(tile)

        parameterization = tile.parameterization
        min_x, max_x = parameterization.getBoundsParameter1()
        min_y, max_y = parameterization.getBoundsParameter2()
        try:
            assert x >= min_x and x <= max_x
            assert y >= min_y and y <= max_y
        except AssertionError:
            raise RuntimeError(
                "Trying to place a marker on the Tile outside the parameterization limits."
            )

        ax.plot(x, y, "o", **options_for_plot)

        if x < (2.0 * min_x + 1.0 * max_x) / 3.0:
            dx, ha = 1.0, "left"
        elif x <= (1.0 * min_x + 2.0 * max_x) / 3.0:
            dx, ha = 0.0, "center"
        else:
            dx, ha = -1.0, "right"
        dx *= 0.025 * (max_x - min_x)

        if y < (2.0 * min_y + 1.0 * max_y) / 3.0:
            dy, va = 1.0, "baseline"
        elif y <= (1.0 * min_y + 2.0 * max_y) / 3.0:
            if dx == 0.0:
                dy, va = -1.0, "top"
            else:
                dy, va = 0.0, "center_baseline"
        else:
            dy, va = -1.0, "top"
        dy *= 0.025 * (max_y - min_y)

        ax.text(
            x + dx,
            y + dy,
            label,
            ha=ha,
            va=va,
            backgroundcolor=[1.0, 1.0, 1.0, 0.5],
            **options_for_text,
        )

    def isCompatibleWithConstraintOnImportances(
        self, constraint: ConstraintLinearHomogeneousOnImportance
    ) -> bool:
        """
        Checks if this Annotation is compatible with the given constraint on importances. There
        are compatibility issues to be checked when the annotation is placed at a location that
        is either an Importance object or a RankingScore object. Note, however, that there is
        no compatibility issue when the location is PerformanceOrderingInducedByScores object,
        as the ordering is the same for a whole bunch of importances. This is also the case for
        a TransformedRankingScore object, as only its ordering determines the location. A Point
        object is compatible, unless it has been computed for a different constraint.

        Args:
            constraint (ConstraintLinearHomogeneousOnImportance): a constraint on importances.

        Returns:
            bool: True if this Annotation is compatible with the given constraint, False otherwise.
        """
        assert isinstance(constraint, ConstraintLinearHomogeneousOnImportance)
        location = self._location
        if isinstance(location, Importance):
            importance = location
            return constraint(importance)
        elif isinstance(location, RankingScore):
            rankingScore = location
            importance = rankingScore.importance
            return constraint(importance)
        elif isinstance(
            location, (TransformedRankingScore, PerformanceOrderingInducedByScores)
        ):
            return True
        elif isinstance(location, Point):
            own_constraint = self.getConstraintOnImportances()
            return own_constraint is None or own_constraint == constraint
        else:
            assert False  # This should never happen

    def isCompatibleWithConstraintOnClassPriors(
        self, constraint: ConstraintFixedClassPriors
    ) -> bool:
        """
        There are no known compatibility issues.

        Args:
            constraint (ConstraintFixedClassPriors): a constraint on performances.

        Returns:
            bool: True
        """
        assert isinstance(constraint, ConstraintFixedClassPriors)
        return True

    def isCompatibleWithConstraintOnPredictionRates(
        self, constraint: ConstraintFixedPredictionRates
    ) -> bool:
        """
        There are no known compatibility issues.

        Args:
            constraint (ConstraintFixedPredictionRates): a constraint on performances.

        Returns:
            bool: True
        """
        assert isinstance(constraint, ConstraintFixedPredictionRates)
        return True

    def _unionOfConstraints(self, constraint1, constraint2):
        if constraint1 is None:
            if constraint2 is None:
                return None
            else:
                return constraint2
        else:
            if constraint2 is None:
                return constraint1
            else:
                if constraint1 == constraint2:
                    return constraint1
                else:
                    raise NotImplementedError(
                        "Sorbetto does not support yet the union of different constraints"
                    )

    def getConstraintOnImportances(
        self,
    ) -> ConstraintLinearHomogeneousOnImportance | None:
        if isinstance(self._location, RankingScore):
            rankingScore = self._location
            importance = rankingScore.importance
            relativeImportanceSatisfying = importance.itn + importance.itp
            relativeImportanceUnsatisfying = importance.ifp + importance.ifn
            constraint = ConstraintRelativeImportanceSatisfyingUnsatisfying(
                relativeImportanceSatisfying=relativeImportanceSatisfying,
                relativeImportanceUnsatisfying=relativeImportanceUnsatisfying,
            )
            return constraint
        elif isinstance(self._location, Point):
            point = self._location
            constraint = None
            for assumption in point.assumptions:
                if isinstance(assumption, ConstraintLinearHomogeneousOnImportance):
                    constraint = self._unionOfConstraints(constraint, assumption)
            return constraint
        else:
            return None

    def getConstraintOnClassPriors(self) -> ConstraintFixedClassPriors | None:
        if isinstance(self._location, (RankingScore, TransformedRankingScore)):
            score = self._location
            constraint = score.constraint
            if isinstance(constraint, ConstraintFixedClassPriors):
                return constraint
        elif isinstance(self._location, PerformanceOrderingInducedByScores):
            ordering = self._location
            constraint = ordering.score.constraint
            if isinstance(constraint, ConstraintFixedClassPriors):
                return constraint
        elif isinstance(self._location, Point):
            point = self._location
            constraint = None
            for assumption in point.assumptions:
                if isinstance(assumption, ConstraintFixedClassPriors):
                    constraint = self._unionOfConstraints(constraint, assumption)
            return constraint
        else:
            return None

    def getConstraintOnPredictionRates(
        self,
    ) -> ConstraintFixedPredictionRates | None:
        if isinstance(self._location, (RankingScore, TransformedRankingScore)):
            score = self._location
            constraint = score.constraint
            if isinstance(constraint, ConstraintFixedPredictionRates):
                return constraint
        elif isinstance(self._location, PerformanceOrderingInducedByScores):
            ordering = self._location
            constraint = ordering.score.constraint
            if isinstance(constraint, ConstraintFixedPredictionRates):
                return constraint
        elif isinstance(self._location, Point):
            point = self._location
            constraint = None
            for assumption in point.assumptions:
                if isinstance(assumption, ConstraintFixedPredictionRates):
                    constraint = self._unionOfConstraints(constraint, assumption)
            return constraint
        else:
            return None
