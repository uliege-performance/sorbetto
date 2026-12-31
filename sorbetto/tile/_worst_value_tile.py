# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import override

from sorbetto.flavor import WorstValueFlavor
from sorbetto.importance import (
    ConstraintCanonical,
    ConstraintLinearHomogeneousOnImportance,
)
from sorbetto.parameterization import (
    AbstractParameterization,
)
from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
)

from ._numeric_tile import NumericTile


class WorstValueTile(NumericTile):
    """
    Example of Worst Value Tile: the Baseline Tile.
    """

    def __init__(
        self,
        parameterization: AbstractParameterization,
        flavor: WorstValueFlavor,
        name: str = "Worst Value Tile",
        resolution: int = 1001,
        colorbar_mode: str = "default",
        base_constraint_on_importances: ConstraintLinearHomogeneousOnImportance
        | None = None,
    ):
        """
        Args:
            parameterization (AbstractParameterization): The parameterization of the Tile.
            flavor (WorstValueFlavor): The flavor.
            name (str, optional): The name of the Tile. Defaults to "Worst Value Tile".
            resolution (int, optional): The resolution of the Tile. Defaults to 1001.
            colorbar_mode (str, optional): What to do with the colorbar, see
                :class:`NumericTile`. Defaults to "default".
            base_constraint_on_importances (ConstraintLinearHomogeneousOnImportance | None, optional):
                The constraint that determines which ranking score is shown at each point, among
                all those that induce the same performance ordering. For example,
                :class:`sorbetto.importance.ConstraintImportanceAdaptedToClassPriors`. If it is
                None, the canonical ranking scores are shown. Defaults to None.
        """
        assert isinstance(parameterization, AbstractParameterization)
        assert isinstance(flavor, WorstValueFlavor)
        assert isinstance(name, str)
        assert isinstance(resolution, int)
        assert resolution > 0

        if base_constraint_on_importances is None:
            base_constraint_on_importances = ConstraintCanonical()

        super().__init__(
            parameterization=parameterization,
            flavor=flavor,
            name=name,
            resolution=resolution,
            colorbar_mode=colorbar_mode,
            base_constraint_on_importances=base_constraint_on_importances,
        )

    @property
    def flavor(self) -> WorstValueFlavor:
        # We override the property's getter to ensure the right type of flavor.
        flavor = super().flavor
        assert isinstance(flavor, WorstValueFlavor)
        return flavor

    @property
    def performances(self) -> FiniteSetOfTwoClassClassificationPerformances:
        return self.flavor.performances

    @override
    def minimize(self, precision: float = 1e-6) -> tuple[float, float, float]:
        assert isinstance(precision, float)
        assert precision >= 0.0

        # With the default parameterization, it has been demonstrated in
        # :cite:t:`Pierard2024TheTile-arxiv` that the values taken by the
        # canonical ranking scores on horizontal and vertical lines
        # correspond to some f-means. So, at the extremities, on has the
        # minimal and maximal values. As a consequence, to find a point
        # of the Tile at which the value is minimal or maximal, it suffices
        # to look at the four corners. This can be generalized to all
        # parameterizations: the value taken by any canonical ranking score
        # is bounded by TNR, TPR, NPV, and PPV.
        # This also holds for the other constraints on importances, with the
        # scores satisfying them, see `_getRankingScoresAtCorners`.

        # This is also correct when the value is undefined at some corners. These corners are
        # ignored, because the result of a comparison with NaN is always False, and the
        # other corners are sufficient:
        # - If only one of the four probabilities is non-zero, then the value is the same
        #   (either 0 or 1) wherever it is defined, including at two corners.
        # - Otherwise, a corner is undefined only if the two probabilities involved in it are
        #   zero, and the two others are positive. For example, if PPV is undefined, then
        #   pfp = ptp = 0, and thus TNR = 1 and TPR = 0. These are the maximal and minimal
        #   values that a ranking score can take. If TNR is undefined, then PPV = 1 and
        #   NPV = 0. If TPR is undefined, then NPV = 1 and PPV = 0. If NPV is undefined,
        #   then TPR = 1 and TNR = 0.
        # This reasoning holds for each performance, and thus for all of them together.

        best_x = math.nan
        best_y = math.nan
        best_val = math.inf

        def update_for_min(x, y, ranking_score):
            nonlocal best_x
            nonlocal best_y
            nonlocal best_val

            for performance in self.flavor.performances:
                val = ranking_score(performance)
                if val < best_val:
                    best_x = x
                    best_y = y
                    best_val = val

        for x, y, ranking_score in self._getRankingScoresAtCorners():
            update_for_min(x, y, ranking_score)

        return best_x, best_y, best_val

    def getExplanation(self) -> str:
        return "Explanation for this tile is not implemented yet"
