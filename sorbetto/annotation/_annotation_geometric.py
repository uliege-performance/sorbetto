# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sorbetto.geometry import AbstractGeometricObject2D
from sorbetto.importance import ConstraintLinearHomogeneousOnImportance
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
)

from ._abstract_annotation import AbstractAnnotation

if TYPE_CHECKING:
    from sorbetto.tile import Tile


class AnnotationGeometric(AbstractAnnotation):
    """
    This type of annotation can be used with any fixed geometric object.
    """

    def __init__(
        self, geom: AbstractGeometricObject2D, name: str | None = None, **plt_kwargs
    ):
        """
        Initializes a new annotation for a geometric object.

        Args:
            geom (AbstractGeometricObject2D): the geometric object.
            name (str | None, optional): the annotation name.
        """

        assert isinstance(geom, AbstractGeometricObject2D)
        self._geom = geom

        if name is None:
            name = geom.name
        else:
            if not isinstance(name, str):
                name = str(name)

        self._plt_kwargs = plt_kwargs

        AbstractAnnotation.__init__(self, name)

    def draw(self, tile: "Tile", fig: Figure, ax: Axes) -> None:
        from sorbetto.tile import Tile

        assert isinstance(tile, Tile)
        parameterization = tile.parameterization
        extent = parameterization.getExtent()
        self._geom.draw(fig, ax, extent, **self._plt_kwargs)

    def isCompatibleWithConstraintOnImportances(
        self, constraint: ConstraintLinearHomogeneousOnImportance
    ) -> bool:
        """
        Checks if this Annotation is compatible with the given constraint on importances. There
        is a compatibility issue only when the geometric object is valid under the assumption of
        a different constraint on importances.

        Args:
            constraint (ConstraintLinearHomogeneousOnImportance): a constraint on importances.

        Returns:
            bool: True if this Annotation is compatible with the given constraint, False otherwise.
        """
        assert isinstance(constraint, ConstraintLinearHomogeneousOnImportance)
        own_constraint = self.getConstraintOnImportances()
        return own_constraint is None or own_constraint == constraint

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
        constraint = None
        for assumption in self._geom.assumptions:
            if isinstance(assumption, ConstraintLinearHomogeneousOnImportance):
                constraint = self._unionOfConstraints(constraint, assumption)
        return constraint

    def getConstraintOnClassPriors(self) -> ConstraintFixedClassPriors | None:
        constraint = None
        for assumption in self._geom.assumptions:
            if isinstance(assumption, ConstraintFixedClassPriors):
                constraint = self._unionOfConstraints(constraint, assumption)
        return constraint

    def getConstraintOnPredictionRates(
        self,
    ) -> ConstraintFixedPredictionRates | None:
        constraint = None
        for assumption in self._geom.assumptions:
            if isinstance(assumption, ConstraintFixedPredictionRates):
                constraint = self._unionOfConstraints(constraint, assumption)
        return constraint
