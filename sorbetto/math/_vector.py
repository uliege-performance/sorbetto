# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math


class Vector:
    """
    A vector of real numbers, for example the coefficients of a linear constraint. It cannot
    be modified.
    """

    def __init__(self, *components: float):
        """
        Args:
            *components (float): the components of the vector, finite. There must be at least one.
        """
        assert len(components) > 0
        for component in components:
            assert isinstance(component, float) and math.isfinite(component)
        self._components = components

    @property
    def components(self) -> tuple[float, ...]:
        """
        The components of the vector.
        """
        return self._components

    def isProportionalTo(self, other: "Vector", tol: float = 1e-6) -> bool:
        """
        Tests if two vectors are proportional, that is if one can be obtained by multiplying
        the other by a non-zero (positive or negative) factor. This is the case, for example,
        when their components are the coefficients of the same homogeneous linear constraint.

        Args:
            other (Vector): the vector to compare with this one, of the same dimension.
            tol (float, optional): the numerical tolerance, relative to the largest absolute
                component of each vector. Defaults to 1e-6.

        Returns:
            bool: True if the vectors are proportional, False otherwise. The zero vector is
            proportional only to itself.
        """
        assert isinstance(other, Vector)
        assert len(self._components) == len(other._components)

        # Rescale, for the tolerance to be meaningful whatever the scale of the components.
        # We cannot divide by the sum of the components, as it can be zero. For example, it is
        # zero for the coefficients of the constraint I(tn) - I(fp) - I(fn) + I(tp) = 0.
        scale_1 = max(math.fabs(component) for component in self._components)
        scale_2 = max(math.fabs(component) for component in other._components)
        if scale_1 == 0.0 or scale_2 == 0.0:
            return scale_1 == scale_2
        v1 = [component / scale_1 for component in self._components]
        v2 = [component / scale_2 for component in other._components]

        # The vectors are proportional if and only if v1_i v2_j = v1_j v2_i for all i and j.
        for i in range(len(v1)):
            for j in range(i):
                if math.fabs(v1[i] * v2[j] - v1[j] * v2[i]) > tol:
                    return False
        return True

    def __eq__(self, other) -> bool:
        """
        Two vectors are equal if and only if they have the same components. The classes that
        extend this one can have another definition.
        """
        if not isinstance(other, Vector):
            return NotImplemented
        return self._components == other._components

    def __str__(self) -> str:
        components = ", ".join("{:g}".format(c) for c in self._components)
        return "Vector({})".format(components)
