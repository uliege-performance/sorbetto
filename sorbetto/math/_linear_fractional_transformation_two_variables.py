# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math


# TODO: Should it be in module "geometry" or in a module "algebra"?
# TODO: We will need the particular case of one variable for the change of parameterization
# TODO: We will need the particular case of one variable for functions in ROC (e.g., ranking scores)
# TODO: So, do we code several classes, or only one?
class LinearFractionalTransformationTwoVariables:
    r"""
    This class is used to represent linear fractional transformations of two variables.

    .. math::
        f: \mathbb{R}^2 \rightarrow \mathbb{R} : (x,y) \mapsto f(x,y) = \frac{ a x + b y + c }{ d x + e y + f }

    See https://en.wikipedia.org/wiki/Linear_fractional_transformation
    """

    def __init__(self, a: float, b: float, c: float, d: float, e: float, f: float):
        """
        Initializes a new LinearFractionalTransformation object.

        Args:
            a (float): the parameter :math:`a` of the linear fractional transformation
            b (float): the parameter :math:`b` of the linear fractional transformation
            c (float): the parameter :math:`c` of the linear fractional transformation
            d (float): the parameter :math:`d` of the linear fractional transformation
            e (float): the parameter :math:`e` of the linear fractional transformation
            f (float): the parameter :math:`f` of the linear fractional transformation
        """
        assert isinstance(a, float)
        assert isinstance(b, float)
        assert isinstance(c, float)
        assert isinstance(d, float)
        assert isinstance(e, float)
        assert isinstance(f, float)
        self._a = a
        self._b = b
        self._c = c
        self._d = d
        self._e = e
        self._f = f

    @property
    def a(self) -> float:
        """
        The coefficient :math:`a`.

        Returns:
            float: The parameter :math:`a` of the linear fractional transformation.
        """
        return self._a

    @property
    def b(self) -> float:
        """
        The coefficient :math:`b`.

        Returns:
            float: The parameter :math:`b` of the linear fractional transformation.
        """
        return self._b

    @property
    def c(self) -> float:
        """
        The coefficient :math:`c`.

        Returns:
            float: The parameter :math:`c` of the linear fractional transformation.
        """
        return self._c

    @property
    def d(self) -> float:
        """
        The coefficient :math:`d`.

        Returns:
            float: The parameter :math:`d` of the linear fractional transformation.
        """
        return self._d

    @property
    def e(self) -> float:
        """
        The coefficient :math:`e`.

        Returns:
            float: The parameter :math:`e` of the linear fractional transformation.
        """
        return self._e

    @property
    def f(self) -> float:
        """
        The coefficient :math:`f`.

        Returns:
            float: The parameter :math:`f` of the linear fractional transformation.
        """
        return self._f

    def __call__(self, x: float, y: float) -> float:
        assert isinstance(x, float)
        assert isinstance(y, float)

        a = self._a
        b = self._b
        c = self._c
        d = self._d
        e = self._e
        f = self._f
        return (a * x + b * y + c) / (d * x + e * y + f)

    def __str__(self) -> str:
        a = self._a
        b = self._b
        c = self._c
        d = self._d
        e = self._e
        f = self._f
        return "linear fractional transformation ( ({}) x + ({}) y + ({}) ) / ( ({}) x + ({}) y + ({}) )".format(
            a, b, c, d, e, f
        )

    def __eq__(self, other) -> bool:
        # TDOO: in this implementation, we ignore the assumptions. We should check that
        # this is really what we want to do.

        if not isinstance(other, LinearFractionalTransformationTwoVariables):
            return NotImplemented

        # We test if the vectors of parameters (a,b,c,d) of the two transformations are proportional.
        # This is the case if and only if the angle between the two vectors is 0 or pi.

        def dot(tr1, tr2):
            return (
                tr1._a * tr2._a
                + tr1._b * tr2._b
                + tr1._c * tr2._c
                + tr1._d * tr2._d
                + tr1._e * tr2._e
                + tr1._f * tr2._f
            )

        norm_self = math.sqrt(dot(self, self))
        norm_other = math.sqrt(dot(other, other))
        cos_theta = dot(self, other) / norm_self / norm_other
        if math.isclose(cos_theta, -1.0):
            return True
        if math.isclose(cos_theta, 1.0):
            return True
        return False
