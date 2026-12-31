# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Self

from ._abstract_function import AbstractFunction


# TODO: Should it be in module "geometry" or in a module "algebra"?
# TODO: We will need the particular case of one variable for the change of parameterization
# TODO: We will need the particular case of one variable for functions in ROC (e.g., ranking scores)
# TODO: So, do we code several classes, or only one?
# TODO: Why not to call this a "homography" instead of a "linear fractional transformation"? (see https://en.wikipedia.org/wiki/Homography)
class LinearFractionalTransformation(AbstractFunction):
    r"""
    This class is used to represent linear fractional transformations.

    .. math::
        f : \mathbb{R} \rightarrow \mathbb{R} : x \mapsto \frac{ a x + b }{ c x + d }

    See https://en.wikipedia.org/wiki/Linear_fractional_transformation
    """

    def __init__(self, a: float, b: float, c: float, d: float, name: str | None = None):
        """
        Initializes a new LinearFractionalTransformation object.

        Args:
            a (float): the parameter :math:`a` of the linear fractional transformation
            b (float): the parameter :math:`b` of the linear fractional transformation
            c (float): the parameter :math:`c` of the linear fractional transformation
            d (float): the parameter :math:`d` of the linear fractional transformation
            name (str | None, optional): the name of this transformation. Defaults to None.
        """
        assert isinstance(a, float)
        assert isinstance(b, float)
        assert isinstance(c, float)
        assert isinstance(d, float)
        self._a = a
        self._b = b
        self._c = c
        self._d = d
        AbstractFunction.__init__(self, "linear fractional transformation", name)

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

    def __call__(self, x: float) -> float:
        assert isinstance(x, float)

        a = self._a
        b = self._b
        c = self._c
        d = self._d
        return (a * x + b) / (c * x + d)

    def getPole(self) -> float | None:
        r"""
        Computes the pole of this linear fractional transformation, that is the value of
        :math:`x` for which the denominator, :math:`cx+d`, is zero:

        .. math::
            x = -\frac{d}{c}

        The function is undefined there. This is also the case when :math:`ad-bc=0`, although
        the function is then constant everywhere else (the singularity is removable).

        Returns:
            float | None: the pole, or None when :math:`c=0`, as the denominator is then
                constant.
        """
        if self._c == 0.0:
            return None
        return -self._d / self._c

    def _hasZeroDeterminant(self) -> bool:
        # When the determinant is zero, the function is either constant or nowhere defined.
        # The tolerance is relative, and only there for the rounding errors.
        return math.isclose(self._a * self._d, self._b * self._c)

    def _isStrictlyMonotonicWithSign(self, low: float, hi: float, sign: float) -> bool:
        # The derivative is ( a d - b c ) / ( c x + d )^2. So, its sign is the one of the
        # determinant a d - b c wherever the function is defined.
        self._checkInterval(low, hi)

        if self._hasZeroDeterminant():
            return False
        if (self._a * self._d - self._b * self._c) * sign < 0.0:
            return False

        pole = self.getPole()
        if pole is None:
            return True
        # The function is not monotonic on an interval that contains the pole: if it is
        # increasing on both sides, then the values are above a/c on the left of the pole, and
        # below a/c on its right. It is the opposite if it is decreasing on both sides.
        return not (low < pole < hi)

    def isIncreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if this linear fractional transformation is increasing on the open interval
        :math:`(low,hi)`. This is the case if and only if it is either strictly increasing there,
        see :meth:`isStrictlyIncreasing`, or constant wherever it is defined, that is when
        :math:`ad-bc=0`. See :meth:`sorbetto.math.AbstractFunction.isIncreasing`.
        """
        return self.isStrictlyIncreasing(low, hi) or self._hasZeroDeterminant()

    def isDecreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if this linear fractional transformation is decreasing on the open interval
        :math:`(low,hi)`. This is the case if and only if it is either strictly decreasing there,
        see :meth:`isStrictlyDecreasing`, or constant wherever it is defined, that is when
        :math:`ad-bc=0`. See :meth:`sorbetto.math.AbstractFunction.isDecreasing`.
        """
        return self.isStrictlyDecreasing(low, hi) or self._hasZeroDeterminant()

    def isStrictlyIncreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        r"""
        Tests if this linear fractional transformation is strictly increasing on the open
        interval :math:`(low,hi)`. This is the case if and only if :math:`ad-bc>0` and the
        pole, :math:`x=-\frac{d}{c}`, is not in the interval. There is no pole when
        :math:`c=0`. See :meth:`sorbetto.math.AbstractFunction.isStrictlyIncreasing`.
        """
        return self._isStrictlyMonotonicWithSign(low, hi, 1.0)

    def isStrictlyDecreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        r"""
        Tests if this linear fractional transformation is strictly decreasing on the open
        interval :math:`(low,hi)`. This is the case if and only if :math:`ad-bc<0` and the
        pole, :math:`x=-\frac{d}{c}`, is not in the interval. There is no pole when
        :math:`c=0`. See :meth:`sorbetto.math.AbstractFunction.isStrictlyDecreasing`.
        """
        return self._isStrictlyMonotonicWithSign(low, hi, -1.0)

    def isContinuous(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        r"""
        Tests if this linear fractional transformation is continuous on the open interval
        :math:`(low,hi)`. This is the case if and only if the denominator, :math:`cx+d`, is
        never zero in the interval. See :meth:`sorbetto.math.AbstractFunction.isContinuous`.
        """
        self._checkInterval(low, hi)
        pole = self.getPole()
        if pole is None:
            # The denominator is constant. If it is zero, the function is nowhere defined.
            return self._d != 0.0
        # When a d - b c = 0, the function is constant, but still undefined at its pole.
        return not (low < pole < hi)

    def getInverse(self) -> Self:
        """
        Computes the inverse of this linear fractional transformation.

        Returns:
            Self: the inverse linear fractional transformation
        """
        a = self._a
        b = self._b
        c = self._c
        d = self._d
        scale = max(abs(a), abs(b), abs(c), abs(d))
        if math.isclose(a * d, b * c, abs_tol=1e-8 * scale * scale):
            raise RuntimeError("The invertibility condition is not satisfied.")
        return LinearFractionalTransformation(d, -b, -c, a)

    def __str__(self) -> str:
        a = self._a
        b = self._b
        c = self._c
        d = self._d
        return "linear fractional transformation ( ({}) x + ({}) ) / ( ({}) x + ({}) )".format(
            a, b, c, d
        )

    def __eq__(self, other) -> bool:
        # TDOO: in this implementation, we ignore the assumptions. We should check that
        # this is really what we want to do.

        if not isinstance(other, LinearFractionalTransformation):
            return NotImplemented

        # We test if the vectors of parameters (a,b,c,d) of the two transformations are proportional.
        # This is the case if and only if the angle between the two vectors is 0 or pi.

        # TODO: This test is too permissive when the parameters have very different magnitudes.
        # .     For example, x -> 1e6 x and x -> 2e6 x are considered as equal, and so are
        # .     x -> 1e-5 x and x -> 2e-5 x. There are two reasons.
        # .     (1) The angle between the vectors, for example (1e6,0,0,1) and (2e6,0,0,1), is
        # .         tiny when the parameters that differ are either much larger or much smaller
        # .         than another one, although the transformations are very different.
        # .     (2) For a small angle theta, cos(theta) is about 1 - theta^2 / 2. So, the
        # .         relative tolerance of 1e-9 on the cosine accepts angles up to about 4.5e-5
        # .         radians, which is much more than the rounding errors.

        def dot(tr1, tr2):
            return tr1._a * tr2._a + tr1._b * tr2._b + tr1._c * tr2._c + tr1._d * tr2._d

        norm_self = math.sqrt(dot(self, self))
        norm_other = math.sqrt(dot(other, other))
        cos_theta = dot(self, other) / norm_self / norm_other
        if math.isclose(cos_theta, -1.0):
            return True
        if math.isclose(cos_theta, 1.0):
            return True
        return False
