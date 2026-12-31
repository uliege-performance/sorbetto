# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

"""
Helpers for the methods `composeWithOperation` of `RankingScore` and `TransformedRankingScore`.
"""

import math
from collections.abc import Callable

import numpy as np

from sorbetto.importance import Importance
from sorbetto.math import (
    AbstractFunction,
    LinearFractionalTransformation,
    LinearTransformation,
)
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    ConstraintLinearOnTwoClassClassificationPerformance,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_operation import (
    AbstractOperationOnTwoClassClassificationPerformances,
    LinearOperationOnTwoClassClassificationPerformances,
    OperationClassPriorsShift,
    OperationFilter,
    OperationPredictionRatesShift,
)

Constraint = Callable[[TwoClassClassificationPerformance], bool]


class _ConstraintAfterOperation:
    """
    The constraint satisfied by a performance if and only if an operation can be applied to
    it, and the result satisfies another constraint.
    """

    def __init__(
        self,
        constraint: Constraint,
        operation: AbstractOperationOnTwoClassClassificationPerformances,
    ):
        self._constraint = constraint
        self._operation = operation

    def __call__(self, performance: TwoClassClassificationPerformance) -> bool:
        try:
            performance = self._operation(performance)
        except ValueError:  # The operation is undefined for this performance.
            return False
        return self._constraint(performance)

    def __str__(self) -> str:
        return f"after the operation '{self._operation.name}', {self._constraint}"


class _FunctionOfLinearTransformation(AbstractFunction):
    r"""
    The function :math:`x \mapsto f(mx+p)`, for any function :math:`f`.
    """

    def __init__(self, function: AbstractFunction, linear: LinearTransformation):
        self._function = function
        self._linear = linear
        AbstractFunction.__init__(self, f"{function.name} of [{linear}]")

    def _getImage(self, low: float, hi: float) -> tuple[float, float]:
        """The image of an interval by the linear transformation, when m is not zero."""
        # The computation is done here because infinite bounds are allowed.
        bounds = [self._linear.m * x + self._linear.p for x in (low, hi)]
        return min(bounds), max(bounds)

    def __call__(self, x: float) -> float:
        return self._function(self._linear(x))

    def isIncreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        self._checkInterval(low, hi)
        if self._linear.m == 0.0:
            return True
        image = self._getImage(low, hi)
        if self._linear.m > 0.0:
            return self._function.isIncreasing(*image)
        return self._function.isDecreasing(*image)

    def isDecreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        self._checkInterval(low, hi)
        if self._linear.m == 0.0:
            return True
        image = self._getImage(low, hi)
        if self._linear.m > 0.0:
            return self._function.isDecreasing(*image)
        return self._function.isIncreasing(*image)

    def isStrictlyIncreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        self._checkInterval(low, hi)
        if self._linear.m == 0.0:
            return False
        image = self._getImage(low, hi)
        if self._linear.m > 0.0:
            return self._function.isStrictlyIncreasing(*image)
        return self._function.isStrictlyDecreasing(*image)

    def isStrictlyDecreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        self._checkInterval(low, hi)
        if self._linear.m == 0.0:
            return False
        image = self._getImage(low, hi)
        if self._linear.m > 0.0:
            return self._function.isStrictlyDecreasing(*image)
        return self._function.isStrictlyIncreasing(*image)

    def isContinuous(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        self._checkInterval(low, hi)
        if self._linear.m == 0.0:
            # The function is constant, provided that f is defined for p.
            try:
                return not math.isnan(self._function(self._linear.p))
            except (ZeroDivisionError, ValueError):
                return False
        return self._function.isContinuous(*self._getImage(low, hi))


def composeWithLinearTransformation(
    function: AbstractFunction, linear: LinearTransformation
) -> AbstractFunction:
    r"""
    Computes the function :math:`x \mapsto f(mx+p)`. It is of the same class as :math:`f` when
    :math:`f` is either linear or linear fractional.
    """
    m, p = linear.m, linear.p
    if isinstance(function, LinearTransformation):
        return LinearTransformation(m=function.m * m, p=function.m * p + function.p)
    if isinstance(function, LinearFractionalTransformation):
        return LinearFractionalTransformation(
            a=function.a * m,
            b=function.a * p + function.b,
            c=function.c * m,
            d=function.c * p + function.d,
        )
    return _FunctionOfLinearTransformation(function, linear)


def _buildLinearConstraint(coefficients: np.ndarray) -> Constraint | None:
    """
    Builds the constraint "the scalar product between the coefficients and the elementary
    probabilities is zero", as an object of the most specific class.
    """
    norm = float(np.abs(coefficients).max())
    tn, fp, fn, tp = (coefficients / norm).tolist()
    if min(tn, fp, fn, tp) > 0.0 or max(tn, fp, fn, tp) < 0.0:
        raise ValueError(
            "No performance satisfies the constraint of the score after the operation."
        )

    # For fixed priors, the coefficients are proportional to (-pos, -pos, neg, neg), and for
    # fixed prediction rates, to (-pos, pos', -pos, pos') with pos' = neg = 1 - pos.
    def equal(x, y):
        return math.isclose(x, y, abs_tol=1e-12)

    if equal(tn, fp) and equal(fn, tp):
        return ConstraintFixedClassPriors(tn / (tn - tp))
    if equal(tn, fn) and equal(fp, tp):
        return ConstraintFixedPredictionRates(tn / (tn - tp))
    return ConstraintLinearOnTwoClassClassificationPerformance(tn, fp, fn, tp)


def _composeConstraint(
    constraint: Constraint | None,
    operation: AbstractOperationOnTwoClassClassificationPerformances,
    matrix: np.ndarray,
) -> Constraint | None:
    """
    Computes the constraint on P such that the operation can be applied to P, and the result
    satisfies the given constraint.
    """
    # The constraint of the operation itself.
    before: Constraint | None = None
    if isinstance(operation, OperationClassPriorsShift) and operation.strict:
        before = ConstraintFixedClassPriors(operation.src_prior_pos)
    elif isinstance(operation, OperationPredictionRatesShift) and operation.strict:
        before = ConstraintFixedPredictionRates(operation.src_rate_pos)

    if constraint is None:
        return before
    if not isinstance(constraint, ConstraintLinearOnTwoClassClassificationPerformance):
        return _ConstraintAfterOperation(constraint, operation)

    # The constraint is c . P' = 0, and P' is proportional to M P. So, it is (M^T c) . P = 0.
    old = np.array(constraint.components, dtype=float)
    new = matrix.T @ old
    if np.abs(new).max() <= 1e-12 * np.abs(old).max() * matrix.max():
        return before  # The constraint is always satisfied after the operation.
    after = _buildLinearConstraint(new)
    if before is None or before == after:
        return after
    if type(before) is type(after):
        raise ValueError(
            f"The operation '{operation.name}' can be applied only to performances for which "
            f"the constraint of the score ({constraint}) is not satisfied after it."
        )
    return _ConstraintAfterOperation(constraint, operation)


def composeRankingScoreWithOperation(
    importance: Importance,
    constraint: Constraint | None,
    operation: AbstractOperationOnTwoClassClassificationPerformances,
) -> tuple[Importance, LinearTransformation | None, Constraint | None]:
    r"""
    Computes :math:`I'`, :math:`m`, and :math:`p` such that
    :math:`R_I \circ operation = m R_{I'} + p`.

    Args:
        importance (Importance): The importance, :math:`I`.
        constraint (callable | None): The constraint that must be satisfied after the operation.
        operation (AbstractOperationOnTwoClassClassificationPerformances): The operation.

    Raises:
        TypeError: if `operation` is not an operation on performances.
        NotImplementedError: if the operation is neither linear nor a filtering.
        ValueError: if the composition is not a linear transformation of a ranking score, or
            if the constraint can never be satisfied after the operation.

    Returns:
        tuple: the importance :math:`I'`, the linear transformation (None when it is the
            identity), and the constraint that must be satisfied before the operation.
    """
    if not isinstance(operation, AbstractOperationOnTwoClassClassificationPerformances):
        raise TypeError(
            "operation must be an instance of "
            "AbstractOperationOnTwoClassClassificationPerformances, "
            f"got {type(operation)}"
        )

    # In all supported cases, P' is proportional to M P.
    if isinstance(operation, LinearOperationOnTwoClassClassificationPerformances):
        matrix = operation.transition_matrix
    elif isinstance(operation, OperationFilter):
        i = operation.importance
        matrix = np.diag([i.itn, i.ifp, i.ifn, i.itp])
    else:
        raise NotImplementedError(
            f"The composition with the operation '{operation.name}' is not implemented. Only "
            "the linear operations and the filterings (including the shifts) are supported."
        )

    # Let S be the satisfaction. We have
    #    R_I(P') = E_P'[SI] / E_P'[I] = ( s . P ) / ( t . P )
    # with s = M^T (SI) and t = M^T I. Moreover,
    #    m R_I'(P) + p = ( m E_P[SI'] + p E_P[I'] ) / E_P[I']
    # The two are equal for all P if and only if, up to a scale, I' = t and s = m S I' + p I'.
    # So, the ratio s/t must be the same, m+p, for tn and tp, and the same, p, for fp and fn. An
    # outcome for which t is zero, and thus s too, gives no condition.
    #
    # Transformations that are not linear would not help: as the iso-performance surfaces of
    # both scores are the hyperplanes of pencils, only linear fractional transformations are
    # possible, and they lead to the same conditions.
    itn, ifp, ifn, itp = importance.itn, importance.ifp, importance.ifn, importance.itp
    t = matrix.T @ np.array([itn, ifp, ifn, itp])
    s = matrix.T @ np.array([itn, 0.0, 0.0, itp])

    ratios = []
    for outcomes in ([0, 3], [1, 2]):  # (tn, tp) and (fp, fn)
        total = t[outcomes].sum()
        if total == 0.0:
            raise ValueError(
                f"The composition of the ranking score with the operation '{operation.name}' is "
                "not a transformation of a ranking score, because it takes the same value "
                "for all the performances for which it is defined."
            )
        ratio = float(s[outcomes].sum() / total)
        if np.abs(s[outcomes] - ratio * t[outcomes]).max() > 1e-9 * total:
            raise ValueError(
                f"The composition of the ranking score with the operation '{operation.name}' is "
                "not a transformation of a ranking score."
            )
        ratios.append(ratio)
    ratio_satisfying, ratio_unsatisfying = ratios

    # `Importance` rejects the very small values, but the scale is arbitrary.
    lowest = min(t[0] + t[3], t[1] + t[2])
    if lowest < 1e-3:
        t = t / lowest
    new_importance = Importance(*t.tolist())

    new_constraint = _composeConstraint(constraint, operation, matrix)

    if math.isclose(ratio_satisfying, 1.0, abs_tol=1e-12) and math.isclose(
        ratio_unsatisfying, 0.0, abs_tol=1e-12
    ):
        return new_importance, None, new_constraint
    linear = LinearTransformation(
        m=ratio_satisfying - ratio_unsatisfying, p=ratio_unsatisfying
    )
    return new_importance, linear, new_constraint
