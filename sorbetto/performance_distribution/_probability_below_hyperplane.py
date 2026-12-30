# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

"""
Helpers for the implementations of the method
:meth:`sorbetto.performance_distribution.AbstractDistributionOfTwoClassClassificationPerformances.getProbabilityBelowHyperplane`.
"""

import math

import numpy as np


def checkCoefficients(
    ktn: float, kfp: float, kfn: float, ktp: float, k0: float
) -> None:
    """
    Checks that all coefficients are finite floats.
    """
    for coefficient in (ktn, kfp, kfn, ktp, k0):
        assert isinstance(coefficient, float) and math.isfinite(coefficient)


def _roundToZero(value: float, scale: float) -> float:
    """
    Replaces by zero a value that is negligible in comparison with the coefficients it has been
    computed from. This matters when the linear expression is zero for all performances in
    theory, but not in practice because of the rounding errors.
    """
    return 0.0 if abs(value) <= 1e-12 * scale else value


def getProbabilityOnTetrahedron(
    ktn: float, kfp: float, kfn: float, ktp: float, k0: float
) -> float:
    r"""
    Computes the probability that
    :math:`k_{tn} P(\{tn\}) + k_{fp} P(\{fp\}) + k_{fn} P(\{fn\}) + k_{tp} P(\{tp\}) + k_0 \le 0`
    when :math:`P` is uniformly distributed over the tetrahedron of all performances.
    """
    # As the four probabilities sum to 1, the linear expression can be made homogeneous. Its
    # coefficients are then its values at the four vertices of the tetrahedron. The probability
    # is the fraction of the volume of the tetrahedron where the expression is <= 0.
    scale = max(abs(ktn), abs(kfp), abs(kfn), abs(ktp), abs(k0))
    values = [_roundToZero(k + k0, scale) for k in (ktn, kfp, kfn, ktp)]
    neg = [-value for value in values if value <= 0.0]  # absolute values
    pos = [value for value in values if value > 0.0]

    # On the edge between a vertex where the value is -n <= 0 and a vertex where it is p > 0, the
    # expression is zero at the fraction n / (n+p) of the edge, starting from the first vertex.
    def cut(n: float, p: float) -> float:
        return n / (n + p)

    if len(pos) == 0:
        return 1.0
    if len(neg) == 0:
        return 0.0
    if len(neg) == 1:
        # The part where the expression is <= 0 is a tetrahedron. It shares a vertex, and the
        # directions of three edges, with the whole tetrahedron.
        n = neg[0]
        return cut(n, pos[0]) * cut(n, pos[1]) * cut(n, pos[2])
    if len(pos) == 1:
        # The same holds for the part where the expression is > 0.
        p = pos[0]
        return 1.0 - (
            (1.0 - cut(neg[0], p)) * (1.0 - cut(neg[1], p)) * (1.0 - cut(neg[2], p))
        )
    # There are two vertices of each type: a and b where the expression is <= 0, c and d where it
    # is > 0. Let us denote by ac the point where the expression is zero on the edge between a
    # and c, etc. The part where the expression is <= 0 is a wedge with the triangular faces
    # (a,ac,ad) and (b,bc,bd). We divide it into three tetrahedra: (a,ac,ad,b), (ac,ad,b,bc), and
    # (ad,b,bc,bd). Their relative volumes are the determinants of the barycentric coordinates
    # of their vertices. There is neither subtraction between the volumes, nor division by the
    # difference between two values, contrary to other formulas for the same quantity.
    ac, ad = cut(neg[0], pos[0]), cut(neg[0], pos[1])
    bc, bd = cut(neg[1], pos[0]), cut(neg[1], pos[1])
    return ac * ad + (1.0 - ac) * ad * bc + (1.0 - ad) * bc * bd


def getProbabilityOnRectangle(
    x0: float, x1: float, y0: float, y1: float, k0: float
) -> float:
    r"""
    Computes the probability that
    :math:`[ (1-x) x_0 + x x_1 ] + [ (1-y) y_0 + y y_1 ] + k_0 \le 0` when :math:`x` and
    :math:`y` are independent and both uniformly distributed over :math:`[0,1]`.
    """
    # As 1-x and 1-y have the same distribution as x and y, we can choose the directions of the
    # axes such that the expression is nondecreasing. It becomes u + a x + b y with a,b >= 0. We
    # can also swap x and y, and thus assume that a >= b. We need the probability that
    # a x + b y <= t, with t = -u.
    scale = max(abs(x0), abs(x1), abs(y0), abs(y1), abs(k0))
    a = _roundToZero(abs(x1 - x0), scale)
    b = _roundToZero(abs(y1 - y0), scale)
    a, b = max(a, b), min(a, b)
    t = _roundToZero(-(min(x0, x1) + min(y0, y1) + k0), scale)
    remaining = _roundToZero(a + b - t, scale)

    if t < 0.0:
        return 0.0
    if remaining <= 0.0:
        return 1.0
    if t < b:
        # The part where the expression is <= 0 is a right triangle with legs t/a and t/b.
        return 0.5 * (t / a) * (t / b)
    if t <= a:
        # It is a right trapezoid with bases (t-b)/a and t/a.
        return (t - 0.5 * b) / a
    # Its complement is a right triangle with legs (a+b-t)/a and (a+b-t)/b.
    return 1.0 - 0.5 * (remaining / a) * (remaining / b)


def getProbabilityForDirichletDistribution(
    alphas: list[float], ktn: float, kfp: float, kfn: float, ktp: float, k0: float
) -> float:
    r"""
    Computes the probability that
    :math:`k_{tn} P(\{tn\}) + k_{fp} P(\{fp\}) + k_{fn} P(\{fn\}) + k_{tp} P(\{tp\}) + k_0 \le 0`
    when :math:`P` follows the Dirichlet distribution with the given concentration parameters.
    """
    # As in getProbabilityOnTetrahedron, we use the values of the expression at the vertices.
    scale = max(abs(ktn), abs(kfp), abs(kfn), abs(ktp), abs(k0))
    values = [_roundToZero(k + k0, scale) for k in (ktn, kfp, kfn, ktp)]
    if max(values) <= 0.0:
        return 1.0
    if min(values) >= 0.0:
        # The expression is zero only on a part of the boundary, whose probability is zero.
        return 0.0

    # A random vector that follows the Dirichlet distribution can be obtained by dividing
    # independent variables G_i, that follow the gamma distributions of shapes alpha_i and
    # scale 1, by their sum. As this sum is positive, we need the probability that
    #    Q = sum_i v_i G_i <= 0
    # The characteristic function of Q is prod_i ( 1 - j v_i u )^(-alpha_i). Its argument and
    # modulus are theta(u) and 1/rho(u), with
    #    theta(u) = sum_i alpha_i atan( v_i u )
    #    log rho(u) = sum_i alpha_i/2 log( 1 + v_i^2 u^2 )
    # The inversion formula of Gil-Pelaez gives
    #    P(Q<=0) = 1/2 - 1/pi int_0^inf sin(theta(u)) / ( u rho(u) ) du
    # and, with the change of variable u = exp(x),
    #    P(Q<=0) = 1/2 - 1/pi int_-inf^inf sin(theta(exp(x))) / rho(exp(x)) dx
    largest = max(abs(value) for value in values)
    pairs = [(a, value / largest) for a, value in zip(alphas, values) if value != 0.0]
    a = np.array([pair[0] for pair in pairs])[:, np.newaxis]
    v = np.array([pair[1] for pair in pairs])[:, np.newaxis]

    def getTheta(x: np.ndarray) -> np.ndarray:
        return np.sum(a * np.arctan(v * np.exp(x)), axis=0)

    def getLogRho(x: np.ndarray) -> np.ndarray:
        return np.sum(0.5 * a * np.log1p((v * np.exp(x)) ** 2), axis=0)

    # Lower bound: the integrand is negligible on its left, because |theta(u)| <= sum_i alpha_i
    # |v_i| u. Upper bound: we have there atan( v_i u ) = +- pi/2 and 1 + v_i^2 u^2 = v_i^2 u^2,
    # up to the numerical precision, for all i.
    x_min = min(0.0, -math.log(float(np.sum(a * np.abs(v))))) - 40.0
    x_max = -math.log(float(np.min(np.abs(v)))) + 40.0

    # The integral on the right of the upper bound is thus the one of an exponential.
    end = np.array([x_max])
    tail = math.sin(float(getTheta(end)[0])) * math.exp(-float(getLogRho(end)[0]))
    tail /= float(np.sum(a))

    # Between the bounds, we use the Gauss-Legendre quadrature on small intervals. They are
    # smaller where the integrand oscillates faster, except where it is negligible.
    x = np.linspace(x_min, x_max, 4001)
    u = np.exp(x)
    speed = np.sum(a * np.abs(v) * u / (1.0 + (v * u) ** 2), axis=0)
    density = 1.0 + np.where(getLogRho(x) < 45.0, speed, 0.0)
    cumulative = np.concatenate(
        ([0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(x)))
    )
    num_intervals = math.ceil(cumulative[-1])
    bounds = np.interp(
        np.linspace(0.0, cumulative[-1], num_intervals + 1), cumulative, x
    )
    nodes, weights = np.polynomial.legendre.leggauss(20)
    centers = 0.5 * (bounds[1:] + bounds[:-1])
    halves = 0.5 * np.diff(bounds)
    x = (centers[:, np.newaxis] + halves[:, np.newaxis] * nodes).ravel()
    w = (halves[:, np.newaxis] * weights).ravel()
    integral = float(np.sum(w * np.sin(getTheta(x)) * np.exp(-getLogRho(x)))) + tail

    return min(max(0.5 - integral / math.pi, 0.0), 1.0)
