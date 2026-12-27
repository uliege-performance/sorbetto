# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

from ._two_class_classification_performance import TwoClassClassificationPerformance


class ConstraintLinearOnTwoClassClassificationPerformance:
    """
    This class represents linear constraints on two-class classification performances:

    .. math::
        \\lambda_{tn} P(\\{tn\\}) + \\lambda_{fp} P(\\{fp\\}) + \\lambda_{fn} P(\\{fn\\}) + \\lambda_{tp} P(\\{tp\\}) = \\lambda_0

    Note that, as :math:`P(\\{tn\\}) + P(\\{fp\\}) + P(\\{fn\\}) + P(\\{tp\\}) = 1`, this is equivalent to

    .. math::
        (\\lambda_{tn}-\\lambda_0) P(\\{tn\\}) + (\\lambda_{fp}-\\lambda_0) P(\\{fp\\}) + (\\lambda_{fn}-\\lambda_0) P(\\{fn\\}) + (\\lambda_{tp}-\\lambda_0) P(\\{tp\\}) = 0

    So, internally, all linear constraints are converted into homogeneous linear constraints.
    """

    def __init__(
        self,
        lambda_tn: float,
        lambda_fp: float,
        lambda_fn: float,
        lambda_tp: float,
        lambda_0: float = 0.0,
    ):
        assert isinstance(lambda_tn, float) and math.isfinite(lambda_tn)
        assert isinstance(lambda_fp, float) and math.isfinite(lambda_fp)
        assert isinstance(lambda_fn, float) and math.isfinite(lambda_fn)
        assert isinstance(lambda_tp, float) and math.isfinite(lambda_tp)
        assert isinstance(lambda_0, float) and math.isfinite(lambda_0)

        self._lambda_tn = lambda_tn - lambda_0
        self._lambda_fp = lambda_fp - lambda_0
        self._lambda_fn = lambda_fn - lambda_0
        self._lambda_tp = lambda_tp - lambda_0

        # TODO: Do we want to normalize the coefficients? The sum of the coefficients
        # can be zero. So, do not divide them by the sum. Instead, divide by a norm.
        # Is the Euclidean norm the best choice?

    def __call__(self, performance: TwoClassClassificationPerformance) -> bool:
        """Test if a given two-class classification performance satisfies the constraint.

        Args:
            performance (TwoClassClassificationPerformance): the two-class classification performance to test

        Returns:
            bool: True if and only if the two-class classification performance satisfies the constraint. A numerical tolerance is used in the test.
        """
        assert isinstance(performance, TwoClassClassificationPerformance)
        sum = 0.0
        sum += self._lambda_tn * performance.ptn
        sum += self._lambda_fp * performance.pfp
        sum += self._lambda_fn * performance.pfn
        sum += self._lambda_tp * performance.ptp
        return math.fabs(sum) < 1e-6

    def __str__(self) -> str:
        substrings = []

        coefs = [self._lambda_tn, self._lambda_fp, self._lambda_fn, self._lambda_tp]
        vars = ["P(\\{tn\\})", "P(\\{fp\\})", "P(\\{fn\\})", "P(\\{tp\\})"]
        for coef, var in zip(coefs, vars):
            if coef == 0.0:
                continue
            sign = "-" if coef < 0 else "+"
            val = math.fabs(coef)
            substring = var if val == 1.0 else "{:g} {}".format(val, var)
            if not substrings:
                if coef < 0.0:
                    substrings.append("-")
                substrings.append(substring)
            else:
                substrings.append(" {} {}".format(sign, substring))

        if not substrings:
            return "constraint: 0 = 0"

        return "constraint: " + " ".join(substrings) + " = 0"

    def __eq__(self, other) -> bool:
        """
        Two linear constraints are equal if and only if their coefficients, once converted
        into homogeneous constraints, are proportional. A numerical tolerance is used in the
        test.
        """
        if not isinstance(other, ConstraintLinearOnTwoClassClassificationPerformance):
            return NotImplemented

        coefs_self = [
            self._lambda_tn,
            self._lambda_fp,
            self._lambda_fn,
            self._lambda_tp,
        ]
        coefs_other = [
            other._lambda_tn,
            other._lambda_fp,
            other._lambda_fn,
            other._lambda_tp,
        ]

        # Rescale, for the tolerance to be meaningful whatever the scale of the coefficients.
        # We cannot divide by the sum of the coefficients as it can be zero. For example, it
        # is zero for fixed class priors, and for fixed prediction rates, of 0.5.
        scale_self = max(math.fabs(coef) for coef in coefs_self)
        scale_other = max(math.fabs(coef) for coef in coefs_other)
        if scale_self == 0.0 or scale_other == 0.0:
            # At least one constraint is 0 = 0, satisfied by all performances.
            return scale_self == scale_other
        coefs_self = [coef / scale_self for coef in coefs_self]
        coefs_other = [coef / scale_other for coef in coefs_other]

        # The coefficients are proportional if and only if a_i b_j = a_j b_i for all i and j.
        for i in range(4):
            for j in range(i):
                product_1 = coefs_self[i] * coefs_other[j]
                product_2 = coefs_self[j] * coefs_other[i]
                if math.fabs(product_1 - product_2) > 1e-6:
                    return False
        return True
