# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    ConstraintLinearOnTwoClassClassificationPerformance,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
)


def test_call():
    performance = TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3)

    # accuracy = 0.7
    constraint = ConstraintLinearOnTwoClassClassificationPerformance(
        1.0, 0.0, 0.0, 1.0, 0.7
    )
    assert constraint(performance)

    # accuracy = 0.6
    constraint = ConstraintLinearOnTwoClassClassificationPerformance(
        1.0, 0.0, 0.0, 1.0, 0.6
    )
    assert not constraint(performance)

    # P({tn}) = 2 P({fn}), without the optional argument
    constraint = ConstraintLinearOnTwoClassClassificationPerformance(
        1.0, 0.0, -2.0, 0.0
    )
    assert constraint(performance)

    with pytest.raises(AssertionError):
        constraint(0.7)


@pytest.mark.parametrize("value", [0.2, 0.5, 0.9])
def test_call_is_consistent_with_children(value):
    """
    The children override the implementation of the parent for speed. Both must agree.
    """
    fixed_priors = (
        UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors(
            value
        )
    )
    fixed_rates = (
        UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates(
            value
        )
    )
    all_performances = UniformDistributionOfTwoClassClassificationPerformances()

    for distribution, constraint in (
        (fixed_priors, ConstraintFixedClassPriors(value)),
        (fixed_rates, ConstraintFixedPredictionRates(value)),
    ):
        generic_call = ConstraintLinearOnTwoClassClassificationPerformance.__call__
        for performance in distribution.sampleOnRegularGrid(5).performance_list:
            assert constraint(performance)
            assert generic_call(constraint, performance)
        for performance in all_performances.sampleOnRegularGrid(7).performance_list:
            assert generic_call(constraint, performance) == constraint(performance)


def test_equality():
    Constraint = ConstraintLinearOnTwoClassClassificationPerformance
    constraint = Constraint(1.0, -2.0, 3.0, 0.5)

    # Proportional coefficients, whatever the scale and the sign.
    for k in (1.0, 2.0, -1.0, 1e-5, 1e5):
        assert constraint == Constraint(k, -2.0 * k, 3.0 * k, 0.5 * k)
    # The same constraint, given with a non-zero right-hand side.
    assert constraint == Constraint(1.7, -1.3, 3.7, 1.2, 0.7)

    assert constraint != Constraint(1.0, -2.0, 3.0, 0.6)
    assert constraint != Constraint(1.0, 2.0, 3.0, 0.5)
    assert Constraint(1e-5, 0.0, 0.0, 0.0) != Constraint(0.0, 1e-5, 0.0, 0.0)
    assert constraint != "constraint"


def test_equality_when_the_sum_of_the_coefficients_is_zero():
    Constraint = ConstraintLinearOnTwoClassClassificationPerformance
    assert Constraint(1.0, -1.0, 0.0, 0.0) == Constraint(-2.0, 2.0, 0.0, 0.0)
    assert Constraint(1.0, -1.0, 0.0, 0.0) != Constraint(0.0, 0.0, 1.0, -1.0)
    assert ConstraintFixedClassPriors(0.5) != ConstraintFixedPredictionRates(0.5)


def test_equality_with_the_constraint_that_is_always_satisfied():
    Constraint = ConstraintLinearOnTwoClassClassificationPerformance
    always = Constraint(0.0, 0.0, 0.0, 0.0)
    assert always == Constraint(1.0, 1.0, 1.0, 1.0, 1.0)
    assert always != Constraint(1.0, 0.0, 0.0, 0.0)
    assert Constraint(1.0, 0.0, 0.0, 0.0) != always


@pytest.mark.parametrize("value", [0.2, 0.5, 0.9])
def test_equality_with_children(value):
    Constraint = ConstraintLinearOnTwoClassClassificationPerformance
    priors = ConstraintFixedClassPriors(value)
    rates = ConstraintFixedPredictionRates(value)
    generic_priors = Constraint(0.0, 0.0, 1.0, 1.0, value)
    generic_rates = Constraint(0.0, 1.0, 0.0, 1.0, value)

    assert priors == generic_priors and generic_priors == priors
    assert rates == generic_rates and generic_rates == rates
    assert priors != rates and rates != priors
    assert priors != generic_rates and generic_priors != rates
    assert priors == ConstraintFixedClassPriors(value)
    assert priors != ConstraintFixedClassPriors(0.4)
