# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance_distribution import (
    DirichletDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
)

# These formulas are given in the documentation of the methods.


@pytest.mark.parametrize("n", [1, 2, 3, 7, 20])
def test_whole_performance_space(n):
    Dirichlet = DirichletDistributionOfTwoClassClassificationPerformances
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    product = (n + 1) * (n + 2) * (n + 3)
    assert len(uniform.sampleOnRegularGrid(n)) == product // 6
    assert len(Dirichlet(1.0, 1.0, 1.0, 1.0).sampleOnRegularGrid(n)) == product // 6
    assert len(Dirichlet(2.0, 1.0, 0.3, 1.0).sampleOnRegularGrid(n)) == product // 2


@pytest.mark.parametrize(
    "distribution_class",
    [
        UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
        UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
    ],
)
@pytest.mark.parametrize("pos", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("open", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 20])
def test_fixed_class_priors_or_prediction_rates(distribution_class, pos, open, n):
    assert len(distribution_class(pos).sampleOnRegularGrid(n, open)) == n**2


@pytest.mark.parametrize(
    "getNumber, sizes",
    [
        (lambda n: (n + 1) * (n + 2) * (n + 3) // 6, [7, 17, 38, 83, 180]),
        (lambda n: (n + 1) * (n + 2) * (n + 3) // 2, [4, 11, 26, 57, 124]),
        (lambda n: n**2, [10, 32, 100, 317, 1000]),
    ],
    ids=["uniform", "Dirichlet", "fixed priors or rates"],
)
def test_minimal_sizes(getNumber, sizes):
    # These sizes are also given in the documentation. The formulas are checked above.
    for size, minimum in zip(sizes, [100, 1000, 10000, 100000, 1000000]):
        assert getNumber(size) >= minimum
        assert getNumber(size - 1) < minimum
