# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
)

FixedPriors = UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors
FixedRates = (
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates
)
DISTRIBUTIONS = [
    UniformDistributionOfTwoClassClassificationPerformances(),
    FixedPriors(0.0),
    FixedPriors(0.3),
    FixedPriors(0.5),
    FixedPriors(1.0),
    FixedRates(0.0),
    FixedRates(0.2),
    FixedRates(0.5),
    FixedRates(1.0),
]


def _getCoefficients(num, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.uniform(-1.0, 1.0, size=(num, 5))
    k[:, 4] *= 0.5
    return [tuple(row) for row in k.tolist()]


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_comparison_with_random_performances(distribution):
    np.random.seed(0)
    n = 20000
    performances = distribution.drawAtRandom(n)
    mat = np.stack(
        [performances.ptn, performances.pfp, performances.pfn, performances.ptp],
        axis=-1,
    )
    for k in _getCoefficients(40):
        expected = np.mean(mat @ np.array(k[:4]) + k[4] <= 0.0)
        actual = distribution.getProbabilityBelowHyperplane(*k)
        assert 0.0 <= actual <= 1.0
        # More than 5 standard deviations.
        assert abs(actual - expected) < 0.02


@pytest.mark.parametrize("fixed", [FixedPriors, FixedRates])
def test_consistency_between_distributions(fixed):
    # The uniform distribution over all performances is a mixture of the ones for fixed class
    # priors (or prediction rates), with weights given by the Beta(2,2) distribution.
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    n = 1000
    grid = (np.arange(n) + 0.5) / n
    weights = 6.0 * grid * (1.0 - grid) / n
    conditional = [fixed(x) for x in grid.tolist()]
    for k in _getCoefficients(40, seed=1):
        values = [d.getProbabilityBelowHyperplane(*k) for d in conditional]
        actual = distribution.getProbabilityBelowHyperplane(*k)
        assert np.isclose(actual, np.dot(weights, values), rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_complement_and_scale(distribution):
    for k in _getCoefficients(100, seed=2):
        p = distribution.getProbabilityBelowHyperplane(*k)
        opposite = distribution.getProbabilityBelowHyperplane(*[-x for x in k])
        scaled = distribution.getProbabilityBelowHyperplane(*[1e-6 * x for x in k])
        assert np.isclose(p + opposite, 1.0)
        assert np.isclose(p, scaled)
        # Adding a constant to all coefficients and removing it from k0 changes nothing.
        shifted = [x + 0.7 for x in k[:4]] + [k[4] - 0.7]
        assert np.isclose(p, distribution.getProbabilityBelowHyperplane(*shifted))


@pytest.mark.parametrize("v", [0.0, 0.1, 0.5, 0.8, 1.0])
def test_known_cumulative_distribution_functions(v):
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    f = distribution.getProbabilityBelowHyperplane
    # PTN, PFP, PFN, and PTP follow the Beta(1,3) distribution.
    for i in range(4):
        k = [0.0] * 4
        k[i] = 1.0
        assert np.isclose(f(*k, -v), 1.0 - (1.0 - v) ** 3)
    # The accuracy follows the Beta(2,2) distribution.
    assert np.isclose(f(1.0, 0.0, 0.0, 1.0, -v), 3.0 * v**2 - 2.0 * v**3)
    # For fixed class priors, TNR is uniform, and so is NPV for fixed prediction rates.
    assert np.isclose(
        FixedPriors(0.3).getProbabilityBelowHyperplane(1.0, 0.0, 0.0, 0.0, -0.7 * v), v
    )
    assert np.isclose(
        FixedRates(0.3).getProbabilityBelowHyperplane(1.0, 0.0, 0.0, 0.0, -0.7 * v), v
    )


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_constant_expression(distribution):
    f = distribution.getProbabilityBelowHyperplane
    # The hyperplane is included.
    assert f(0.0, 0.0, 0.0, 0.0, 0.0) == 1.0
    assert f(0.0, 0.0, 0.0, 0.0, 1.0) == 0.0
    assert f(0.0, 0.0, 0.0, 0.0, -1.0) == 1.0
    # The sum of the four probabilities is 1.
    for k in 0.1, 1.0, 1.7:
        assert f(k, k, k, k, -k) == 1.0
        assert f(k, k, k, k, -0.9 * k) == 0.0


def test_hyperplane_containing_all_performances():
    # The rounding errors must not matter.
    for pos in np.linspace(0.0, 1.0, 101).tolist():
        for k in 0.1, 1.0, 1.7:
            for sign in -1.0, 1.0:
                a, b, c = sign * k, 0.0, -sign * k * pos
                assert (
                    FixedPriors(pos).getProbabilityBelowHyperplane(b, b, a, a, c) == 1
                )
                assert FixedRates(pos).getProbabilityBelowHyperplane(b, a, b, a, c) == 1


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_nearly_equal_coefficients(distribution):
    f = distribution.getProbabilityBelowHyperplane
    for k in (1.0, 1.0, -1.0, -1.0), (1.0, -1.0, 1.0, -1.0), (1.0, 1.0, 1.0, -1.0):
        for epsilon in 1e-6, 1e-9, 1e-14:
            near = [x + i * epsilon for i, x in enumerate(k)]
            assert np.isclose(f(*near, 0.1), f(*k, 0.1), rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_invalid_coefficients(distribution):
    for value in 1, None, math.nan, math.inf:
        for i in range(5):
            k = [1.0] * 5
            k[i] = value
            with pytest.raises(AssertionError):
                distribution.getProbabilityBelowHyperplane(*k)
