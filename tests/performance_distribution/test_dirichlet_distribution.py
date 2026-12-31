# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import itertools
import math

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import beta, dirichlet, ks_2samp, kstest

from sorbetto.performance_distribution import (
    AbstractDistributionOfTwoClassClassificationPerformances,
    DirichletDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformances,
)

Dirichlet = DirichletDistributionOfTwoClassClassificationPerformances
ALPHAS = [
    (1.0, 1.0, 1.0, 1.0),
    (0.5, 0.5, 0.5, 0.5),
    (7.0, 1.5, 0.3, 2.0),
    (0.01, 0.02, 0.03, 0.005),
    (1e-6, 2e-6, 3e-6, 1e-6),
    (300.0, 20.0, 50.0, 100.0),
    (5e5, 1e5, 2e5, 3e5),
    (1e4, 0.1, 1.0, 30.0),
]


def _toArray(performances):
    p = performances
    return np.stack([p.ptn, p.pfp, p.pfn, p.ptp], axis=-1)


def _getCoefficients(num, seed=0):
    k = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(num, 5))
    k[:, 4] *= 0.5
    return [tuple(row) for row in k.tolist()]


def test_properties():
    distribution = Dirichlet(1.0, 2.0, 3.0, 4.0, name="my distribution")
    assert isinstance(
        distribution, AbstractDistributionOfTwoClassClassificationPerformances
    )
    assert distribution.name == "my distribution"
    assert distribution.alpha_tn == 1.0
    assert distribution.alpha_fp == 2.0
    assert distribution.alpha_fn == 3.0
    assert distribution.alpha_tp == 4.0
    mean = distribution.getMean()
    assert np.allclose([mean.ptn, mean.pfp, mean.pfn, mean.ptp], [0.1, 0.2, 0.3, 0.4])


@pytest.mark.parametrize("alphas", ALPHAS)
def test_random_performances(alphas):
    np.random.seed(0)
    distribution = Dirichlet(*alphas)
    p = distribution.drawOneAtRandom()
    assert np.isclose(p.ptn + p.pfp + p.pfn + p.ptp, 1.0)
    n = 10000
    mat = _toArray(distribution.drawAtRandom(n))
    assert mat.shape == (n, 4)
    total = sum(alphas)
    mean = np.array(alphas) / total
    std = np.sqrt(mean * (1.0 - mean) / (total + 1.0))
    assert np.all(np.abs(mat.mean(axis=0) - mean) <= 5.0 * std / math.sqrt(n))
    for k in _getCoefficients(20):
        expected = np.mean(mat @ np.array(k[:4]) + k[4] <= 0.0)
        actual = distribution.getProbabilityBelowHyperplane(*k)
        assert abs(actual - expected) < 0.025  # 5 standard deviations


def test_uniform_distribution():
    dirichlet = Dirichlet(1.0, 1.0, 1.0, 1.0)
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    for k in _getCoefficients(200, seed=1):
        actual = dirichlet.getProbabilityBelowHyperplane(*k)
        expected = uniform.getProbabilityBelowHyperplane(*k)
        assert np.isclose(actual, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("alphas", ALPHAS)
def test_marginal_distributions(alphas):
    # The sum of some of the probabilities follows a beta distribution.
    f = Dirichlet(*alphas).getProbabilityBelowHyperplane
    total = sum(alphas)
    for subset in (0,), (1,), (2,), (3,), (0, 3), (0, 1), (1, 3), (1, 2, 3):
        a = sum(alphas[i] for i in subset)
        k = [1.0 if i in subset else 0.0 for i in range(4)]
        std = math.sqrt(a * (total - a) / (total + 1.0)) / total
        candidates = [1e-6, 0.01, 0.5, 0.99, *(a / total + std * np.arange(-3, 4))]
        for x in candidates:
            if 1e-7 < x < 1.0 - 1e-7:
                expected = beta.cdf(x, a, total - a)
                assert np.isclose(f(*k, -float(x)), expected, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("alphas", ALPHAS)
def test_complement_scale_and_constant_expression(alphas):
    f = Dirichlet(*alphas).getProbabilityBelowHyperplane
    for k in _getCoefficients(30, seed=2):
        p = f(*k)
        assert 0.0 <= p <= 1.0
        assert np.isclose(p + f(*[-x for x in k]), 1.0)
        assert np.isclose(p, f(*[1e-6 * x for x in k]))
    # The hyperplane is included.
    assert f(0.0, 0.0, 0.0, 0.0, 0.0) == 1.0
    assert f(1.0, 1.0, 1.0, 1.0, -1.0) == 1.0
    assert f(1.0, 1.0, 1.0, 1.0, -0.9) == 0.0
    # The performances for which P({tn}) <= 0 are on the boundary.
    assert f(1.0, 0.0, 0.0, 0.0, 0.0) == 0.0


def test_invalid_arguments():
    for value in 0.0, -1.0, 1, None, math.nan, math.inf:
        for i in range(4):
            alphas = [1.0] * 4
            alphas[i] = value
            with pytest.raises(AssertionError):
                Dirichlet(*alphas)
    distribution = Dirichlet(1.0, 1.0, 1.0, 1.0)
    for value in 1, math.nan:
        with pytest.raises(AssertionError):
            distribution.getProbabilityBelowHyperplane(1.0, 1.0, 1.0, 1.0, value)


@pytest.mark.parametrize("alphas", ALPHAS[1:])
def test_grid(alphas):
    n = 12
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    regular = _toArray(uniform.sampleOnRegularGrid(n))
    grid = _toArray(Dirichlet(*alphas).sampleOnRegularGrid(n))
    assert grid.shape == (3 * len(regular), 4)
    assert np.all(grid >= 0.0)
    assert np.allclose(grid.sum(axis=1), 1.0)
    # The three samplings are for the prior, for the prediction rate, and for the accuracy.
    for sampling, pair in zip(np.split(grid, 3), ([2, 3], [1, 3], [0, 3])):
        # The boundary is preserved.
        assert np.all(sampling[regular == 0.0] <= 1e-15)
        # The performances with, for example, the same class priors still have the same class
        # priors.
        before = np.round(n * regular[:, pair].sum(axis=1))
        after = sampling[:, pair].sum(axis=1)
        for value in range(n + 1):
            assert np.ptp(after[before == value]) < 1e-12


def test_grid_for_uniform_distribution():
    # There is no repetition.
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    expected = _toArray(uniform.sampleOnRegularGrid(12))
    for alpha in 1.0, sum([0.1] * 10):
        actual = Dirichlet(alpha, 1.0, 1.0, 1.0).sampleOnRegularGrid(12)
        assert np.array_equal(_toArray(actual), expected)
    assert len(np.unique(expected, axis=0)) == len(expected)


def test_is_uniform():
    assert UniformDistributionOfTwoClassClassificationPerformances().isUniform()
    assert Dirichlet(1.0, 1.0, 1.0, 1.0).isUniform()
    # With rounding errors.
    assert Dirichlet(sum([0.1] * 10), 1.0, 1.0, 1.0).isUniform()
    # Symmetric, but not uniform.
    assert not Dirichlet(2.0, 2.0, 2.0, 2.0).isUniform()
    for i in range(4):
        for alpha in 0.5, 0.999, 1.001, 3.0:
            alphas = [1.0] * 4
            alphas[i] = alpha
            assert not Dirichlet(*alphas).isUniform()


def test_uniform_distribution_is_a_dirichlet_distribution():
    uniform = UniformDistributionOfTwoClassClassificationPerformances(name="U")
    assert isinstance(uniform, Dirichlet)
    assert uniform.name == "U"
    assert UniformDistributionOfTwoClassClassificationPerformances().name
    for alpha in uniform.alpha_tn, uniform.alpha_fp, uniform.alpha_fn, uniform.alpha_tp:
        assert alpha == 1.0
    # The methods that are overridden for efficiency only.
    assert uniform.getMean() == Dirichlet.getMean(uniform)
    k = (0.3, -0.7, 0.2, 0.9, -0.1)
    assert np.isclose(
        uniform.getProbabilityBelowHyperplane(*k),
        Dirichlet.getProbabilityBelowHyperplane(uniform, *k),
    )
    np.random.seed(0)
    a = _toArray(uniform.drawAtRandom(5000))
    b = _toArray(Dirichlet.drawAtRandom(uniform, 5000))
    for i in range(4):
        assert ks_2samp(a[:, i], b[:, i]).pvalue > 1e-3
    # The one on which the parent class relies.
    n = 6
    size = (n + 1) * (n + 2) * (n + 3) // 6
    assert len(uniform.sampleOnRegularGrid(n)) == size
    assert len(Dirichlet.sampleOnRegularGrid(uniform, n)) == size


@pytest.mark.parametrize("permutation", itertools.permutations(range(4)))
def test_grid_is_symmetric(permutation):
    # Permuting the outcomes gives the same multiset, in another order.
    alphas = (7.0, 1.5, 0.3, 2.0)
    permutation = list(permutation)
    grid = _toArray(Dirichlet(*alphas).sampleOnRegularGrid(6))[:, permutation]
    other = Dirichlet(*[alphas[i] for i in permutation]).sampleOnRegularGrid(6)
    distances = cdist(grid, _toArray(other))
    rows, columns = linear_sum_assignment(distances)
    assert np.max(distances[rows, columns]) < 1e-9


UNIFORM = [1.0] * 4


@pytest.mark.parametrize("alphas", ALPHAS[:3] + ALPHAS[5:7])
@pytest.mark.parametrize(
    "permutation",
    [
        Dirichlet._PERMUTATION_PRIOR_POS,
        Dirichlet._PERMUTATION_RATE_POS,
        Dirichlet._PERMUTATION_ACCURACY,
    ],
)
def test_transformations_of_distributions(alphas, permutation):
    n = 20000
    rng = np.random.default_rng(0)
    for source, target in (UNIFORM, alphas), (alphas, UNIFORM):
        mat = Dirichlet._transform(
            rng.dirichlet(source, size=n), source, target, permutation
        )
        total = sum(target)
        for subset in (0,), (1,), (2,), (3,), (0, 3), (1, 3):
            a = sum(target[i] for i in subset)
            values = mat[:, list(subset)].sum(axis=1)
            assert kstest(values, beta(a, total - a).cdf).pvalue > 1e-3
        expected = dirichlet(target).cov()
        atol = 0.05 * expected.max()
        assert np.allclose(np.cov(mat.T), expected, rtol=0.0, atol=atol)
