# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest
from scipy.stats import beta, dirichlet, kstest

from sorbetto.performance import TwoClassClassificationPerformance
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


@pytest.mark.parametrize("alphas", ALPHAS)
def test_grid(alphas):
    n = 12
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    regular = _toArray(uniform.sampleOnRegularGrid(n))
    grid = _toArray(Dirichlet(*alphas).sampleOnRegularGrid(n))
    assert grid.shape == regular.shape
    assert np.all(grid >= 0.0)
    assert np.allclose(grid.sum(axis=1), 1.0)
    # The boundary is preserved.
    assert np.all(grid[regular == 0.0] <= 1e-15)
    # The performances with the same class priors still have the same class priors.
    before = np.round(n * (regular[:, 2] + regular[:, 3]))
    after = grid[:, 2] + grid[:, 3]
    for value in range(n + 1):
        assert np.ptp(after[before == value]) < 1e-12


def test_grid_for_uniform_distribution():
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    expected = _toArray(uniform.sampleOnRegularGrid(12))
    actual = _toArray(Dirichlet(1.0, 1.0, 1.0, 1.0).sampleOnRegularGrid(12))
    assert np.allclose(actual, expected, rtol=0.0, atol=1e-10)


UNIFORM = [1.0] * 4


@pytest.mark.parametrize("alphas", ALPHAS[:3] + ALPHAS[5:7])
def test_transformations_of_distributions(alphas):
    n = 20000
    rng = np.random.default_rng(0)
    for source, target in (UNIFORM, alphas), (alphas, UNIFORM):
        mat = Dirichlet._transform(rng.dirichlet(source, size=n), source, target)
        total = sum(target)
        for subset in (0,), (1,), (2,), (3,), (0, 3), (1, 3):
            a = sum(target[i] for i in subset)
            values = mat[:, list(subset)].sum(axis=1)
            assert kstest(values, beta(a, total - a).cdf).pvalue > 1e-3
        expected = dirichlet(target).cov()
        atol = 0.05 * expected.max()
        assert np.allclose(np.cov(mat.T), expected, rtol=0.0, atol=atol)


@pytest.mark.parametrize("alphas", ALPHAS[:3] + ALPHAS[5:7])
def test_from_uniform_and_to_uniform_are_inverse(alphas):
    np.random.seed(0)
    distribution = Dirichlet(*alphas)
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    for _ in range(50):
        p = uniform.drawOneAtRandom()
        assert distribution.toUniform(distribution.fromUniform(p)).isClose(p, 1e-7)
        p = distribution.drawOneAtRandom()
        assert distribution.fromUniform(distribution.toUniform(p)).isClose(p, 1e-7)


def test_from_uniform_formula():
    tn, fp, fn, tp = 7.0, 1.5, 0.3, 2.0
    distribution = Dirichlet(tn, fp, fn, tp)
    p = TwoClassClassificationPerformance(0.42, 0.18, 0.1, 0.3, name="A")
    result = distribution.fromUniform(p)
    prior_pos = beta.ppf(3 * 0.4**2 - 2 * 0.4**3, fn + tp, tn + fp)
    tnr = beta.ppf(0.7, tn, fp)
    tpr = beta.ppf(0.75, tp, fn)
    assert np.isclose(result.ptn, (1 - prior_pos) * tnr)
    assert np.isclose(result.pfp, (1 - prior_pos) * (1 - tnr))
    assert np.isclose(result.pfn, prior_pos * (1 - tpr))
    assert np.isclose(result.ptp, prior_pos * tpr)
    assert result.name == "A (from uniform)"
    assert distribution.toUniform(p).name == "A (to uniform)"


@pytest.mark.parametrize("alphas", ALPHAS)
def test_transformations_of_the_boundary(alphas):
    distribution = Dirichlet(*alphas)
    for i in range(4):
        # The vertices do not move, although either TNR or TPR is undefined there.
        probabilities = [0.0] * 4
        probabilities[i] = 1.0
        vertex = TwoClassClassificationPerformance(*probabilities)
        assert distribution.fromUniform(vertex).isClose(vertex)
        assert distribution.toUniform(vertex).isClose(vertex)
        # The faces are preserved.
        probabilities = [0.2, 0.3, 0.4, 0.1]
        probabilities[(i + 1) % 4] += probabilities[i]
        probabilities[i] = 0.0
        p = TwoClassClassificationPerformance(*probabilities)
        for result in distribution.fromUniform(p), distribution.toUniform(p):
            assert result.getMassFunction()[i] == 0.0


def test_transformations_for_uniform_distribution():
    distribution = Dirichlet(*UNIFORM)
    p = TwoClassClassificationPerformance(0.2, 0.3, 0.4, 0.1)
    assert distribution.fromUniform(p).isClose(p)
    assert distribution.toUniform(p).isClose(p)


def test_transformations_reject_other_types():
    distribution = Dirichlet(*UNIFORM)
    for argument in None, [0.25] * 4, distribution.drawAtRandom(3):
        with pytest.raises(AssertionError):
            distribution.fromUniform(argument)
        with pytest.raises(AssertionError):
            distribution.toUniform(argument)
