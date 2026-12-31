# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy.stats import beta, kstest

from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    DirichletDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import (
    AbstractOperationOnTwoClassClassificationPerformances,
    OperationFromDirichletToDirichlet,
)

Operation = OperationFromDirichletToDirichlet
Dirichlet = DirichletDistributionOfTwoClassClassificationPerformances
UNIFORM = (1.0, 1.0, 1.0, 1.0)
A = (7.0, 1.5, 0.3, 2.0)
B = (30.0, 20.0, 5.0, 10.0)
VARIANTS = [Operation.PRIOR_POS, Operation.RATE_POS, Operation.ACCURACY]
PAIRS = [(A, B), (B, A), (UNIFORM, A), (B, UNIFORM)]


def _toArray(performances):
    p = performances
    return np.stack([p.ptn, p.pfp, p.pfn, p.ptp], axis=-1)


def test_properties():
    source, target = Dirichlet(*A), Dirichlet(*B)
    operation = Operation(source, target)
    assert isinstance(operation, AbstractOperationOnTwoClassClassificationPerformances)
    assert operation.source is source
    assert operation.target is target
    inverse = operation.getInverse()
    assert isinstance(inverse, Operation)
    assert inverse.source is target
    assert inverse.target is source
    named = Operation(source, target, name="my operation")
    assert named.name == "my operation"
    assert "my operation" in str(named)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("source, target", PAIRS)
def test_distribution_of_the_result(source, target, variant):
    np.random.seed(0)
    operation = Operation(Dirichlet(*source), Dirichlet(*target), variant)
    result = _toArray(operation(operation.source.drawAtRandom(10000)))
    total = sum(target)
    for subset in (0,), (1,), (2,), (3,), (0, 3), (1, 3):
        a = sum(target[i] for i in subset)
        values = result[:, list(subset)].sum(axis=1)
        assert kstest(values, beta(a, total - a).cdf).pvalue > 1e-3


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("source, target", PAIRS)
def test_formula_and_inverse(source, target, variant):
    operation = Operation(Dirichlet(*source), Dirichlet(*target), variant)
    p = TwoClassClassificationPerformance(0.5, 0.2, 0.1, 0.2, name="P")
    result = operation(p)
    assert result.name == "P (from Dirichlet to Dirichlet)"

    # The pair whose probability is the first variable, and the other pair.
    (a, b), (c, d) = {
        Operation.PRIOR_POS: ((3, 2), (0, 1)),
        Operation.RATE_POS: ((3, 1), (0, 2)),
        Operation.ACCURACY: ((3, 0), (2, 1)),
    }[variant]

    def move(x, i, j):
        cdf = beta.cdf(x, sum(source[k] for k in i), sum(source[k] for k in j))
        return beta.ppf(cdf, sum(target[k] for k in i), sum(target[k] for k in j))

    m = p.getMassFunction()
    first = move(m[a] + m[b], (a, b), (c, d))
    second = move(m[a] / (m[a] + m[b]), (a,), (b,))
    third = move(m[c] / (m[c] + m[d]), (c,), (d,))
    expected = np.empty(4)
    expected[[a, b]] = first * second, first * (1 - second)
    expected[[c, d]] = (1 - first) * third, (1 - first) * (1 - third)
    assert np.allclose(result.getMassFunction(), expected)
    assert operation.getInverse()(result).isClose(p, 1e-7)


# From the least to the most concentrated distributions.
ALPHAS = [
    (1e-6, 2e-6, 3e-6, 1e-6),
    (0.01, 0.02, 0.03, 0.005),
    (0.5, 0.5, 0.5, 0.5),
    UNIFORM,
    A,
    (300.0, 20.0, 50.0, 100.0),
    (5e5, 1e5, 2e5, 3e5),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("alphas", ALPHAS[2:])
def test_inverse_with_the_uniform_distribution(alphas, variant):
    np.random.seed(0)
    operation = Operation(Dirichlet(*UNIFORM), Dirichlet(*alphas), variant)
    inverse = operation.getInverse()
    for _ in range(50):
        p = operation.source.drawOneAtRandom()
        assert inverse(operation(p)).isClose(p, 1e-7)
        p = operation.target.drawOneAtRandom()
        assert operation(inverse(p)).isClose(p, 1e-7)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("alphas", ALPHAS)
def test_boundary(alphas, variant):
    operation = Operation(Dirichlet(*UNIFORM), Dirichlet(*alphas), variant)
    for op in operation, operation.getInverse():
        for i in range(4):
            # The vertices do not move, although either TNR or TPR is undefined there.
            probabilities = [0.0] * 4
            probabilities[i] = 1.0
            vertex = TwoClassClassificationPerformance(*probabilities)
            assert op(vertex).isClose(vertex)
            # The faces are preserved.
            probabilities = [0.2, 0.3, 0.4, 0.1]
            probabilities[(i + 1) % 4] += probabilities[i]
            probabilities[i] = 0.0
            p = TwoClassClassificationPerformance(*probabilities)
            assert op(p).getMassFunction()[i] == 0.0


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("alphas", [UNIFORM, A, B])
def test_identity(alphas, variant):
    operation = Operation(Dirichlet(*alphas), Dirichlet(*alphas), variant)
    p = TwoClassClassificationPerformance(0.5, 0.2, 0.1, 0.2)
    assert operation(p).isClose(p, 1e-9)


@pytest.mark.parametrize("variant", VARIANTS)
def test_composition(variant):
    a, b, uniform = Dirichlet(*A), Dirichlet(*B), Dirichlet(*UNIFORM)
    p = TwoClassClassificationPerformance(0.5, 0.2, 0.1, 0.2)
    direct = Operation(a, b, variant)(p)
    step = Operation(a, uniform, variant)(p)
    assert Operation(uniform, b, variant)(step).isClose(direct, 1e-9)


def test_variants():
    source, target = Dirichlet(*A), Dirichlet(*B)
    assert Operation(source, target).variant == Operation.PRIOR_POS
    for variant in VARIANTS:
        operation = Operation(source, target, variant)
        assert operation.variant == variant
        assert operation.getInverse().variant == variant
        assert variant in str(operation)
    for variant in "unknown", None, 0, ["accuracy"]:
        with pytest.raises(ValueError, match="variant"):
            Operation(source, target, variant)


def test_the_variants_are_different():
    p = TwoClassClassificationPerformance(0.5, 0.2, 0.1, 0.2)
    results = [Operation(Dirichlet(*A), Dirichlet(*B), v)(p) for v in VARIANTS]
    for i in range(3):
        for j in range(i):
            assert not results[i].isClose(results[j], 1e-3)


@pytest.mark.parametrize("variant", VARIANTS)
def test_planes_that_are_preserved(variant):
    operation = Operation(Dirichlet(*A), Dirichlet(*B), variant)
    grid = UniformDistributionOfTwoClassClassificationPerformances()
    performances = grid.sampleOnRegularGrid(8)
    before, after = _toArray(performances), _toArray(operation(performances))
    pairs = {
        Operation.PRIOR_POS: [2, 3],
        Operation.RATE_POS: [1, 3],
        Operation.ACCURACY: [0, 3],
    }
    for other, pair in pairs.items():
        x = np.round(8 * before[:, pair].sum(axis=1))
        y = after[:, pair].sum(axis=1)
        preserved = all(np.ptp(y[x == value]) < 1e-9 for value in range(9))
        assert preserved == (other == variant)


def test_swapping_the_classes_swaps_the_variants():
    # Swapping the ground-truth and predicted classes swaps fp and fn.
    def swap(x):
        return x[0], x[2], x[1], x[3]

    p = TwoClassClassificationPerformance(0.5, 0.2, 0.1, 0.2)
    q = TwoClassClassificationPerformance(*swap(p.getMassFunction()))
    result = Operation(Dirichlet(*A), Dirichlet(*B), Operation.RATE_POS)(p)
    swapped = Operation(Dirichlet(*swap(A)), Dirichlet(*swap(B)))(q)
    assert np.allclose(swap(result.getMassFunction()), swapped.getMassFunction())


@pytest.mark.parametrize("variant", VARIANTS)
def test_finite_set(variant):
    operation = Operation(Dirichlet(*A), Dirichlet(*B), variant)
    performances = FiniteSetOfTwoClassClassificationPerformances(
        [
            TwoClassClassificationPerformance(0.4, 0.1, 0.1, 0.4, name="A"),
            TwoClassClassificationPerformance(0.0, 0.0, 0.3, 0.7, name="B"),
            TwoClassClassificationPerformance(0.4, 0.1, 0.1, 0.4, name="A"),
        ],
        name="my set",
    )
    before = _toArray(performances)
    result = operation(performances)
    suffix = "(from Dirichlet to Dirichlet)"
    assert isinstance(result, FiniteSetOfTwoClassClassificationPerformances)
    assert result.name == f"my set {suffix}"
    assert [p.name for p in result] == [f"{name} {suffix}" for name in "ABA"]
    for actual, p in zip(result, performances):
        assert actual.isClose(operation(p), 1e-12)
    # The argument is not modified.
    assert np.array_equal(_toArray(performances), before)
    assert [p.name for p in performances] == ["A", "B", "A"]


def test_uniform_distribution():
    uniform = UniformDistributionOfTwoClassClassificationPerformances()
    p = TwoClassClassificationPerformance(0.5, 0.2, 0.1, 0.2)
    for variant in VARIANTS:
        result = Operation(uniform, Dirichlet(*A), variant)(p)
        assert result.isClose(Operation(Dirichlet(*UNIFORM), Dirichlet(*A), variant)(p))
        assert Operation(Dirichlet(*A), uniform, variant)(result).isClose(p, 1e-9)


def test_invalid_arguments():
    dirichlet = Dirichlet(*A)
    for other in None, A, "uniform":
        with pytest.raises(TypeError, match="target"):
            Operation(dirichlet, other)
        with pytest.raises(TypeError, match="source"):
            Operation(other, dirichlet)
    operation = Operation(dirichlet, dirichlet)
    with pytest.raises(TypeError, match="FiniteSet"):
        operation([0.25] * 4)
