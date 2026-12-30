# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import (
    AbstractOperationOnTwoClassClassificationPerformances,
    LinearOperationOnTwoClassClassificationPerformances,
    OperationClassesSwap,
    OperationPredictedClassChange,
)


def _getRandomMatrix(seed: int = 0) -> np.ndarray:
    # Each column is drawn from a Dirichlet distribution, so that its sum is 1.
    return np.random.default_rng(seed).dirichlet(np.ones(4), size=4).T


def _getGrid() -> FiniteSetOfTwoClassClassificationPerformances:
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    return distribution.sampleOnRegularGrid(grid_size=6)


def test_rows_are_outputs_and_columns_are_inputs():
    # All false positives become true negatives.
    matrix = np.eye(4)
    matrix[:, 1] = [1, 0, 0, 0]
    operation = LinearOperationOnTwoClassClassificationPerformances(matrix)
    result = operation(TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4, name="A"))
    assert np.allclose(result.getMassFunction(), [0.3, 0.0, 0.3, 0.4])
    assert result.name == "A (transformed)"


@pytest.mark.parametrize("seed", range(10))
def test_matrix_product(seed):
    matrix = _getRandomMatrix(seed)
    operation = LinearOperationOnTwoClassClassificationPerformances(matrix)
    assert isinstance(operation, AbstractOperationOnTwoClassClassificationPerformances)
    for performance in _getGrid():
        expected = matrix @ performance.getMassFunction()
        assert np.allclose(operation(performance).getMassFunction(), expected)


def test_finite_set():
    performances = _getGrid()
    operation = LinearOperationOnTwoClassClassificationPerformances(_getRandomMatrix())
    result = operation(performances)
    assert isinstance(result, FiniteSetOfTwoClassClassificationPerformances)
    assert result.name == f"{performances.name} (transformed)"
    assert len(result) == len(performances)
    for before, after in zip(performances, result):
        assert np.array_equal(
            after.getMassFunction(), operation(before).getMassFunction()
        )
    # By linearity, the mean is transformed as the performances.
    assert np.allclose(
        result.getMean().getMassFunction(),
        operation(performances.getMean()).getMassFunction(),
    )


def test_inverse_of_permutation():
    # A cyclic permutation is not equal to its inverse.
    matrix = np.eye(4, dtype=int)[[1, 2, 3, 0]]
    operation = LinearOperationOnTwoClassClassificationPerformances(matrix)
    inverse = operation.getInverse()
    assert np.array_equal(
        inverse.transition_matrix @ operation.transition_matrix, np.eye(4)
    )
    for performance in _getGrid():
        expected = performance.getMassFunction()
        assert np.allclose(inverse(operation(performance)).getMassFunction(), expected)
        assert np.allclose(operation(inverse(performance)).getMassFunction(), expected)


@pytest.mark.parametrize(
    "matrix",
    [
        np.full((4, 4), 0.25),  # singular
        0.9 * np.eye(4) + 0.025,  # the inverse matrix has negative elements
        np.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    ],
)
def test_not_invertible(matrix):
    operation = LinearOperationOnTwoClassClassificationPerformances(matrix)
    with pytest.raises(ValueError, match="not invertible"):
        operation.getInverse()


def test_accumulated_tolerances():
    # Both the matrix and the performance are just within their tolerances.
    operation = LinearOperationOnTwoClassClassificationPerformances(
        np.eye(4) * (1 + 9e-9)
    )
    performance = TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4 + 9e-9)
    assert np.isclose(operation(performance).getMassFunction().sum(), 1.0, atol=1e-15)


def test_matrix_is_copied_and_read_only():
    matrix = np.eye(4)
    operation = LinearOperationOnTwoClassClassificationPerformances(matrix)
    matrix[0, 0] = 5.0
    assert np.array_equal(operation.transition_matrix, np.eye(4))
    with pytest.raises(ValueError):
        operation.transition_matrix[0, 0] = 5.0


def test_bad_arguments():
    cls = LinearOperationOnTwoClassClassificationPerformances
    with pytest.raises(TypeError):
        cls(np.eye(4).tolist())  # type: ignore
    with pytest.raises(TypeError):
        cls(np.eye(4, dtype=complex))
    with pytest.raises(ValueError, match="shape"):
        cls(np.eye(3))
    with pytest.raises(ValueError, match="column"):
        cls(np.full((4, 4), 1 / 16))
    with pytest.raises(ValueError, match="column"):
        cls(_getRandomMatrix().T)  # the sum of each row is 1
    for value in (-0.1, np.nan, np.inf):
        matrix = np.eye(4)
        matrix[0, 0] = value
        with pytest.raises(ValueError):
            cls(matrix)
    with pytest.raises(TypeError):
        cls(np.eye(4))(np.array([0.1, 0.2, 0.3, 0.4]))  # type: ignore


def test_name():
    cls = LinearOperationOnTwoClassClassificationPerformances
    assert cls(np.eye(4)).name == "linear operation"
    assert cls(np.eye(4), name="identity").name == "identity"


def test_equality():
    cls = LinearOperationOnTwoClassClassificationPerformances
    matrix = _getRandomMatrix()
    operation = cls(matrix)
    # The name is ignored.
    assert operation == cls(matrix, name="other name")
    assert hash(operation) == hash(cls(matrix, name="other name"))
    assert operation != cls(_getRandomMatrix(seed=1))

    # There is no tolerance.
    almost_identity = np.eye(4)
    almost_identity[0, 0] -= 1e-12
    assert cls(np.eye(4)) != cls(almost_identity)

    # Zeros of different signs are equal, and so must be the hashes.
    negative_zeros = np.where(np.eye(4) == 0.0, -0.0, 1.0)
    assert cls(np.eye(4)) == cls(negative_zeros)
    assert hash(cls(np.eye(4))) == hash(cls(negative_zeros))

    assert operation != "a string"
    assert operation != matrix.tolist()


def test_equality_with_child_classes():
    cls = LinearOperationOnTwoClassClassificationPerformances
    swap = OperationClassesSwap()
    generic = cls(np.eye(4)[::-1])
    assert swap == generic
    assert generic == swap
    assert hash(swap) == hash(generic)
    assert swap == swap.getInverse()
    assert swap != OperationPredictedClassChange()
    assert len({swap, generic, OperationPredictedClassChange()}) == 2
