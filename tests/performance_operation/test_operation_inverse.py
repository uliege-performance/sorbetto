# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import (
    AbstractOperationOnTwoClassClassificationPerformances,
    OperationClassPriorsShift,
    OperationFilter,
    OperationPredictionRatesShift,
)


def _toArray(performance: TwoClassClassificationPerformance) -> np.ndarray:
    return np.array(
        [performance.ptn, performance.pfp, performance.pfn, performance.ptp]
    )


def test_abstract_class():
    with pytest.raises(TypeError):
        AbstractOperationOnTwoClassClassificationPerformances("name")  # type: ignore


@pytest.mark.parametrize(
    "operation",
    [
        OperationFilter(Importance(0.2, 0.7, 0.3, 0.8)),
        OperationFilter(Importance(1e12, 2e12, 3e12, 4e12)),
        OperationClassPriorsShift(0.3, 0.8, strict=False),
        OperationPredictionRatesShift(0.3, 0.8, strict=False),
    ],
    ids=["filtering", "filtering with large values", "priors shift", "rates shift"],
)
def test_inverse(operation):
    assert isinstance(operation, AbstractOperationOnTwoClassClassificationPerformances)
    inverse = operation.getInverse()
    assert type(inverse) is type(operation)
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    for performance in distribution.sampleOnRegularGrid(grid_size=6):
        expected = _toArray(performance)
        assert np.allclose(_toArray(inverse(operation(performance))), expected)
        assert np.allclose(_toArray(operation(inverse(performance))), expected)


@pytest.mark.parametrize(
    "operation_class", [OperationClassPriorsShift, OperationPredictionRatesShift]
)
def test_inverse_of_strict_shifts(operation_class):
    # Both the prior and the prediction rate of the positive class are 0.5.
    performance = TwoClassClassificationPerformance(0.4, 0.1, 0.1, 0.4)
    operation = operation_class(0.5, 0.2)
    inverse = operation.getInverse()
    assert inverse.strict
    result = inverse(operation(performance))
    assert np.allclose(_toArray(result), _toArray(performance))
    with pytest.raises(ValueError):
        inverse(performance)


def test_filtering_that_is_not_invertible():
    operation = OperationFilter(Importance(0, 1, 1, 1))
    with pytest.raises(ValueError, match="not invertible"):
        operation.getInverse()
