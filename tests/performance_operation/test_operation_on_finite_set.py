# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_operation import (
    OperationClassPriorsShift,
    OperationFilter,
    OperationPredictionRatesShift,
)


def _toArray(performances: FiniteSetOfTwoClassClassificationPerformances) -> np.ndarray:
    return np.stack(
        [performances.ptn, performances.pfp, performances.pfn, performances.ptp],
        axis=-1,
    )


def _getPerformances() -> FiniteSetOfTwoClassClassificationPerformances:
    # Both the prior and the prediction rate of the positive class are always 0.5. The
    # first performance occurs twice.
    return FiniteSetOfTwoClassClassificationPerformances(
        [
            TwoClassClassificationPerformance(0.4, 0.1, 0.1, 0.4, name="A"),
            TwoClassClassificationPerformance(0.2, 0.3, 0.3, 0.2, name="B"),
            TwoClassClassificationPerformance(0.4, 0.1, 0.1, 0.4, name="A"),
        ],
        name="my set",
    )


@pytest.mark.parametrize(
    "operation, suffix",
    [
        (OperationFilter(Importance(0.2, 0.7, 0.3, 0.8)), "filtered"),
        (OperationClassPriorsShift(0.5, 0.8), "shifted"),
        (OperationClassPriorsShift(0.3, 0.8, strict=False), "shifted"),
        (OperationPredictionRatesShift(0.5, 0.8), "shifted"),
        (OperationPredictionRatesShift(0.3, 0.8, strict=False), "shifted"),
    ],
)
def test_finite_set(operation, suffix):
    performances = _getPerformances()
    before = _toArray(performances)
    result = operation(performances)

    assert isinstance(result, FiniteSetOfTwoClassClassificationPerformances)
    assert result.name == f"my set ({suffix})"
    assert [p.name for p in result] == [f"{name} ({suffix})" for name in "ABA"]
    expected = [operation(p) for p in performances]
    assert np.array_equal(
        _toArray(result), [[p.ptn, p.pfp, p.pfn, p.ptp] for p in expected]
    )

    # The argument is not modified.
    assert performances.name == "my set"
    assert [p.name for p in performances] == ["A", "B", "A"]
    assert np.array_equal(_toArray(performances), before)

    assert np.allclose(_toArray(operation.getInverse()(result)), before)


@pytest.mark.parametrize(
    "operation_class", [OperationClassPriorsShift, OperationPredictionRatesShift]
)
def test_strict_shift_with_one_unexpected_performance(operation_class):
    unexpected = TwoClassClassificationPerformance(0.7, 0.1, 0.1, 0.1, name="C")
    performances = FiniteSetOfTwoClassClassificationPerformances(
        [*_getPerformances(), unexpected]
    )
    with pytest.raises(ValueError, match="'C'"):
        operation_class(0.5, 0.8)(performances)
    assert len(operation_class(0.5, 0.8, strict=False)(performances)) == 4


def test_filtering_undefined_for_one_performance():
    undefined = TwoClassClassificationPerformance(1.0, 0.0, 0.0, 0.0)
    performances = FiniteSetOfTwoClassClassificationPerformances(
        [*_getPerformances(), undefined]
    )
    with pytest.raises(ValueError, match="undefined"):
        OperationFilter(Importance(0, 1, 1, 1))(performances)


@pytest.mark.parametrize(
    "operation",
    [
        OperationFilter(Importance(1, 1, 1, 1)),
        OperationClassPriorsShift(0.5, 0.8),
        OperationPredictionRatesShift(0.5, 0.8),
    ],
)
def test_wrong_type(operation):
    with pytest.raises(TypeError, match="FiniteSet"):
        operation(list(_getPerformances()))
