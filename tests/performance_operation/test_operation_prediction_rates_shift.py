# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
)
from sorbetto.performance_operation import (
    OperationClassPriorsShift,
    OperationFilter,
    OperationPredictionRatesShift,
)
from sorbetto.ranking import RankingScore

SRC, DST = 0.3, 0.8


def _toArray(performance: TwoClassClassificationPerformance) -> np.ndarray:
    return np.array(
        [performance.ptn, performance.pfp, performance.pfn, performance.ptp]
    )


def _swap(performance: TwoClassClassificationPerformance):
    # Swaps the predicted and ground-truth classes.
    return TwoClassClassificationPerformance(
        performance.ptn, performance.pfn, performance.pfp, performance.ptp
    )


def _getPerformances():
    distribution = (
        UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates(
            SRC
        )
    )
    return distribution.sampleOnRegularGrid(gridSize=6)


def _getAllKindsOfPerformances():
    # There are also performances for which one of the prediction rates is zero.
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    return distribution.sampleOnRegularGrid(grid_size=6)


def test_values():
    operation = OperationPredictionRatesShift(0.5, 0.2)
    result = operation(TwoClassClassificationPerformance(0.4, 0.2, 0.1, 0.3))
    # The ratios are 0.8 / 0.5 = 1.6 and 0.2 / 0.5 = 0.4.
    assert np.allclose(_toArray(result), [0.64, 0.08, 0.16, 0.12])


def test_rates_and_predictive_values():
    operation = OperationPredictionRatesShift(SRC, DST)
    npv = RankingScore.getNegativePredictiveValue()
    ppv = RankingScore.getPositivePredictiveValue()
    for performance in _getPerformances():
        result = operation(performance)
        assert math.isclose(result._rate_pos(), DST)
        assert math.isclose(npv(result), npv(performance), abs_tol=1e-12)
        assert math.isclose(ppv(result), ppv(performance), abs_tol=1e-12)


def test_inverse():
    operation = OperationPredictionRatesShift(SRC, DST)
    inverse = OperationPredictionRatesShift(DST, SRC)
    for performance in _getPerformances():
        result = inverse(operation(performance))
        assert np.allclose(_toArray(result), _toArray(performance))


@pytest.mark.parametrize("strict", [True, False])
def test_symmetry_with_class_priors_shift(strict: bool):
    # When the predicted and ground-truth classes are swapped, the prediction rates become
    # the class priors.
    rates_shift = OperationPredictionRatesShift(SRC, DST, strict=strict)
    priors_shift = OperationClassPriorsShift(SRC, DST, strict=strict)
    performances = _getPerformances() if strict else _getAllKindsOfPerformances()
    for performance in performances:
        expected = _swap(priors_shift(_swap(performance)))
        assert np.allclose(_toArray(rates_shift(performance)), _toArray(expected))


def test_composition_with_ranking_scores():
    operation = OperationPredictionRatesShift(SRC, DST, strict=False)
    r_neg, r_pos = (1 - DST) / (1 - SRC), DST / SRC
    score = RankingScore(Importance(0.8, 0.4, 0.6, 0.2))
    composition = RankingScore(
        Importance(0.8 * r_neg, 0.4 * r_pos, 0.6 * r_neg, 0.2 * r_pos)
    )
    for performance in _getAllKindsOfPerformances():
        value = score(operation(performance))
        assert math.isclose(value, composition(performance), abs_tol=1e-12)


def test_not_strict_with_other_rates():
    operation = OperationPredictionRatesShift(0.5, 0.2, strict=False)
    result = operation(TwoClassClassificationPerformance(0.1, 0.2, 0.1, 0.6))
    # The prediction rate for the positive class goes from 0.8 to 0.5, and not to 0.2.
    assert np.allclose(_toArray(result), [0.25, 0.125, 0.25, 0.375])


def test_is_a_filtering():
    operation = OperationPredictionRatesShift(0.5, 0.2)
    assert isinstance(operation, OperationFilter)
    assert operation.importance == Importance(1.6, 0.4, 1.6, 0.4)
    assert operation.strict is True


def test_names():
    performance = TwoClassClassificationPerformance(0.4, 0.2, 0.1, 0.3, "my perf")
    operation = OperationPredictionRatesShift(0.5, 0.2)
    assert operation.name == "prediction rates shift"
    assert operation(performance).name == "my perf (shifted)"
    assert performance.name == "my perf"
    assert OperationPredictionRatesShift(0.5, 0.2, name="my shift").name == "my shift"


def test_invalid_arguments():
    for rate in (0.0, 1.0, -0.1, 1.1, math.nan):
        with pytest.raises(ValueError):
            OperationPredictionRatesShift(rate, 0.5)
        with pytest.raises(ValueError):
            OperationPredictionRatesShift(0.5, rate)
    with pytest.raises(TypeError):
        OperationPredictionRatesShift(0.5, 1)
    with pytest.raises(TypeError):
        OperationPredictionRatesShift(0.5, 0.2, "my shift")  # type: ignore

    operation = OperationPredictionRatesShift(0.5, 0.2)
    with pytest.raises(TypeError):
        operation((0.4, 0.2, 0.1, 0.3))  # type: ignore
    performance = TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3, "my perf")
    with pytest.raises(ValueError, match="equal to 0.5, .*'my perf'.*equal to 0.4"):
        operation(performance)
    with pytest.raises(ValueError):
        # The rates are very close to the expected ones, but a class is never predicted.
        OperationPredictionRatesShift(1e-9, 0.5)(
            TwoClassClassificationPerformance(0.4, 0.0, 0.6, 0.0)
        )
