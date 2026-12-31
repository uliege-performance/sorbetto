# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy.stats.contingency import expected_freq

from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import (
    AbstractOperationOnTwoClassClassificationPerformances,
    OperationNoSkillCohen,
)


def _getGrid() -> FiniteSetOfTwoClassClassificationPerformances:
    # This grid includes performances with a zero prior or a zero prediction rate.
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    return distribution.sampleOnRegularGrid(grid_size=6)


def test_known_values():
    performance = TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4, name="A")
    result = OperationNoSkillCohen()(performance)
    # The priors are (0.3, 0.7) and the prediction rates are (0.4, 0.6).
    assert np.allclose(result.getMassFunction(), [0.12, 0.18, 0.28, 0.42])
    assert result.name == "A (no-skill Cohen)"
    assert performance.name == "A"


def test_properties():
    operation = OperationNoSkillCohen()
    assert isinstance(operation, AbstractOperationOnTwoClassClassificationPerformances)
    for performance in _getGrid():
        result = operation(performance)
        assert result.isNonInformative()
        assert np.isclose(result.pfn + result.ptp, performance.pfn + performance.ptp)
        assert np.isclose(result.pfp + result.ptp, performance.pfp + performance.ptp)
        assert operation(result).isClose(result)


def test_same_as_scipy():
    for performance in _getGrid():
        confusion_matrix = performance.getMassFunction().reshape(2, 2)
        result = OperationNoSkillCohen()(performance)
        expected = expected_freq(confusion_matrix).ravel()
        assert np.allclose(result.getMassFunction(), expected)


def test_cohen_kappa():
    # kappa = 2 (tp tn - fp fn) / ((tp + fp)(fp + tn) + (tp + fn)(fn + tn))
    tn, fp, fn, tp = 0.1, 0.2, 0.3, 0.4
    performance = TwoClassClassificationPerformance(tn, fp, fn, tp)
    chance = OperationNoSkillCohen()(performance)
    accuracy = tn + tp
    accuracy_chance = chance.ptn + chance.ptp
    kappa = (accuracy - accuracy_chance) / (1 - accuracy_chance)
    expected = 2 * (tp * tn - fp * fn)
    expected /= (tp + fp) * (fp + tn) + (tp + fn) * (fn + tn)
    assert np.isclose(kappa, expected)


def test_finite_set():
    performances = _getGrid()
    operation = OperationNoSkillCohen()
    result = operation(performances)
    assert isinstance(result, FiniteSetOfTwoClassClassificationPerformances)
    assert result.name == f"{performances.name} (no-skill Cohen)"
    assert list(result) == [operation(performance) for performance in performances]


def test_not_invertible():
    with pytest.raises(ValueError, match="not invertible"):
        OperationNoSkillCohen().getInverse()


def test_wrong_type():
    with pytest.raises(TypeError):
        OperationNoSkillCohen()(np.array([0.1, 0.2, 0.3, 0.4]))  # type: ignore


def test_name():
    assert OperationNoSkillCohen().name == "no-skill (Cohen)"
    assert OperationNoSkillCohen(name="my name").name == "my name"
