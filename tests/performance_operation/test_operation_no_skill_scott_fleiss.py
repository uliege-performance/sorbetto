# Copyright (c) 2026-2027, Sébastien Piérard et al.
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
    OperationNoSkillCohen,
    OperationNoSkillScottFleiss,
)


def _getGrid() -> FiniteSetOfTwoClassClassificationPerformances:
    # This grid includes performances with a zero prior or a zero prediction rate.
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    return distribution.sampleOnRegularGrid(grid_size=6)


def test_known_values():
    performance = TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4, name="A")
    result = OperationNoSkillScottFleiss()(performance)
    # The means of the priors, (0.3, 0.7), and prediction rates, (0.4, 0.6).
    q_neg, q_pos = 0.35, 0.65
    expected = [q_neg * q_neg, q_neg * q_pos, q_pos * q_neg, q_pos * q_pos]
    assert np.allclose(result.getMassFunction(), expected)
    assert result.name == "A (no-skill Scott-Fleiss)"
    assert performance.name == "A"


def test_properties():
    operation = OperationNoSkillScottFleiss()
    assert isinstance(operation, AbstractOperationOnTwoClassClassificationPerformances)
    for performance in _getGrid():
        result = operation(performance)
        assert result.isNonInformative()
        prior_pos = performance.pfn + performance.ptp
        rate_pos = performance.pfp + performance.ptp
        assert np.isclose(result.pfn + result.ptp, (prior_pos + rate_pos) / 2)
        assert np.isclose(result.pfp + result.ptp, (prior_pos + rate_pos) / 2)
        same_as_cohen = result.isClose(OperationNoSkillCohen()(performance))
        assert same_as_cohen == np.isclose(prior_pos, rate_pos)
        assert operation(result).isClose(result)


def test_scott_pi():
    tn, fp, fn, tp = 0.1, 0.2, 0.3, 0.4
    performance = TwoClassClassificationPerformance(tn, fp, fn, tp)
    chance = OperationNoSkillScottFleiss()(performance)
    accuracy = tn + tp
    accuracy_chance = chance.ptn + chance.ptp
    pi = (accuracy - accuracy_chance) / (1 - accuracy_chance)
    # Closed form, obtained from tn + fp + fn + tp = 1.
    expected = 4 * tp * tn - (fp + fn) ** 2
    expected /= (2 * tp + fp + fn) * (2 * tn + fp + fn)
    assert np.isclose(pi, expected)


def test_finite_set():
    performances = _getGrid()
    operation = OperationNoSkillScottFleiss()
    result = operation(performances)
    assert isinstance(result, FiniteSetOfTwoClassClassificationPerformances)
    assert result.name == f"{performances.name} (no-skill Scott-Fleiss)"
    assert list(result) == [operation(performance) for performance in performances]


def test_not_invertible():
    with pytest.raises(ValueError, match="not invertible"):
        OperationNoSkillScottFleiss().getInverse()


def test_wrong_type():
    with pytest.raises(TypeError):
        OperationNoSkillScottFleiss()(np.array([0.1, 0.2, 0.3, 0.4]))  # type: ignore


def test_name():
    assert OperationNoSkillScottFleiss().name == "no-skill (Scott and Fleiss)"
    assert OperationNoSkillScottFleiss(name="my name").name == "my name"
