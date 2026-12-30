# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import (
    LinearOperationOnTwoClassClassificationPerformances,
    OperationClassesSwap,
    OperationGroundtruthAndPredictedClassesSwap,
    OperationGroundtruthClassChange,
    OperationPredictedClassChange,
)
from sorbetto.ranking import RankingScore

ALL_CLASSES = [
    OperationPredictedClassChange,
    OperationGroundtruthClassChange,
    OperationGroundtruthAndPredictedClassesSwap,
    OperationClassesSwap,
]

# The outcomes, in the order tn, fp, fn, tp, as pairs (ground-truth class, predicted class).
OUTCOMES = [(0, 0), (0, 1), (1, 0), (1, 1)]


@pytest.mark.parametrize(
    "operation_class, function",
    [
        (OperationPredictedClassChange, lambda y, y_hat: (y, 1 - y_hat)),
        (OperationGroundtruthClassChange, lambda y, y_hat: (1 - y, y_hat)),
        (OperationGroundtruthAndPredictedClassesSwap, lambda y, y_hat: (y_hat, y)),
        (OperationClassesSwap, lambda y, y_hat: (1 - y, 1 - y_hat)),
    ],
)
def test_definition(operation_class, function):
    before = [0.1, 0.2, 0.3, 0.4]
    expected = np.zeros(4)
    for outcome, probability in zip(OUTCOMES, before):
        expected[OUTCOMES.index(function(*outcome))] += probability
    result = operation_class()(TwoClassClassificationPerformance(*before))
    assert np.allclose(result.getMassFunction(), expected)


@pytest.mark.parametrize("operation_class", ALL_CLASSES)
def test_common_properties(operation_class):
    operation = operation_class()
    assert isinstance(operation, LinearOperationOnTwoClassClassificationPerformances)
    assert operation.name != "linear operation"
    assert operation_class(name="my name").name == "my name"
    assert operation_class.__name__ in str(operation)
    inverse = operation.getInverse()
    assert type(inverse) is operation_class
    assert np.array_equal(
        inverse.transition_matrix @ operation.transition_matrix, np.eye(4)
    )


@pytest.mark.parametrize(
    "operation_class, suffix",
    [
        (OperationPredictedClassChange, "predicted class changed"),
        (OperationGroundtruthClassChange, "ground-truth class changed"),
        (
            OperationGroundtruthAndPredictedClassesSwap,
            "ground-truth and predicted classes swapped",
        ),
        (OperationClassesSwap, "classes swapped"),
    ],
)
def test_names_of_results(operation_class, suffix):
    performance = TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4, name="A")
    performances = FiniteSetOfTwoClassClassificationPerformances([performance], "S")
    operation = operation_class()
    assert operation(performance).name == f"A ({suffix})"
    assert operation(performances).name == f"S ({suffix})"
    assert operation(performances)[0].name == f"A ({suffix})"


def test_composition():
    change_predicted = OperationPredictedClassChange().transition_matrix
    change_groundtruth = OperationGroundtruthClassChange().transition_matrix
    swap = OperationClassesSwap().transition_matrix
    assert np.array_equal(change_predicted @ change_groundtruth, swap)
    assert np.array_equal(change_groundtruth @ change_predicted, swap)


@pytest.mark.parametrize(
    "operation_class, indices, complement",
    [
        # I' takes the values of I at these indices, as written in the docstrings.
        (OperationPredictedClassChange, [1, 0, 3, 2], True),
        (OperationGroundtruthClassChange, [2, 3, 0, 1], True),
        (OperationGroundtruthAndPredictedClassesSwap, [0, 2, 1, 3], False),
        (OperationClassesSwap, [3, 2, 1, 0], False),
    ],
)
def test_ranking_scores(operation_class, indices, complement):
    importance = [0.2, 0.7, 0.3, 0.9]
    score = RankingScore(Importance(*importance))
    new_score = RankingScore(Importance(*[importance[i] for i in indices]))
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    for performance in distribution.sampleOnRegularGrid(grid_size=6):
        expected = new_score(performance)
        if complement:
            expected = 1.0 - expected
        assert np.isclose(score(operation_class()(performance)), expected)


@pytest.mark.parametrize(
    "operation_class, new_position, complement",
    [
        # Lemmas 1 to 4 of the paper about the Tile.
        (OperationPredictedClassChange, lambda a, b: (b, a), True),
        (OperationGroundtruthClassChange, lambda a, b: (1 - b, 1 - a), True),
        (OperationGroundtruthAndPredictedClassesSwap, lambda a, b: (a, 1 - b), False),
        (OperationClassesSwap, lambda a, b: (1 - a, 1 - b), False),
    ],
)
def test_lemmas_on_canonical_ranking_scores(operation_class, new_position, complement):
    def getCanonicalScore(a, b):
        return RankingScore(Importance(1 - a, 1 - b, b, a))

    performance = TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4)
    result = operation_class()(performance)
    for a, b in [(0.2, 0.7), (0.5, 0.1), (0.9, 0.6)]:
        expected = getCanonicalScore(*new_position(a, b))(performance)
        if complement:
            expected = 1.0 - expected
        assert np.isclose(getCanonicalScore(a, b)(result), expected)
