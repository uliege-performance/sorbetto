# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
import subprocess
import sys

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
)
from sorbetto.performance_operation import OperationFilter
from sorbetto.ranking import RankingScore


def _toArray(performance: TwoClassClassificationPerformance) -> np.ndarray:
    return np.array(
        [performance.ptn, performance.pfp, performance.pfn, performance.ptp]
    )


def test_values():
    operation = OperationFilter(Importance(1.0, 2.0, 0.0, 4.0))
    result = operation(TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3))
    # The expected importance is 0.4 * 1 + 0.1 * 2 + 0.2 * 0 + 0.3 * 4 = 1.8.
    assert np.allclose(_toArray(result), [0.4 / 1.8, 0.2 / 1.8, 0.0, 1.2 / 1.8])


def test_uniform_importance_changes_nothing():
    operation = OperationFilter(Importance(3.0, 3.0, 3.0, 3.0))
    performance = TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3)
    assert np.allclose(_toArray(operation(performance)), _toArray(performance))


@pytest.mark.parametrize(
    "importance",
    [
        Importance(0.2, 0.7, 0.3, 0.8),
        Importance(1, 2, 3, 4),
        Importance(0, 0, 1, 1),
        Importance(1, 0, 1, 0),
    ],
)
def test_decomposition_of_ranking_scores(importance: Importance):
    # Property 1 of :cite:t:`Pierard2025Foundations`, including the equality of the domains.
    operation = OperationFilter(importance)
    ranking_score = RankingScore(importance)
    accuracy = RankingScore.getAccuracy()
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    for performance in distribution.sampleOnRegularGrid(grid_size=6):
        value = ranking_score(performance)
        if math.isnan(value):
            with pytest.raises(ValueError):
                operation(performance)
        else:
            assert math.isclose(accuracy(operation(performance)), value, abs_tol=1e-12)


def test_random_experiment():
    # Simulates the random experiment described in the documentation of the class.
    p = np.array([0.4, 0.1, 0.2, 0.3])
    i = np.array([1.0, 2.0, 0.5, 4.0])
    rng = np.random.default_rng(0)
    outcomes = rng.choice(4, size=1_000_000, p=p)
    # Each run of the experiment is either kept or followed by a restart.
    kept = outcomes[rng.random(outcomes.size) < i[outcomes] / i.sum()]
    frequencies = np.bincount(kept, minlength=4) / kept.size

    operation = OperationFilter(Importance(*i.tolist()))
    result = operation(TwoClassClassificationPerformance(*p.tolist()))
    assert np.allclose(_toArray(result), frequencies, atol=5e-3)


def test_invalid_arguments():
    with pytest.raises(TypeError):
        OperationFilter((1.0, 1.0, 1.0, 1.0))  # type: ignore
    with pytest.raises(TypeError):
        OperationFilter(Importance(1, 1, 1, 1))((0.4, 0.1, 0.2, 0.3))  # type: ignore


@pytest.mark.parametrize(
    "module_name",
    [
        "sorbetto.performance",
        "sorbetto.performance_operation",
        "sorbetto.importance",
        "sorbetto.ranking",
    ],
)
def test_no_import_cycle(module_name: str):
    # A cycle can remain hidden, depending on what is imported first. So, a new
    # interpreter is needed.
    code = (
        f"import {module_name}\n"
        "from sorbetto.importance import Importance\n"
        "from sorbetto.performance_operation import OperationFilter\n"
        "OperationFilter(Importance(1, 1, 1, 1))\n"
        "from sorbetto.performance_operation import OperationClassPriorsShift\n"
        "OperationClassPriorsShift(0.5, 0.2)\n"
        "from sorbetto.performance_operation import OperationPredictionRatesShift\n"
        "OperationPredictionRatesShift(0.5, 0.2)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
