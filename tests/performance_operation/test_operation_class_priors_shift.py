# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.parameterization import ParameterizationDefault
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
)
from sorbetto.performance_operation import OperationClassPriorsShift, OperationFilter
from sorbetto.ranking import RankingScore

SRC, DST = 0.3, 0.8


def _toArray(performance: TwoClassClassificationPerformance) -> np.ndarray:
    return np.array(
        [performance.ptn, performance.pfp, performance.pfn, performance.ptp]
    )


def _getPerformances():
    distribution = (
        UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors(SRC)
    )
    return distribution.sampleOnRegularGrid(gridSize=6)


def test_values():
    operation = OperationClassPriorsShift(0.5, 0.2)
    result = operation(TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3))
    # The ratios are 0.8 / 0.5 = 1.6 and 0.2 / 0.5 = 0.4.
    assert np.allclose(_toArray(result), [0.64, 0.16, 0.08, 0.12])


def test_priors_and_rates():
    operation = OperationClassPriorsShift(SRC, DST)
    for performance in _getPerformances():
        result = operation(performance)
        assert math.isclose(result._prior_pos(), DST)
        assert math.isclose(result._tnr(), performance._tnr(), abs_tol=1e-12)
        assert math.isclose(result._tpr(), performance._tpr(), abs_tol=1e-12)


def test_inverse():
    operation = OperationClassPriorsShift(SRC, DST)
    inverse = OperationClassPriorsShift(DST, SRC)
    for performance in _getPerformances():
        result = inverse(operation(performance))
        assert np.allclose(_toArray(result), _toArray(performance))


def test_composition_with_ranking_scores():
    operation = OperationClassPriorsShift(SRC, DST)
    r_neg, r_pos = (1 - DST) / (1 - SRC), DST / SRC
    a, b = 0.2, 0.6

    # Property 1 of :cite:t:`Pierard2024TheTile-arxiv`.
    score = RankingScore(Importance(1 - a, 1 - b, b, a))
    importance = Importance((1 - a) * r_neg, (1 - b) * r_neg, b * r_pos, a * r_pos)
    composition = RankingScore(importance)
    for performance in _getPerformances():
        value = score(operation(performance))
        assert math.isclose(value, composition(performance), abs_tol=1e-12)

    # Lemma 5 of :cite:t:`Pierard2024TheTile-arxiv`.
    def f(x):
        return x * r_pos / ((1 - x) * r_neg + x * r_pos)

    point = ParameterizationDefault().locateRankingScore(composition)
    assert math.isclose(point.x, f(a))
    assert math.isclose(point.y, f(b))


def test_small_prior_is_stable():
    # The difference between the priors is tolerated, but amplified by the ratio.
    performance = TwoClassClassificationPerformance(0.5, 0.499, 0.0005, 0.0005)
    result = OperationClassPriorsShift(0.001 + 5e-9, 0.9)(performance)
    assert math.isclose(result._prior_pos(), 0.9, abs_tol=1e-5)


def test_invalid_arguments():
    for src in (0.0, 1.0, -0.1, 1.1, math.nan):
        with pytest.raises(ValueError):
            OperationClassPriorsShift(src, 0.5)
    for dst in (0.0, 1.0, -0.1, 1.1, math.nan):
        with pytest.raises(ValueError):
            OperationClassPriorsShift(0.5, dst)
    with pytest.raises(TypeError):
        OperationClassPriorsShift(0.5, 1)
    with pytest.raises(TypeError):
        OperationClassPriorsShift(0.5, 0.2, "my shift")  # type: ignore

    operation = OperationClassPriorsShift(0.5, 0.2)
    with pytest.raises(TypeError):
        operation((0.4, 0.1, 0.2, 0.3))  # type: ignore
    performance = TwoClassClassificationPerformance(0.4, 0.2, 0.1, 0.3, "my perf")
    with pytest.raises(ValueError, match="equal to 0.5, .*'my perf'.*equal to 0.4"):
        operation(performance)
    with pytest.raises(ValueError):
        # The class priors are very close to the expected ones, but a class never occurs.
        OperationClassPriorsShift(1e-9, 0.5)(
            TwoClassClassificationPerformance(0.4, 0.6, 0.0, 0.0)
        )


def test_strict_is_the_default():
    assert OperationClassPriorsShift(SRC, DST).strict is True
    assert OperationClassPriorsShift(SRC, DST, strict=False).strict is False


def test_not_strict_with_the_expected_priors():
    # In this case, there is no difference.
    strict = OperationClassPriorsShift(SRC, DST)
    not_strict = OperationClassPriorsShift(SRC, DST, strict=False)
    for performance in _getPerformances():
        assert strict(performance) == not_strict(performance)


def test_not_strict_with_other_priors():
    operation = OperationClassPriorsShift(0.5, 0.2, strict=False)
    result = operation(TwoClassClassificationPerformance(0.1, 0.1, 0.2, 0.6))
    # The ratios are 1.6 and 0.4, so the sum is 0.2 * 1.6 + 0.8 * 0.4 = 0.64.
    assert np.allclose(_toArray(result), [0.25, 0.25, 0.125, 0.375])
    # The prior of the positive class goes from 0.8 to 0.5, and not to 0.2.
    assert math.isclose(result._prior_pos(), 0.5)


def test_not_strict_composition_with_ranking_scores():
    # Property 1 of :cite:t:`Pierard2024TheTile-arxiv` remains valid for all performances.
    operation = OperationClassPriorsShift(SRC, DST, strict=False)
    r_neg, r_pos = (1 - DST) / (1 - SRC), DST / SRC
    score = RankingScore(Importance(0.8, 0.4, 0.6, 0.2))
    composition = RankingScore(
        Importance(0.8 * r_neg, 0.4 * r_neg, 0.6 * r_pos, 0.2 * r_pos)
    )
    distribution = UniformDistributionOfTwoClassClassificationPerformances()
    # There are also performances for which one of the class priors is zero.
    for performance in distribution.sampleOnRegularGrid(grid_size=6):
        value = score(operation(performance))
        assert math.isclose(value, composition(performance), abs_tol=1e-12)


@pytest.mark.parametrize("probabilities", [(0.4, 0.6, 0.0, 0.0), (0.0, 0.0, 0.4, 0.6)])
def test_not_strict_with_only_one_class(probabilities):
    # The class that does not occur before the operation does not occur after it.
    operation = OperationClassPriorsShift(SRC, DST, strict=False)
    result = operation(TwoClassClassificationPerformance(*probabilities))
    assert np.allclose(_toArray(result), probabilities)


def test_is_a_filtering():
    operation = OperationClassPriorsShift(0.5, 0.2)
    assert isinstance(operation, OperationFilter)
    assert operation.importance == Importance(1.6, 1.6, 0.4, 0.4)


def test_names():
    performance = TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3, "my perf")
    operation = OperationClassPriorsShift(0.5, 0.2)
    assert operation.name == "class priors shift"
    assert operation(performance).name == "my perf (shifted)"
    assert performance.name == "my perf"
    assert OperationClassPriorsShift(0.5, 0.2, name="my shift").name == "my shift"
