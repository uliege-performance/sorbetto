# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

"""
These tests check what is expected from all classes inheriting from
AbstractParameterization. New parameterizations should be added to the list below.
"""

import math
import random

import numpy as np
import pytest

from sorbetto.importance import (
    ConstraintCanonical,
    ConstraintImportanceAdaptedToClassPriors,
    ConstraintImportanceAdaptedToPredictionRates,
    ConstraintLinearHomogeneousOnImportance,
    Importance,
)
from sorbetto.parameterization import (
    AbstractParameterization,
    ParameterizationAdaptedToClassPriors,
    ParameterizationAdaptedToPredictionRates,
    ParameterizationDefault,
    ParameterizationFocused,
)
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    MaximumSkillScore,
    PerformanceOrderingInducedByScores,
)
from sorbetto.ranking import RankingScore, TransformedRankingScore

PARAMETERIZATIONS = [
    ParameterizationDefault(),
    ParameterizationFocused(Importance(1.0, 2.0, 5.0, 3.0)),
    ParameterizationAdaptedToClassPriors(0.3),
    ParameterizationAdaptedToPredictionRates(0.3),
]


@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
def test_canonical_ranking_score(parameterization: AbstractParameterization):
    rng = random.Random(0)
    min_1, max_1 = parameterization.getBoundsParameter1()
    min_2, max_2 = parameterization.getBoundsParameter2()
    for _ in range(1000):
        param1 = rng.uniform(min_1, max_1)
        param2 = rng.uniform(min_2, max_2)
        rankingScore = parameterization.getCanonicalRankingScore(param1, param2)
        assert isinstance(rankingScore, RankingScore)
        importance = rankingScore.importance
        itn = importance.itn
        ifp = importance.ifp
        ifn = importance.ifn
        itp = importance.itp
        assert itn >= 0
        assert ifp >= 0
        assert ifn >= 0
        assert itp >= 0
        assert math.isclose(itn + itp, 1)
        assert math.isclose(ifp + ifn, 1)
        assert math.isclose(param1, parameterization.getValueParameter1(rankingScore))
        assert math.isclose(param2, parameterization.getValueParameter2(rankingScore))


@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
@pytest.mark.parametrize(
    "constraint",
    [None, ConstraintFixedClassPriors(0.3), ConstraintFixedPredictionRates(0.3)],
    ids=str,
)
def test_assumptions_of_located_points(parameterization, constraint):
    # The constraint of the score is an assumption of the point, not its name.
    score = RankingScore(Importance(1.0, 2.0, 5.0, 3.0), constraint=constraint)
    expected = () if constraint is None else (constraint,)
    for point in (
        parameterization.locateRankingScore(score),
        parameterization.locateOrdering(PerformanceOrderingInducedByScores(score)),
    ):
        assert point.assumptions == expected
        assert point.name == "unnamed geometric object"
        assert point.x == parameterization.getValueParameter1(score)
        assert point.y == parameterization.getValueParameter2(score)


@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
def test_location_of_orderings_induced_by_transformed_scores(parameterization):
    for score in (
        TransformedRankingScore.getCohenKappa(priorPos=0.3),
        TransformedRankingScore.getMarkedness(0.4),
        # Undefined for R_I = 1.
        TransformedRankingScore.getPositiveLikelihoodRatio(0.3),
    ):
        ordering = PerformanceOrderingInducedByScores(score)
        point = parameterization.locateOrdering(ordering)
        expected = parameterization.locateRankingScore(score.rankingScore)
        assert (point.x, point.y) == (expected.x, expected.y)
        assert point.assumptions == (score.constraint,)


def test_orderings_that_cannot_be_located():
    tnr = RankingScore.getTrueNegativeRate()
    tpr = RankingScore.getTruePositiveRate()
    for parameterization in PARAMETERIZATIONS:
        for scores in ([tnr, tpr], TransformedRankingScore.getFalsePositiveRate()):
            ordering = PerformanceOrderingInducedByScores(scores)
            with pytest.raises(ValueError):
                parameterization.locateOrdering(ordering)
        # This score is not a transformed ranking score.
        ordering = PerformanceOrderingInducedByScores(MaximumSkillScore())
        with pytest.raises(TypeError):
            parameterization.locateOrdering(ordering)


def _getGrid(parameterization):
    # The grid includes the borders.
    return np.meshgrid(
        np.linspace(*parameterization.getBoundsParameter1(), 6),
        np.linspace(*parameterization.getBoundsParameter2(), 5),
    )


@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
@pytest.mark.parametrize(
    "constraint",
    [
        ConstraintCanonical(),
        ConstraintImportanceAdaptedToClassPriors(0.2),
        ConstraintImportanceAdaptedToPredictionRates(0.2),
        # The same constraint, with the two possible signs.
        ConstraintLinearHomogeneousOnImportance(1.0, -2.0, -3.0, 4.0),
        ConstraintLinearHomogeneousOnImportance(-1.0, 2.0, 3.0, -4.0),
    ],
    ids=str,
)
def test_importance_with_constraint(parameterization, constraint):
    mat_1, mat_2 = _getGrid(parameterization)
    importances = parameterization.getImportanceVectorized(mat_1, mat_2, constraint)
    assert importances.shape == (5, 6, 4)
    assert np.all(importances >= 0.0)
    assert np.allclose(np.sum(importances, axis=-1), 2.0)

    for i, j in np.ndindex(mat_1.shape):
        param1, param2 = float(mat_1[i, j]), float(mat_2[i, j])
        importance = parameterization.getImportance(param1, param2, constraint)
        values = [importance.itn, importance.ifp, importance.ifn, importance.itp]
        assert np.allclose(values, importances[i, j])
        assert constraint(importance)

        # The performance ordering is the one located there.
        score = RankingScore(importance)
        assert math.isclose(
            parameterization.getValueParameter1(score), param1, abs_tol=1e-9
        )
        assert math.isclose(
            parameterization.getValueParameter2(score), param2, abs_tol=1e-9
        )

        # Up to the scale, this is what the constraint gives for the canonical importance.
        expected = constraint.samePerformanceOrdering(
            parameterization.getImportance(param1, param2, ConstraintCanonical())
        )
        expected = [expected.itn, expected.ifp, expected.ifn, expected.itp]
        assert np.allclose(values, 2.0 * np.array(expected))


@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
def test_importance_with_canonical_constraint(parameterization):
    mat_1, mat_2 = _getGrid(parameterization)
    importances = parameterization.getImportanceVectorized(
        mat_1, mat_2, ConstraintCanonical()
    )
    itn, ifp, ifn, itp = np.moveaxis(importances, -1, 0)
    assert np.allclose(itn + itp, 1.0)
    assert np.allclose(ifp + ifn, 1.0)


def test_canonical_importance_for_the_default_parameterization():
    # For given (a, b), the canonical importance is (1-a, 1-b, b, a).
    parameterization = ParameterizationDefault()
    a, b = _getGrid(parameterization)
    assert np.allclose(
        parameterization.getImportanceVectorized(a, b, ConstraintCanonical()),
        np.stack([1.0 - a, 1.0 - b, b, a], axis=-1),
    )


def test_importance_with_invalid_constraint():
    # When a prior is zero, the constraint is not valid.
    constraint = ConstraintImportanceAdaptedToClassPriors(0.0)
    with pytest.raises(RuntimeError):
        ParameterizationDefault().getImportance(0.5, 0.5, constraint)


@pytest.mark.parametrize("priorPos", [0.2, 0.5, 0.9])
def test_importance_adapted_to_class_priors(priorPos):
    # At the upper-left and lower-right corners, NPV and PPV become SNPV and SPPV.
    constraint = ConstraintImportanceAdaptedToClassPriors(priorPos)
    parameterization = ParameterizationDefault()
    for a, b, score in (
        (0.0, 0.0, RankingScore.getTrueNegativeRate()),
        (1.0, 1.0, RankingScore.getTruePositiveRate()),
        (0.0, 1.0, RankingScore.getStandardizedNegativePredictiveValue(priorPos)),
        (1.0, 0.0, RankingScore.getStandardizedPositivePredictiveValue(priorPos)),
    ):
        i = parameterization.getImportance(a, b, constraint)
        j = score.importance
        values = np.array([i.itn, i.ifp, i.ifn, i.itp])
        expected = np.array([j.itn, j.ifp, j.ifn, j.itp])
        assert np.allclose(values / np.sum(values), expected / np.sum(expected))


def test_importance_vectorized_is_abstract():
    assert "getImportanceVectorized" in AbstractParameterization.__abstractmethods__
