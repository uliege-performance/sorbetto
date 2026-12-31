# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

"""
These tests check that the values shown by the Tiles are those of the ranking scores that
satisfy the constraint on importances of the Tile.
"""

import math

import numpy as np
import pytest

from sorbetto.annotation import AnnotationGeometric, AnnotationText
from sorbetto.flavor import (
    BestValueFlavor,
    CorrelationFlavor,
    SkillFlavor,
    ValueFlavor,
    WorstValueFlavor,
)
from sorbetto.geometry import Point
from sorbetto.importance import (
    ConstraintCanonical,
    ConstraintImportanceAdaptedToClassPriors,
    ConstraintImportanceAdaptedToPredictionRates,
    ConstraintLinearHomogeneousOnImportance,
    ConstraintRelativeImportanceSatisfyingUnsatisfying,
)
from sorbetto.parameterization import (
    ParameterizationAdaptedToClassPriors,
    ParameterizationAdaptedToPredictionRates,
    ParameterizationDefault,
)
from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore
from sorbetto.tile import (
    BestValueTile,
    CorrelationTile,
    NumericTile,
    SkillTile,
    Tile,
    ValueTile,
    WorstValueTile,
)

PERFORMANCE = TwoClassClassificationPerformance(0.62, 0.06, 0.22, 0.10)
PRIOR_POS = 0.32
RATE_POS = 0.16
PRIORS = ConstraintImportanceAdaptedToClassPriors(PRIOR_POS)
RATES = ConstraintImportanceAdaptedToPredictionRates(RATE_POS)

CONSTRAINTS = [
    ConstraintCanonical(),
    PRIORS,
    # The priors can be different from those of the performance.
    ConstraintImportanceAdaptedToClassPriors(0.7),
    RATES,
    ConstraintRelativeImportanceSatisfyingUnsatisfying(1.0, 2.0),
    ConstraintLinearHomogeneousOnImportance(1.0, -2.0, -3.0, 4.0),
]
PARAMETERIZATIONS = [
    ParameterizationDefault(),
    ParameterizationAdaptedToClassPriors(PRIOR_POS),
    ParameterizationAdaptedToPredictionRates(0.4),
]
OTHER_PERFORMANCES = FiniteSetOfTwoClassClassificationPerformances(
    [
        PERFORMANCE,
        TwoClassClassificationPerformance(0.3, 0.2, 0.1, 0.4),
        TwoClassClassificationPerformance(0.1, 0.5, 0.1, 0.3),
    ]
)


def _getValueTile(constraint, performance=PERFORMANCE, parameterization=None, **kwargs):
    return ValueTile(
        parameterization or ParameterizationDefault(),
        ValueFlavor(performance),
        base_constraint_on_importances=constraint,
        **kwargs,
    )


@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
@pytest.mark.parametrize("constraint", CONSTRAINTS, ids=str)
def test_values(parameterization, constraint):
    tile = _getValueTile(constraint, parameterization=parameterization, resolution=7)
    assert np.allclose(tile.importances @ np.array(constraint.components), 0.0)
    for i, j in np.ndindex(tile.mat_value.shape):
        # The score is located there, and it is computed without the parameterization.
        x, y = float(tile._vec_x[j]), float(tile._vec_y[i])
        score = parameterization.getCanonicalRankingScore(x, y)
        score = RankingScore(constraint.samePerformanceOrdering(score.importance))
        assert math.isclose(tile.mat_value[i, j], score(PERFORMANCE))


@pytest.mark.parametrize(
    "constraint, score, x, y",
    [
        (c, s, x, y)
        for c, scores in (
            (
                None,
                (
                    RankingScore.getTrueNegativeRate(),
                    RankingScore.getPositivePredictiveValue(),
                    RankingScore.getNegativePredictiveValue(),
                    RankingScore.getTruePositiveRate(),
                    RankingScore.getAccuracy(),
                ),
            ),
            (
                PRIORS,
                (
                    RankingScore.getTrueNegativeRate(),
                    RankingScore.getStandardizedPositivePredictiveValue(PRIOR_POS),
                    RankingScore.getStandardizedNegativePredictiveValue(PRIOR_POS),
                    RankingScore.getTruePositiveRate(),
                    RankingScore.getAccuracy(),
                ),
            ),
        )
        for s, (x, y) in zip(
            scores, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5))
        )
    ],
)
def test_known_scores(constraint, score, x, y):
    tile = _getValueTile(constraint)
    value = tile(np.array([x]), np.array([y]))[0]
    assert math.isclose(value, score(PERFORMANCE))


@pytest.mark.parametrize("constraint", CONSTRAINTS, ids=str)
@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
def test_extrema(constraint, parameterization):
    # The values on a grid that includes the borders are compared with the extrema.
    x, y = np.meshgrid(np.linspace(0.0, 1.0, 41), np.linspace(0.0, 1.0, 41))
    n = 4
    for tn in range(n + 1):
        for fp in range(n + 1 - tn):
            for fn in range(n + 1 - tn - fp):
                tp = n - tn - fp - fn
                performance = TwoClassClassificationPerformance(
                    tn / n, fp / n, fn / n, tp / n
                )
                tile = _getValueTile(constraint, performance, parameterization)
                values = tile(x, y)
                assert math.isclose(tile.minimize()[2], np.nanmin(values), abs_tol=1e-9)
                assert math.isclose(tile.maximize()[2], np.nanmax(values), abs_tol=1e-9)


@pytest.mark.parametrize("constraint", CONSTRAINTS, ids=str)
def test_extrema_for_several_performances(constraint):
    x, y = np.meshgrid(np.linspace(0.0, 1.0, 41), np.linspace(0.0, 1.0, 41))
    best = BestValueTile(
        ParameterizationDefault(),
        BestValueFlavor(OTHER_PERFORMANCES),
        base_constraint_on_importances=constraint,
    )
    worst = WorstValueTile(
        ParameterizationDefault(),
        WorstValueFlavor(OTHER_PERFORMANCES),
        base_constraint_on_importances=constraint,
    )
    assert math.isclose(best.maximize()[2], np.nanmax(best(x, y)))
    assert math.isclose(worst.minimize()[2], np.nanmin(worst(x, y)))


def test_numerical_optimization():
    # NumericTile looks for the extrema numerically.
    tile = NumericTile(
        ParameterizationDefault(),
        ValueFlavor(PERFORMANCE),
        base_constraint_on_importances=PRIORS,
    )
    expected = _getValueTile(PRIORS)
    assert math.isclose(tile.minimize()[2], expected.minimize()[2], abs_tol=1e-6)
    assert math.isclose(tile.maximize()[2], expected.maximize()[2], abs_tol=1e-6)


def test_default_constraint():
    assert _getValueTile(None).getGlobalConstraintOnImportances() == (
        ConstraintCanonical()
    )
    # The skill depends only on the performance ordering: there is no constraint.
    tile = SkillTile(ParameterizationDefault(), SkillFlavor(PERFORMANCE))
    assert tile.getGlobalConstraintOnImportances() is None


def test_vut_and_lines_only_for_canonical_scores():
    for constraint in (
        None,
        ConstraintLinearHomogeneousOnImportance(2.0, -2.0, -2.0, 2.0),
    ):
        tile = _getValueTile(constraint)
        assert math.isclose(tile.getVUT(), _getValueTile(None).getVUT())
        tile.getLineForValue(0.5)
        tile.getPencil()
    tile = _getValueTile(PRIORS)
    with pytest.raises(NotImplementedError):
        tile.getVUT()
    with pytest.raises(NotImplementedError):
        tile.getLineForValue(0.5)
    with pytest.raises(NotImplementedError):
        tile.getPencil()


@pytest.mark.parametrize("constraint", CONSTRAINTS[1:], ids=str)
def test_explanation(constraint):
    n = 4
    for tn in range(n + 1):
        for fp in range(n + 1 - tn):
            for fn in range(n + 1 - tn - fp):
                tp = n - tn - fp - fn
                performance = TwoClassClassificationPerformance(
                    tn / n, fp / n, fn / n, tp / n
                )
                tile = _getValueTile(constraint, performance, resolution=5)
                explanation = tile.getExplanation()
                values = tile.mat_value
                differences_x = values[:, 1:] - values[:, :-1]
                differences_y = values[1:, :] - values[:-1, :]
                assert ("is constant" in explanation) == np.allclose(
                    values, values[0, 0]
                )
                for text, is_true in (
                    ("towards the right", np.all(differences_x > 1e-9)),
                    ("towards the left", np.all(differences_x < -1e-9)),
                    ("towards the top", np.all(differences_y > 1e-9)),
                    ("towards the bottom", np.all(differences_y < -1e-9)),
                ):
                    assert (text in explanation) == is_true


def test_correlation_tile():
    # The linear correlation depends on the constraint.
    flavor = CorrelationFlavor(
        OTHER_PERFORMANCES, RankingScore.getTrueNegativeRate(), "pearson_r"
    )
    tiles = [
        CorrelationTile(
            ParameterizationDefault(),
            flavor,
            resolution=5,
            base_constraint_on_importances=constraint,
        )
        for constraint in (None, ConstraintCanonical(), PRIORS)
    ]
    assert np.allclose(tiles[0].mat_value, tiles[1].mat_value)
    assert not np.allclose(tiles[0].mat_value, tiles[2].mat_value)
    # The values found are those of the flavor for this constraint.
    x, y, value = tiles[2].minimize(1e-3)
    importance = tiles[2].parameterization.getImportance(float(x), float(y), PRIORS)
    assert math.isclose(value, flavor(importance))


def test_several_texts_at_adapted_scores():
    tile = _getValueTile(PRIORS, resolution=11)
    texts = [
        AnnotationText(score)
        for score in (
            RankingScore.getTrueNegativeRate(),
            RankingScore.getStandardizedPositivePredictiveValue(PRIOR_POS),
            RankingScore.getStandardizedNegativePredictiveValue(PRIOR_POS),
            RankingScore.getTruePositiveRate(),
        )
    ]
    for text in texts:
        tile.appendAnnotation(text)
    # The value of PPV is not the one shown on this Tile.
    tile.appendAnnotation(AnnotationText(RankingScore.getPositivePredictiveValue()))
    assert list(tile.genAnnotations()) == texts
    assert tile.getGlobalConstraintOnImportances() == PRIORS


@pytest.mark.parametrize("make", [AnnotationText, AnnotationGeometric])
def test_objects_computed_for_another_constraint_are_rejected(make):
    same = make(Point(0.5, 0.5, None, PRIORS), "text")
    other = make(Point(0.5, 0.5, None, RATES), "text")
    tile = _getValueTile(PRIORS, resolution=11)
    tile.appendAnnotation(same)
    tile.appendAnnotation(other)
    assert list(tile.genAnnotations()) == [same]


def test_wrong_constraints():
    with pytest.raises(TypeError):
        Tile(ParameterizationDefault(), base_constraint_on_importances="canonical")
    with pytest.raises(ValueError):
        # When a prior is zero, the constraint is not valid.
        Tile(
            ParameterizationDefault(),
            base_constraint_on_importances=ConstraintImportanceAdaptedToClassPriors(
                0.0
            ),
        )
