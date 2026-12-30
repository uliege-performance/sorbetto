# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.annotation import (
    AnnotationCurveFixedClassPriors,
    AnnotationCurveFixedPredictionRates,
    AnnotationGeometric,
    AnnotationImportanceCompass,
    AnnotationIsovalueCurves,
    AnnotationMax,
    AnnotationMin,
    AnnotationSymbols,
    AnnotationText,
)
from sorbetto.flavor import (
    BestValueFlavor,
    EntityFlavor,
    RankingFlavor,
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
from sorbetto.parameterization import ParameterizationDefault
from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import Entity, RankingScore
from sorbetto.tile import NumericTile

PERFORMANCE = TwoClassClassificationPerformance(0.62, 0.06, 0.22, 0.10)
PRIOR_POS = 0.32
RATE_POS = 0.16

CONSTRAINTS = [
    ConstraintCanonical(),
    ConstraintRelativeImportanceSatisfyingUnsatisfying(1.0, 2.0),
    ConstraintImportanceAdaptedToClassPriors(PRIOR_POS),
    ConstraintImportanceAdaptedToPredictionRates(RATE_POS),
    ConstraintLinearHomogeneousOnImportance(1.0, -2.0, -3.0, 4.0),
]

ENTITY = Entity(PERFORMANCE, "A", color="red")
PERFORMANCES = FiniteSetOfTwoClassClassificationPerformances([PERFORMANCE])
FLAVORS = [
    ValueFlavor(PERFORMANCE),
    BestValueFlavor(PERFORMANCES),
    WorstValueFlavor(PERFORMANCES),
    SkillFlavor(PERFORMANCE),
    RankingFlavor(ENTITY, [ENTITY]),
    EntityFlavor(1, [ENTITY]),
]

ANNOTATIONS = [
    AnnotationCurveFixedClassPriors(PRIOR_POS),
    AnnotationCurveFixedPredictionRates(RATE_POS),
    AnnotationGeometric(Point(0.5, 0.5)),
    AnnotationImportanceCompass(),
    AnnotationIsovalueCurves(),
    AnnotationMax(),
    AnnotationMin(),
    AnnotationSymbols(),
    AnnotationText(Point(0.5, 0.5), "text"),
]


@pytest.mark.parametrize("constraint", CONSTRAINTS, ids=str)
@pytest.mark.parametrize(
    "obj", FLAVORS + ANNOTATIONS, ids=lambda obj: type(obj).__name__
)
def test_compatible_with_all_linear_constraints(obj, constraint):
    assert obj.isCompatibleWithConstraintOnImportances(constraint)


@pytest.mark.parametrize("constraint", CONSTRAINTS, ids=str)
def test_append_annotations(constraint):
    tile = NumericTile(
        ParameterizationDefault(),
        ValueFlavor(PERFORMANCE),
        resolution=11,
        base_constraint_on_importances=constraint,
    )
    for annotation in ANNOTATIONS:
        tile.appendAnnotation(annotation)
    assert list(tile.genAnnotations()) == ANNOTATIONS
    assert tile.isCompatibleWithConstraintOnImportances(constraint)
    assert tile.getGlobalConstraintOnImportances() == constraint


def test_text_at_ranking_score():
    # The text is accepted only when the importance satisfies the constraint of the Tile.
    sppv = AnnotationText(
        RankingScore.getStandardizedPositivePredictiveValue(PRIOR_POS)
    )
    ppv = AnnotationText(RankingScore.getPositivePredictiveValue())
    priors = ConstraintImportanceAdaptedToClassPriors(PRIOR_POS)
    rates = ConstraintImportanceAdaptedToPredictionRates(RATE_POS)
    assert sppv.isCompatibleWithConstraintOnImportances(priors)
    assert not sppv.isCompatibleWithConstraintOnImportances(rates)
    assert ppv.isCompatibleWithConstraintOnImportances(rates)
    assert not ppv.isCompatibleWithConstraintOnImportances(priors)


@pytest.mark.parametrize("constraint", CONSTRAINTS, ids=str)
def test_constraint_given_by_assumptions(constraint):
    point = Point(0.5, 0.5, None, constraint)
    for annotation in (AnnotationText(point, "text"), AnnotationGeometric(point)):
        assert annotation.getConstraintOnImportances() == constraint
