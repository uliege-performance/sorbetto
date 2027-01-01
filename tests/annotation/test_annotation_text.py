# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import matplotlib.pyplot as plt
import pytest

from sorbetto.annotation import AnnotationText
from sorbetto.flavor import ValueFlavor
from sorbetto.importance import Importance
from sorbetto.math import LinearTransformation
from sorbetto.parameterization import (
    ParameterizationAdaptedToClassPriors,
    ParameterizationDefault,
)
from sorbetto.performance import (
    PerformanceOrderingInducedByScores,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore, SkillScore, TransformedRankingScore
from sorbetto.tile import Tile, ValueTile

PRIOR_POS = 0.3


def _getTile(priorPos: float = PRIOR_POS, parameterization=None) -> ValueTile:
    performance = TwoClassClassificationPerformance.getNonInformative(
        priorPos=priorPos, ratePos=0.4
    )
    if parameterization is None:
        parameterization = ParameterizationDefault()
    return ValueTile(parameterization, ValueFlavor(performance), resolution=11)


INCREASING = [
    TransformedRankingScore.getBennettS(),
    TransformedRankingScore.getYoudenJ(PRIOR_POS),
    TransformedRankingScore.getCohenKappa(priorPos=PRIOR_POS),
    # Undefined for R_I = 1.
    TransformedRankingScore.getPositiveLikelihoodRatio(PRIOR_POS),
    SkillScore.getAlpha(PRIOR_POS),
    SkillScore.getBeta(PRIOR_POS),
    # The importance is not canonical.
    SkillScore.getVarkappa(PRIOR_POS),
    SkillScore.getPhi(PRIOR_POS),
]


@pytest.mark.parametrize("score", INCREASING, ids=lambda score: score.name)
@pytest.mark.parametrize(
    "parameterization",
    [ParameterizationDefault(), ParameterizationAdaptedToClassPriors(PRIOR_POS)],
    ids=["default", "adapted"],
)
def test_increasing_transformation(score, parameterization):
    tile = _getTile(parameterization=parameterization)
    annotation = AnnotationText(score)
    tile.appendAnnotation(annotation)
    assert list(tile.genAnnotations()) == [annotation]
    assert annotation.getLabel() == score.shortLabel

    point = annotation.getLocationAsPoint(tile)
    expected = AnnotationText(score.rankingScore.importance).getLocationAsPoint(tile)
    assert math.isclose(point.x, expected.x)
    assert math.isclose(point.y, expected.y)

    fig, ax = tile.draw()
    assert score.shortLabel in [text.get_text() for text in ax.texts]
    plt.close(fig)


def test_location_of_varkappa():
    # a = pi_-^2 / ( pi_-^2 + pi_+^2 ) and b = 1/2
    annotation = AnnotationText(SkillScore.getVarkappa(PRIOR_POS), "my label")
    point = annotation.getLocationAsPoint(Tile(ParameterizationDefault()))
    assert math.isclose(point.x, 0.49 / 0.58)
    assert math.isclose(point.y, 0.5)
    assert annotation.getLabel() == "my label"


@pytest.mark.parametrize(
    "score",
    [
        TransformedRankingScore.getFalsePositiveRate(),
        TransformedRankingScore(
            RankingScore.getAccuracy(), LinearTransformation(0.0, 1.0)
        ),
        # The skill score is constant when the reference value is 1.
        SkillScore(Importance(itn=1.0, ifp=1.0, ifn=1.0, itp=1.0), 1.0),
    ],
    ids=["decreasing", "constant", "degenerate skill score"],
)
def test_not_increasing_transformation(score):
    with pytest.raises(ValueError):
        AnnotationText(score)
    with pytest.raises(ValueError):
        AnnotationText(PerformanceOrderingInducedByScores(score))


@pytest.mark.parametrize(
    "score", [RankingScore.getAccuracy(), *INCREASING], ids=lambda score: score.name
)
def test_ordering_induced_by_a_single_score(score):
    annotation = AnnotationText(PerformanceOrderingInducedByScores(score))
    expected = AnnotationText(score)
    assert annotation.getLabel() == "≲[" + score.shortLabel + "]"

    tile = _getTile()
    tile.appendAnnotation(annotation)
    assert list(tile.genAnnotations()) == [annotation]
    point = annotation.getLocationAsPoint(tile)
    expected_point = expected.getLocationAsPoint(tile)
    assert (point.x, point.y) == (expected_point.x, expected_point.y)

    constraint = annotation.getConstraintOnClassPriors()
    assert constraint == expected.getConstraintOnClassPriors()
    constraint = annotation.getConstraintOnPredictionRates()
    assert constraint == expected.getConstraintOnPredictionRates()


def test_ordering_induced_by_several_scores():
    ordering = PerformanceOrderingInducedByScores(
        [RankingScore.getTrueNegativeRate(), RankingScore.getTruePositiveRate()]
    )
    with pytest.raises(ValueError, match="by 2 scores"):
        AnnotationText(ordering)
    with pytest.raises(ValueError, match="by 2 scores"):
        AnnotationText(ordering, "my label")


def test_constraints():
    annotation = AnnotationText(TransformedRankingScore.getYoudenJ(PRIOR_POS))
    assert annotation.getConstraintOnClassPriors().getPriorPos() == PRIOR_POS
    assert annotation.getConstraintOnPredictionRates() is None
    assert annotation.getConstraintOnImportances() is None
    # The class priors are not those of the Tile: the annotation is not added.
    tile = _getTile(priorPos=0.5)
    tile.appendAnnotation(annotation)
    assert list(tile.genAnnotations()) == []

    annotation = AnnotationText(TransformedRankingScore.getMarkedness(0.4))
    assert annotation.getConstraintOnClassPriors() is None
    assert annotation.getConstraintOnPredictionRates().getRatePos() == 0.4


def test_merge_with_ranking_score():
    # Bennett's S and the accuracy are at the same place.
    tile = _getTile()
    tile.appendAnnotation(AnnotationText(RankingScore.getAccuracy(), "A"))
    tile.appendAnnotation(AnnotationText(TransformedRankingScore.getBennettS(), "S"))
    fig, ax = tile.draw()
    assert "A,\nS" in [text.get_text() for text in ax.texts]
    plt.close(fig)
