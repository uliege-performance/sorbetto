# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sorbetto.annotation import AnnotationIsovalueCurves, AnnotationText
from sorbetto.flavor import SkillFlavor, ValueFlavor
from sorbetto.importance import ConstraintCanonical, Importance
from sorbetto.parameterization import (
    ParameterizationAdaptedToClassPriors,
    ParameterizationDefault,
)
from sorbetto.performance import (
    ConstraintFixedPredictionRates,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore, SkillScore
from sorbetto.tile import SkillTile

# The toy example of Pierard2026Skill-arxiv.
PERFORMANCE = TwoClassClassificationPerformance(0.62, 0.06, 0.22, 0.10)
PRIOR_POS = 0.32


@pytest.mark.parametrize(
    "parameterization",
    [ParameterizationDefault(), ParameterizationAdaptedToClassPriors(PRIOR_POS)],
    ids=["default", "adapted"],
)
def test_draw(parameterization):
    flavor = SkillFlavor(PERFORMANCE)
    tile = SkillTile(parameterization, flavor, resolution=51)
    assert tile.name == "Skill Tile"
    assert tile.flavor is flavor
    assert tile.performance is PERFORMANCE
    assert tile.mat_value.shape == (51, 51)

    annotations = [
        AnnotationIsovalueCurves(),
        AnnotationText(SkillScore.getAlpha(PRIOR_POS)),
        AnnotationText(SkillScore.getVarkappa(PRIOR_POS)),
    ]
    for annotation in annotations:
        tile.appendAnnotation(annotation)
    assert list(tile.genAnnotations()) == annotations
    fig, ax = tile.draw(print_traceback_on_annotation_exception=True)
    assert "$\\varkappa$" in [text.get_text() for text in ax.texts]
    plt.close(fig)


def test_value_at_center():
    # The center of the default parameterization is for the skill score alpha.
    tile = SkillTile(ParameterizationDefault(), SkillFlavor(PERFORMANCE), resolution=11)
    expected = SkillScore.getAlpha(PRIOR_POS)(PERFORMANCE)
    assert math.isclose(tile.mat_value[5, 5], expected)


def test_importance_not_canonical():
    tile = SkillTile(ParameterizationDefault(), SkillFlavor(PERFORMANCE), resolution=11)
    annotation = AnnotationText(RankingScore(Importance(1.0, 2.0, 2.0, 1.0)))
    tile.appendAnnotation(annotation)
    assert list(tile.genAnnotations()) == [annotation]


def test_wrong_flavor():
    with pytest.raises(AssertionError):
        SkillTile(ParameterizationDefault(), ValueFlavor(PERFORMANCE))


def _getExplanation(*probabilities: float, reference=None, **kwargs) -> str:
    performance = TwoClassClassificationPerformance(*probabilities)
    flavor = SkillFlavor(performance, reference)
    parameterization = kwargs.get("parameterization", ParameterizationDefault())
    return SkillTile(parameterization, flavor, resolution=101).getExplanation()


def test_explanation_toy_example():
    explanation = _getExplanation(0.62, 0.06, 0.22, 0.10)
    assert "above the non-informative ones" in explanation
    # 2 SPPV - 1, with SPPV = TPR / ( TPR + FPR )
    tpr, fpr = 0.10 / 0.32, 0.06 / 0.68
    highest = 2.0 * tpr / (tpr + fpr) - 1.0
    assert f"The highest skill is {highest:.3f}, when only the false pos" in explanation
    assert "lower-right corner" in explanation
    assert "The lowest skill is -1.000" in explanation
    for symbol, getter in (
        ("α", SkillScore.getAlpha),
        ("β", SkillScore.getBeta),
        ("ϰ", SkillScore.getVarkappa),
        ("φ", SkillScore.getPhi),
    ):
        value = getter(PRIOR_POS)(PERFORMANCE)
        assert f"{symbol} = {value:.3f}" in explanation


def test_explanation_upper_left_corner():
    # The two classes are swapped, with respect to the toy example.
    explanation = _getExplanation(0.10, 0.22, 0.06, 0.62)
    assert "when only the true negatives and the false negatives" in explanation
    assert "upper-left corner" in explanation


def test_statements_of_explanation_on_all_performances():
    # What the explanation says is compared with the values on the Tile, for all performances
    # on a regular grid. This includes all degenerate cases.
    n = 5
    # Contrary to the grid of the Tile, this one includes the borders.
    a, b = np.meshgrid(np.linspace(0.0, 1.0, 41), np.linspace(0.0, 1.0, 41))
    importances = ParameterizationDefault().getImportanceVectorized(
        a, b, ConstraintCanonical()
    )
    references = (
        lambda p: None,
        lambda p: ConstraintFixedPredictionRates(p.pfp + p.ptp),
        lambda p: FiniteSetOfTwoClassClassificationPerformances(
            [TwoClassClassificationPerformance(0.25, 0.25, 0.25, 0.25)]
        ),
    )
    for tn in range(n + 1):
        for fp in range(n + 1 - tn):
            for fn in range(n + 1 - tn - fp):
                tp = n - tn - fp - fn
                performance = TwoClassClassificationPerformance(
                    tn / n, fp / n, fn / n, tp / n
                )
                for getReference in references:
                    flavor = SkillFlavor(performance, getReference(performance))
                    tile = SkillTile(ParameterizationDefault(), flavor, resolution=41)
                    explanation = tile.getExplanation()
                    assert "nan" not in explanation
                    values = flavor(importances)
                    values = values[~np.isnan(values)]
                    if "never positive" in explanation:
                        assert np.all(values <= 1e-9)
                    if "negative for all preferences" in explanation:
                        assert np.all(values < 0.0)
                    if "All decisions are incorrect" in explanation:
                        assert np.allclose(values, -1.0)
                    if "All decisions are correct" in explanation:
                        assert np.allclose(values, 1.0)
                    if "preferences for which the skill is positive" in explanation:
                        assert np.any(values > 0.0)
                    match = re.search(r"highest skill is (-?[\d.]+),", explanation)
                    if match:
                        assert np.max(values) <= float(match[1]) + 1e-3
                        # The corners are on the grid, but not the curve.
                        if "corner" in explanation:
                            assert np.max(values) >= float(match[1]) - 1e-3
                    if "lowest skill is -1.000" in explanation:
                        assert math.isclose(np.min(values), -1.0)


def test_explanation_other_parameterization():
    explanation = _getExplanation(
        0.62,
        0.06,
        0.22,
        0.10,
        parameterization=ParameterizationAdaptedToClassPriors(PRIOR_POS),
    )
    assert "lower-right corner" in explanation


def _getMaximumSkill(performance, reference=None) -> float:
    flavor = SkillFlavor(performance, reference)
    return SkillTile(ParameterizationDefault(), flavor, resolution=3).getMaximumSkill()


def test_maximum_skill_toy_example():
    snpv = RankingScore.getStandardizedNegativePredictiveValue(PRIOR_POS)(PERFORMANCE)
    sppv = RankingScore.getStandardizedPositivePredictiveValue(PRIOR_POS)(PERFORMANCE)
    assert sppv > snpv
    assert math.isclose(_getMaximumSkill(PERFORMANCE), 2.0 * sppv - 1.0)


def test_maximum_skill_does_not_depend_on_what_is_shown():
    flavor = SkillFlavor(PERFORMANCE)
    tile = SkillTile(ParameterizationAdaptedToClassPriors(0.1), flavor, resolution=3)
    assert tile.getMaximumSkill() == _getMaximumSkill(PERFORMANCE)


@pytest.mark.parametrize("fixed", ["priors", "rates"])
def test_maximum_skill_on_all_performances(fixed):
    # The maximum is compared with the values on a grid that includes the borders of the Tile,
    # for all performances on a regular grid. This includes all degenerate cases.
    n = 6
    a, b = np.meshgrid(np.linspace(0.0, 1.0, 41), np.linspace(0.0, 1.0, 41))
    importances = ParameterizationDefault().getImportanceVectorized(
        a, b, ConstraintCanonical()
    )
    for tn in range(n + 1):
        for fp in range(n + 1 - tn):
            for fn in range(n + 1 - tn - fp):
                tp = n - tn - fp - fn
                performance = TwoClassClassificationPerformance(
                    tn / n, fp / n, fn / n, tp / n
                )
                reference = None
                if fixed == "rates":
                    reference = ConstraintFixedPredictionRates(
                        performance.pfp + performance.ptp
                    )
                maximum = _getMaximumSkill(performance, reference)
                values = SkillFlavor(performance, reference)(importances)
                if math.isnan(maximum):
                    assert np.all(np.isnan(values))
                else:
                    # The maximum is achieved at a corner, that is on the grid.
                    assert math.isclose(np.nanmax(values), maximum, abs_tol=1e-9), (
                        performance
                    )


def test_maximum_skill_finite_set():
    reference = FiniteSetOfTwoClassClassificationPerformances(
        [TwoClassClassificationPerformance(0.25, 0.25, 0.25, 0.25)]
    )
    with pytest.raises(NotImplementedError):
        _getMaximumSkill(PERFORMANCE, reference)
