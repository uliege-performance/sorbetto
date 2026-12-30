# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math
import random

import pytest
from matplotlib.figure import Figure

from sorbetto.annotation import AnnotationNoSkillFixedClassPriors
from sorbetto.flavor import ValueFlavor
from sorbetto.geometry import BilinearCurve, Line
from sorbetto.importance import BilinearImportanceSurface, Importance
from sorbetto.parameterization import ParameterizationDefault
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.ranking import RankingScore
from sorbetto.tile import ValueTile


def _drawPerformance(rng: random.Random) -> TwoClassClassificationPerformance:
    values = [rng.uniform(0.01, 1.0) for _ in range(4)]
    return TwoClassClassificationPerformance(*[v / sum(values) for v in values])


def test_where_equal_footing_gives_equal_scores():
    rng = random.Random(0)
    num_checked = 0
    for _ in range(500):
        p1 = _drawPerformance(rng)
        p2 = _drawPerformance(rng)
        surface = BilinearImportanceSurface.whereEqualFooting(p1, p2)

        # Fix I(tn) and I(tp). The surface gives k_fp I(fp) + k_fn I(fn) = 0.
        itn, itp = rng.random(), rng.random()
        k_fp = surface.coef_tn_fp * itn + surface.coef_tp_fp * itp
        k_fn = surface.coef_tn_fn * itn + surface.coef_tp_fn * itp
        if k_fp * k_fn >= 0.0:
            continue  # no solution with I(fp) > 0 and I(fn) > 0
        score = RankingScore(Importance(itn, abs(k_fn), abs(k_fp), itp))
        assert math.isclose(score(p1), score(p2), rel_tol=1e-9)
        num_checked += 1
    assert num_checked > 50


def test_locate_equal_footing_with_default_parameterization():
    rng = random.Random(1)
    parameterization = ParameterizationDefault()
    num_checked = 0
    for _ in range(500):
        p1 = _drawPerformance(rng)
        p2 = _drawPerformance(rng)
        curve = parameterization._locateEqualFooting(p1, p2, "test")
        assert curve.name == "test"
        a = rng.random()
        b = curve.getY(a)
        if not 0.0 <= b <= 1.0:
            continue
        score = parameterization.getCanonicalRankingScore(a, b)
        assert math.isclose(score(p1), score(p2), rel_tol=1e-9)
        num_checked += 1
    assert num_checked > 50


def _drawPerformanceWithHalves(rng: random.Random, kind: str):
    # The two halves are either the class priors or the prediction rates.
    x, y = 0.5 * rng.random(), 0.5 * rng.random()
    if kind == "priors":
        ptn, pfp, pfn, ptp = x, 0.5 - x, 0.5 - y, y
    else:
        ptn, pfp, pfn, ptp = x, 0.5 - y, 0.5 - x, y
    return TwoClassClassificationPerformance(ptn, pfp, pfn, ptp)


@pytest.mark.parametrize("kind_1", ["priors", "rates"])
@pytest.mark.parametrize("kind_2", ["priors", "rates"])
def test_locate_equal_footing_is_a_line_for_halves(kind_1, kind_2):
    rng = random.Random(2)
    parameterization = ParameterizationDefault()
    expected_type = Line if kind_1 == kind_2 else BilinearCurve
    for _ in range(200):
        p1 = _drawPerformanceWithHalves(rng, kind_1)
        p2 = _drawPerformanceWithHalves(rng, kind_2)
        locus = parameterization._locateEqualFooting(p1, p2, "test")
        assert isinstance(locus, expected_type)


@pytest.mark.parametrize(
    "values, num_curves",
    [
        ((0.3, 0.2, 0.1, 0.4), 2),
        ((0.6, 0.0, 0.4, 0.0), 1),  # always predicts the negative class
        ((0.0, 0.6, 0.0, 0.4), 1),  # always predicts the positive class
    ],
)
def test_annotation_no_skill_fixed_class_priors(values, num_curves, monkeypatch):
    drawn = []
    for cls in (BilinearCurve, Line):
        monkeypatch.setattr(cls, "draw", lambda self, *a, **k: drawn.append(self))
    performance = TwoClassClassificationPerformance(*values)
    tile = ValueTile(ParameterizationDefault(), ValueFlavor(performance))
    annotation = AnnotationNoSkillFixedClassPriors(performance.pfn + performance.ptp)
    fig = Figure()
    annotation.draw(tile, fig, fig.subplots())
    assert len(drawn) == num_curves


def test_where_equal_footing_is_symmetric():
    p1 = TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3)
    p2 = TwoClassClassificationPerformance(0.3, 0.2, 0.1, 0.4)
    surface = BilinearImportanceSurface.whereEqualFooting(p1, p2)
    assert surface == BilinearImportanceSurface.whereEqualFooting(p2, p1)


def test_where_equal_footing_rejects_equal_performances():
    p = TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3)
    with pytest.raises(AssertionError):
        BilinearImportanceSurface.whereEqualFooting(p, p)


def test_contains():
    # I(tp) I(fp) = I(tn) I(fn)
    surface = (
        BilinearImportanceSurface.whereOrderingsInvertedWithOpChangePredictedClass()
    )
    assert surface.contains(Importance(1.0, 1.0, 1.0, 1.0))
    assert surface.contains(Importance(0.3, 0.3, 0.7, 0.7))
    assert not surface.contains(Importance(0.3, 0.7, 0.3, 0.7))
    assert not surface.contains(Importance(0.3, 0.3, 0.7, 0.7 + 1e-6))
    assert surface.contains(Importance(0.3, 0.3, 0.7, 0.7 + 1e-6), rel_tol=1e-3)
    # The four terms of the equation are zero.
    assert surface.contains(Importance(1.0, 1.0, 0.0, 0.0))


@pytest.mark.parametrize("scale_importance", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("scale_surface", [-1e6, 1.0, 1e6])
def test_contains_does_not_depend_on_scales(scale_importance, scale_surface):
    rng = random.Random(3)
    for _ in range(100):
        coefs = [rng.uniform(-1.0, 1.0) for _ in range(4)]
        surface = BilinearImportanceSurface(*[scale_surface * c for c in coefs])
        # Fix I(tn) and I(tp). The surface gives k_fp I(fp) + k_fn I(fn) = 0.
        itn, itp = rng.random(), rng.random()
        k_fp = coefs[0] * itn + coefs[2] * itp
        k_fn = coefs[1] * itn + coefs[3] * itp
        ifp, ifn = abs(k_fn), abs(k_fp)
        values = [scale_importance * v for v in (itn, ifp, ifn, itp)]
        assert surface.contains(Importance(*values)) == (k_fp * k_fn < 0.0)
