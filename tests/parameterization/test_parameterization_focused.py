# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math
import random

import numpy as np
import pytest

from sorbetto.core import Named
from sorbetto.geometry import (
    BilinearCurve,
    Line,
    Point,
)
from sorbetto.importance import (
    BilinearImportanceSurface,
    ConstraintCanonical,
    Importance,
    LinearInterpolationOfImportances,
)
from sorbetto.math import LinearFractionalTransformation
from sorbetto.parameterization import (
    AbstractParameterization,
    ParameterizationDefault,
    ParameterizationFocused,
)
from sorbetto.ranking import RankingScore

FOCUS = Importance(1.0, 2.0, 5.0, 3.0)


def _drawImportance(rng: random.Random) -> Importance:
    return Importance(*[rng.uniform(0.01, 1.0) for _ in range(4)])


def _getParameters(parameterization, importance: Importance) -> tuple[float, float]:
    score = RankingScore(importance)
    x = parameterization.getValueParameter1(score)
    y = parameterization.getValueParameter2(score)
    return x, y


def _evaluate(x: float, y: float, curve: BilinearCurve | Line) -> float:
    if isinstance(curve, Line):
        coefs = [0.0, curve.a, curve.b, curve.c]
    else:
        coefs = [curve.b, curve.d, curve.e, curve.f]
    scale = max(map(abs, coefs))
    return (coefs[0] * x * y + coefs[1] * x + coefs[2] * y + coefs[3]) / scale


def _isOnCurve(x: float, y: float, curve: BilinearCurve | Line | Point) -> bool:
    if isinstance(curve, Point):
        return math.isclose(x, curve.x) and math.isclose(y, curve.y)
    return math.isclose(_evaluate(x, y, curve), 0.0, abs_tol=1e-9)


def test_inheritance():
    assert issubclass(ParameterizationFocused, AbstractParameterization)
    assert issubclass(ParameterizationDefault, ParameterizationFocused)


def test_name():
    focus = Importance(1.0, 2.0, 3.0, 4.0, name="my focus")
    parameterization = ParameterizationFocused(focus)
    assert isinstance(parameterization, Named)
    assert parameterization.name == "focused on my focus"
    assert ParameterizationFocused(focus, name="my name").name == "my name"
    assert ParameterizationDefault().name == "default"
    assert ParameterizationDefault(name="my name").name == "my name"
    parameterization.name = "new name"
    assert str(parameterization) == 'parameterization "new name"'


def test_parameters():
    rng = random.Random(0)
    parameterization = ParameterizationFocused(FOCUS)
    assert parameterization.focus is FOCUS
    for _ in range(100):
        i = _drawImportance(rng)
        x, y = _getParameters(parameterization, i)
        f = FOCUS
        assert math.isclose(x, i.itp * f.itn / (i.itn * f.itp + i.itp * f.itn))
        assert math.isclose(y, i.ifn * f.ifp / (i.ifp * f.ifn + i.ifn * f.ifp))


def test_focus_is_at_the_center():
    assert _getParameters(ParameterizationFocused(FOCUS), FOCUS) == (0.5, 0.5)


def test_scale_of_the_focus_does_not_matter():
    rng = random.Random(1)
    scaled = Importance(1e-6, 2e-6, 5e-6, 3e-6)
    for _ in range(100):
        i = _drawImportance(rng)
        expected = _getParameters(ParameterizationFocused(FOCUS), i)
        assert np.allclose(_getParameters(ParameterizationFocused(scaled), i), expected)


def test_canonical_importance():
    parameterization = ParameterizationFocused(FOCUS)
    x, y = np.meshgrid(np.linspace(0.0, 1.0, 11), np.linspace(0.0, 1.0, 11))
    importances = parameterization.getImportanceVectorized(x, y, ConstraintCanonical())
    assert importances.shape == (11, 11, 4)
    for index in np.ndindex(x.shape):
        px, py = float(x[index]), float(y[index])
        importance = parameterization.getImportance(px, py, ConstraintCanonical())
        assert importance.isCanonical()
        assert importance == Importance(*importances[index].tolist())
        assert np.allclose(_getParameters(parameterization, importance), (px, py))


@pytest.mark.parametrize("values", [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1)])
def test_focus_with_a_zero_is_rejected(values):
    with pytest.raises(ValueError):
        ParameterizationFocused(Importance(*values))


def test_uniform_focus_gives_the_default_parameterization():
    rng = random.Random(2)
    focused = ParameterizationFocused(Importance(2.0, 2.0, 2.0, 2.0))
    default = ParameterizationDefault()
    for _ in range(100):
        i1, i2 = _drawImportance(rng), _drawImportance(rng)
        expected = _getParameters(default, i1)
        assert np.allclose(_getParameters(focused, i1), expected)
        assert focused.getImportance(
            *expected, ConstraintCanonical()
        ) == default.getImportance(*expected, ConstraintCanonical())

        segment = LinearInterpolationOfImportances(i1, i2)
        assert focused.locateLinearInterpolationOfImportances(
            segment
        ) == default.locateLinearInterpolationOfImportances(segment)

        surface = BilinearImportanceSurface(*[rng.uniform(-1, 1) for _ in range(4)])
        assert focused.locateBilinearImportanceSurface(
            surface, False
        ) == default.locateBilinearImportanceSurface(surface, False)


@pytest.mark.parametrize(
    "constant_1, constant_2, expected_type",
    [
        (False, False, BilinearCurve),
        (True, False, Line),
        (False, True, Line),
        (True, True, Point),
    ],
)
def test_locate_linear_interpolation(constant_1, constant_2, expected_type):
    rng = random.Random(3)
    parameterization = ParameterizationFocused(FOCUS)
    for _ in range(100):
        i1, i2 = _drawImportance(rng), _drawImportance(rng)
        itn, ifp, ifn, itp = i2.itn, i2.ifp, i2.ifn, i2.itp
        if constant_1:
            itn, itp = 2.0 * i1.itn, 2.0 * i1.itp
        if constant_2:
            ifp, ifn = 3.0 * i1.ifp, 3.0 * i1.ifn
        segment = LinearInterpolationOfImportances(i1, Importance(itn, ifp, ifn, itp))
        curve = parameterization.locateLinearInterpolationOfImportances(segment)
        assert isinstance(curve, expected_type)
        for weight in (0.0, 0.3, 0.8, 1.0):
            x, y = _getParameters(parameterization, segment(weight))
            assert _isOnCurve(x, y, curve)


PREFIX = "PuttingNoSkillPerformancesOnAnEqualFootingForFixed"


@pytest.mark.parametrize(
    "locate, where, args",
    [
        (
            f"locateOrderings{PREFIX}{kind}",
            f"whereNoSkillPerformancesArePutOnAnEqualFootingForFixed{kind}",
            (0.3,),
        )
        for kind in ("ClassPriors", "PredictionRates")
    ]
    + [
        (f"{{}}OrderingsInvertedWithOpChange{kind}Class", None, ())
        for kind in ("Predicted", "Groundtruth")
    ]
    + [
        (f"{{}}RelativeImportance{kind}", None, (0.3, 0.7))
        for kind in ("Satisfying", "Unsatisfying")
    ],
)
def test_curves_are_coherent_with_surfaces(locate, where, args):
    if where is None:
        locate, where = locate.format("locate"), locate.format("where")
    parameterization = ParameterizationFocused(FOCUS)
    surface = getattr(BilinearImportanceSurface, where)(*args)
    curve_1 = getattr(parameterization, locate)(*args)
    curve_2 = parameterization.locateBilinearImportanceSurface(surface, False)

    # The second curve can have a second branch, but only out of the Tile. So, inside
    # the Tile, the points of both curves are those of the surface, and vice versa.
    for x in np.linspace(0.0, 1.0, 21).tolist():
        for y in np.linspace(0.0, 1.0, 21).tolist():
            i = parameterization.getImportance(x, y, ConstraintCanonical())
            value = (
                surface.coef_tn_fp * i.itn * i.ifp
                + surface.coef_tn_fn * i.itn * i.ifn
                + surface.coef_tp_fp * i.itp * i.ifp
                + surface.coef_tp_fn * i.itp * i.ifn
            )
            value_1 = _evaluate(x, y, curve_1)
            value_2 = _evaluate(x, y, curve_2)
            if abs(value) > 1e-9:
                # Both curves split the Tile in the same way as the surface.
                assert value * value_2 > 0.0
                sign = _evaluateSign(parameterization, surface, curve_1)
                assert sign * value * value_1 > 0.0


def _evaluateSign(parameterization, surface, curve) -> float:
    # The equation of a curve is defined up to a factor, that can be negative.
    reference = parameterization.locateBilinearImportanceSurface(surface, False)
    for x, y in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)):
        product = _evaluate(x, y, curve) * _evaluate(x, y, reference)
        if abs(product) > 1e-9:
            return math.copysign(1.0, product)
    raise AssertionError("both curves should not contain the four corners")


CLASS_PRIORS = f"locateOrderings{PREFIX}ClassPriors"
PREDICTION_RATES = f"locateOrderings{PREFIX}PredictionRates"
CHANGE_PREDICTED = "locateOrderingsInvertedWithOpChangePredictedClass"
CHANGE_GROUNDTRUTH = "locateOrderingsInvertedWithOpChangeGroundtruthClass"


@pytest.mark.parametrize(
    "focus, locate, args, expected_type",
    [
        # The curve is a line if and only if the focus is on the surface.
        ((1.0, 2.0, 5.0, 3.0), CLASS_PRIORS, (0.5,), BilinearCurve),
        ((1.0, 2.0, 5.0, 3.0), PREDICTION_RATES, (0.5,), BilinearCurve),
        ((1.0, 2.0, 5.0, 3.0), CHANGE_PREDICTED, (), BilinearCurve),
        ((1.0, 2.0, 5.0, 3.0), CHANGE_GROUNDTRUTH, (), BilinearCurve),
        ((0.3, 0.3, 0.7, 0.7), CLASS_PRIORS, (0.3,), Line),
        ((0.3, 0.3, 0.7, 0.7), CLASS_PRIORS, (0.5,), BilinearCurve),
        ((0.3, 0.7, 0.3, 0.7), PREDICTION_RATES, (0.3,), Line),
        ((0.3, 0.7, 0.3, 0.7), PREDICTION_RATES, (0.5,), BilinearCurve),
        ((0.3, 0.3, 0.7, 0.7), CHANGE_PREDICTED, (), Line),
        ((0.3, 0.7, 0.3, 0.7), CHANGE_GROUNDTRUTH, (), Line),
        # The curve is always a line.
        ((1.0, 2.0, 5.0, 3.0), "locateRelativeImportanceSatisfying", (2.0, 5.0), Line),
        (
            (1.0, 2.0, 5.0, 3.0),
            "locateRelativeImportanceUnsatisfying",
            (2.0, 5.0),
            Line,
        ),
    ],
)
def test_type_of_the_curves(focus, locate, args, expected_type):
    parameterization = ParameterizationFocused(Importance(*focus))
    curve = getattr(parameterization, locate)(*args)
    assert isinstance(curve, expected_type)

    # Compare with the implementation based on a segment in the importance space.
    expected = getattr(AbstractParameterization, locate)(parameterization, *args)
    assert _toBilinearCurve(curve) == _toBilinearCurve(expected)


def _toBilinearCurve(curve: BilinearCurve | Line) -> BilinearCurve:
    if isinstance(curve, Line):
        return BilinearCurve(0.0, curve.a, curve.b, curve.c)
    return curve


def _getTransformations(src, dst):
    return (
        ParameterizationFocused.getTransformationOfParameter1(src, dst),
        ParameterizationFocused.getTransformationOfParameter2(src, dst),
    )


def test_transformations_between_parameterizations():
    rng = random.Random(4)
    for _ in range(100):
        src = ParameterizationFocused(_drawImportance(rng))
        dst = ParameterizationFocused(_drawImportance(rng))
        f1, f2 = _getTransformations(src, dst)
        assert isinstance(f1, LinearFractionalTransformation)
        assert isinstance(f2, LinearFractionalTransformation)
        for _ in range(10):
            i = _drawImportance(rng)
            x, y = _getParameters(src, i)
            assert np.allclose((f1(x), f2(y)), _getParameters(dst, i), atol=1e-12)
        for f in (f1, f2):
            assert f(0.0) == 0.0
            assert math.isclose(f(1.0), 1.0)


def test_transformations_can_be_inverted_and_composed():
    rng = random.Random(5)
    for _ in range(100):
        p1, p2, p3 = [ParameterizationFocused(_drawImportance(rng)) for _ in range(3)]
        x = rng.random()
        for f12, f21, f23, f13, f11 in zip(
            _getTransformations(p1, p2),
            _getTransformations(p2, p1),
            _getTransformations(p2, p3),
            _getTransformations(p1, p3),
            _getTransformations(p1, p1),
        ):
            assert f12.getInverse() == f21
            assert math.isclose(f23(f12(x)), f13(x))
            assert math.isclose(f11(x), x)


def test_transformations_from_the_default_parameterization():
    # The default parameterization is a focused parameterization.
    focused = ParameterizationFocused(FOCUS)
    f1, f2 = _getTransformations(ParameterizationDefault(), focused)
    # The focus is at (a, b) = (3/4, 5/7) with the default parameterization.
    assert math.isclose(f1(3.0 / 4.0), 0.5)
    assert math.isclose(f2(5.0 / 7.0), 0.5)
