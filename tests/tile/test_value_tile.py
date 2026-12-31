# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import itertools
import math

import numpy as np
import pytest

from sorbetto.flavor import ValueFlavor
from sorbetto.importance import ConstraintCanonical
from sorbetto.parameterization import ParameterizationDefault
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.tile import ValueTile


def _computeMeanValue(tile: ValueTile) -> float:
    # Gauss-Legendre quadrature, with the nodes moved from [-1, 1] to [0, 1].
    nodes, weights = np.polynomial.legendre.leggauss(100)
    nodes = (nodes + 1.0) / 2.0
    weights = weights / 2.0
    a, b = np.meshgrid(nodes, nodes)
    importances = tile.parameterization.getImportanceVectorized(
        a, b, ConstraintCanonical()
    )
    values = np.asarray(tile.flavor(importances)).reshape(a.shape)
    return float(weights @ values @ weights)


def _checkVUT(ptn: float, pfp: float, pfn: float, ptp: float):
    performance = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp)
    tile = ValueTile(ParameterizationDefault(), ValueFlavor(performance))
    assert math.isclose(tile.getVUT(), _computeMeanValue(tile), abs_tol=1e-8)


# Each special case has its own formula, or is a case in which a difference between
# two probabilities is zero.
@pytest.mark.parametrize(
    "ptn, pfp, pfn, ptp",
    [
        pytest.param(0.4, 0.1, 0.2, 0.3, id="general"),
        pytest.param(0.3, 0.1, 0.3, 0.3, id="ptn=pfn=ptp"),
        pytest.param(0.35, 0.1, 0.2, 0.35, id="ptn=ptp"),
        pytest.param(0.4, 0.2, 0.2, 0.2, id="pfp=pfn=ptp"),
        pytest.param(0.5, 0.1, 0.1, 0.3, id="pfp=pfn"),
        pytest.param(0.3, 0.2, 0.2, 0.3, id="ptn=ptp and pfp=pfn"),
        pytest.param(0.4, 0.1, 0.25, 0.25, id="pfn=ptp"),
        pytest.param(0.2, 0.2, 0.5, 0.1, id="ptn=pfp"),
        pytest.param(0.5, 0.0, 0.2, 0.3, id="pfp=0"),
    ],
)
def test_vut(ptn: float, pfp: float, pfn: float, ptp: float):
    _checkVUT(ptn, pfp, pfn, ptp)


def test_vut_random_performances():
    rng = np.random.default_rng(0)
    for probabilities in rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=200).tolist():
        _checkVUT(*probabilities)


def _integrateValues(ptn: float, pfp: float, pfn: float, ptp: float) -> float:
    # When a class prior or a prediction rate is zero, the values are discontinuous at a
    # corner of the Tile. So, with x = u^3 (10 - 15 u + 6 u^2), we put more nodes there.
    nodes, weights = np.polynomial.legendre.leggauss(200)
    u = (nodes + 1.0) / 2.0
    x = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    weights = weights / 2.0 * 30.0 * u**2 * (1.0 - u) ** 2
    a, b = np.meshgrid(x, x)
    satisfying = (1.0 - a) * ptn + a * ptp
    unsatisfying = (1.0 - b) * pfp + b * pfn
    return float(weights @ (satisfying / (satisfying + unsatisfying)) @ weights)


def _getVUT(*probabilities: float) -> float:
    performance = TwoClassClassificationPerformance(*probabilities)
    return ValueTile(ParameterizationDefault(), ValueFlavor(performance)).getVUT()


@pytest.mark.parametrize(
    "probabilities",
    [
        pytest.param((0.0, 0.0, 0.3, 0.7), id="priorNeg=0"),
        pytest.param((0.6, 0.4, 0.0, 0.0), id="priorPos=0"),
        pytest.param((0.0, 0.3, 0.0, 0.7), id="rateNeg=0"),
        pytest.param((0.6, 0.0, 0.4, 0.0), id="ratePos=0"),
        pytest.param((0.0, 0.0, 0.5, 0.5), id="priorNeg=0 and pfn=ptp"),
        pytest.param((1.0, 0.0, 0.0, 0.0), id="only tn"),
        pytest.param((0.0, 1.0, 0.0, 0.0), id="only fp"),
        pytest.param((0.0, 0.0, 1.0, 0.0), id="only fn"),
        pytest.param((0.0, 0.0, 0.0, 1.0), id="only tp"),
        pytest.param((0.3, 0.0, 0.0, 0.7), id="no error"),
        pytest.param((0.0, 0.3, 0.7, 0.0), id="only errors"),
    ],
)
def test_vut_with_zeros(probabilities):
    vut = _getVUT(*probabilities)
    assert math.isclose(vut, _integrateValues(*probabilities), abs_tol=1e-6)


@pytest.mark.parametrize("epsilon", [1e-17, 1e-13, 1e-10, 1e-9, 1e-7])
def test_vut_is_stable(epsilon: float):
    # Without special care, there are large rounding errors in these cases.
    assert math.isclose(_getVUT(0.0, 0.4, 0.6 - epsilon, epsilon), 0.0, abs_tol=1e-6)
    assert math.isclose(_getVUT(0.4, epsilon, 0.0, 0.6 - epsilon), 1.0, abs_tol=1e-6)
    assert math.isclose(_getVUT(0.0, 0.0, 1.0 - epsilon, epsilon), 0.0, abs_tol=1e-5)
    assert math.isclose(_getVUT(0.0, 0.0, epsilon, 1.0 - epsilon), 1.0, abs_tol=1e-5)


def _getExplanation(*probabilities: float) -> str:
    performance = TwoClassClassificationPerformance(*probabilities)
    tile = ValueTile(ParameterizationDefault(), ValueFlavor(performance))
    return tile.getExplanation()


def test_explanation_for_all_kinds_of_performances():
    # On this grid, there are performances with one, two, or three zero probabilities, and
    # performances for which there is no horizontal or no vertical variation.
    n = 6
    for tn, fp, fn in itertools.product(range(n + 1), repeat=3):
        tp = n - tn - fp - fn
        if tp >= 0:
            explanation = _getExplanation(tn / n, fp / n, fn / n, tp / n)
            assert "nan" not in explanation


@pytest.mark.parametrize(
    "probabilities, undefined",
    [
        ((0.0, 0.0, 0.3, 0.7), "True Negative Rate"),
        ((0.6, 0.4, 0.0, 0.0), "True Positive Rate"),
        ((0.0, 0.3, 0.0, 0.7), "Negative Predictive Value"),
        ((0.6, 0.0, 0.4, 0.0), "Positive Predictive Value"),
    ],
)
def test_explanation_with_an_undefined_score(probabilities, undefined):
    explanation = _getExplanation(*probabilities)
    assert explanation.count("is undefined") == 1
    assert f"the score '{undefined}' is undefined" in explanation


@pytest.mark.parametrize(
    "probabilities, value",
    [((0.3, 0.0, 0.0, 0.7), 1), ((0.0, 0.3, 0.7, 0.0), 0), ((0.0, 0.0, 0.0, 1.0), 1)],
)
def test_explanation_when_all_values_are_equal(probabilities, value):
    explanation = _getExplanation(*probabilities)
    assert "This Tile is constant." in explanation
    assert f"canonical ranking scores is {value}, wherever" in explanation
