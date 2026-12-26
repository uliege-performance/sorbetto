# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.flavor import ValueFlavor
from sorbetto.parameterization import ParameterizationDefault
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.tile import ValueTile


def _computeMeanValue(tile: ValueTile) -> float:
    # Gauss-Legendre quadrature, with the nodes moved from [-1, 1] to [0, 1].
    nodes, weights = np.polynomial.legendre.leggauss(100)
    nodes = (nodes + 1.0) / 2.0
    weights = weights / 2.0
    a, b = np.meshgrid(nodes, nodes)
    importances = tile.parameterization.getCanonicalImportanceVectorized(a, b)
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
