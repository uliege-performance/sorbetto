# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from sorbetto.flavor import ValueFlavor
from sorbetto.importance import Importance
from sorbetto.parameterization import (
    ParameterizationAdaptedToClassPriors,
    ParameterizationAdaptedToPredictionRates,
    ParameterizationDefault,
    ParameterizationFocused,
)
from sorbetto.performance import TwoClassClassificationPerformance
from sorbetto.tile import ValueTile

PARAMETERIZATIONS = [
    ParameterizationDefault(),
    ParameterizationAdaptedToClassPriors(0.3),
    ParameterizationAdaptedToPredictionRates(0.3),
    ParameterizationFocused(Importance(1.0, 2.0, 3.0, 4.0)),
]

# Performances for which some ranking scores are undefined on the borders of the Tile.
PERFORMANCES = [
    TwoClassClassificationPerformance(0.9, 0.0, 0.1, 0.0),
    TwoClassClassificationPerformance(0.0, 0.3, 0.0, 0.7),
    TwoClassClassificationPerformance(1.0, 0.0, 0.0, 0.0),
    TwoClassClassificationPerformance(0.0, 1.0, 0.0, 0.0),
    TwoClassClassificationPerformance(0.0, 0.0, 1.0, 0.0),
    TwoClassClassificationPerformance(0.0, 0.0, 0.0, 1.0),
]


@pytest.mark.parametrize("resolution", [1, 2, 3, 10, 101])
@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS)
def test_scores_are_defined_on_the_grid(parameterization, resolution):
    for performance in PERFORMANCES:
        flavor = ValueFlavor(performance)
        tile = ValueTile(parameterization, flavor, resolution=resolution)
        assert np.all(tile.importances > 0.0)
        assert np.all(np.isfinite(tile.mat_value))


@pytest.mark.parametrize("resolution", [1, 2, 3, 10, 101])
def test_grid_is_made_of_the_centers_of_the_pixels(resolution):
    flavor = ValueFlavor(PERFORMANCES[0])
    tile = ValueTile(ParameterizationDefault(), flavor, resolution=resolution)
    centers = (np.arange(resolution) + 0.5) / resolution
    np.testing.assert_allclose(tile._vec_x, centers)
    np.testing.assert_allclose(tile._vec_y, centers)
