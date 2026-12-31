# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.flavor import SkillFlavor
from sorbetto.importance import ConstraintCanonical, Importance
from sorbetto.parameterization import ParameterizationDefault
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import SkillScore

# The toy example of Pierard2026Skill-arxiv.
PERFORMANCE = TwoClassClassificationPerformance(0.62, 0.06, 0.22, 0.10)
PRIOR_POS = 0.32
RATE_POS = 0.16

REFERENCES = {
    "default": None,
    "priors": ConstraintFixedClassPriors(PRIOR_POS),
    "rates": ConstraintFixedPredictionRates(RATE_POS),
    "finite set": FiniteSetOfTwoClassClassificationPerformances(
        [
            TwoClassClassificationPerformance(0.68, 0.0, 0.32, 0.0),
            TwoClassClassificationPerformance(0.3, 0.3, 0.2, 0.2),
            TwoClassClassificationPerformance(0.1, 0.4, 0.1, 0.4),
        ]
    ),
}


def _getGrid(n: int = 6) -> np.ndarray:
    a, b = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n + 1))
    return ParameterizationDefault().getImportanceVectorized(
        a, b, ConstraintCanonical()
    )


@pytest.mark.parametrize("key", REFERENCES)
def test_same_values_as_skill_score(key):
    reference = REFERENCES[key]
    flavor = SkillFlavor(PERFORMANCE, reference)
    if reference is None:
        reference = ConstraintFixedClassPriors(PRIOR_POS)
    grid = _getGrid()
    values = flavor(grid)
    assert values.shape == grid.shape[:-1]
    for index in np.ndindex(values.shape):
        importance = Importance(*(float(x) for x in grid[index]))
        value = flavor(importance)
        assert isinstance(value, float)
        expected = SkillScore(importance, reference)(PERFORMANCE)
        assert math.isclose(value, expected, abs_tol=1e-9)
        assert math.isclose(values[index], expected, abs_tol=1e-9)
        assert flavor.getLowerBound() - 1e-9 <= value <= flavor.getUpperBound() + 1e-9


@pytest.mark.parametrize("shape", [(4,), (5, 4), (3, 1, 4), (2, 3, 2, 4)])
def test_shape(shape):
    importances = np.random.default_rng(0).uniform(0.1, 1.0, shape)
    values = SkillFlavor(PERFORMANCE)(importances)
    assert np.shape(values) == shape[:-1]


def test_depends_only_on_the_ordering():
    # The two importances have the same (a, b), but only the first one is canonical.
    flavor = SkillFlavor(PERFORMANCE)
    value1 = flavor(Importance(itn=0.7, ifp=0.4, ifn=0.6, itp=0.3))
    value2 = flavor(Importance(itn=7.0, ifp=0.4, ifn=0.6, itp=3.0))
    assert math.isclose(value1, value2)


@pytest.mark.parametrize("ratePos", [0.0, 0.4, 1.0])
def test_sign(ratePos):
    # No non-informative performance has a positive skill, and there is none at the point
    # where they are all equivalent.
    performance = TwoClassClassificationPerformance.getNonInformative(
        priorPos=PRIOR_POS, ratePos=ratePos
    )
    flavor = SkillFlavor(performance)
    assert np.nanmax(flavor(_getGrid())) <= 1e-9
    varkappa = SkillScore.getVarkappa(PRIOR_POS)
    assert math.isclose(flavor(varkappa.importance), 0.0, abs_tol=1e-9)


def test_undefined():
    # The true negative rate is 1 for the performance and for the reference.
    performance = TwoClassClassificationPerformance(0.7, 0.0, 0.1, 0.2)
    importance = Importance(itn=1.0, ifp=1.0, ifn=0.0, itp=0.0)
    assert math.isnan(SkillFlavor(performance)(importance))
    # When this score is lower than 1, the skill is -1.
    assert SkillFlavor(PERFORMANCE)(importance) == -1.0


def test_invalid_arguments():
    with pytest.raises(TypeError):
        SkillFlavor(0.5)
    with pytest.raises(TypeError):
        SkillFlavor(PERFORMANCE, 0.5)
    with pytest.raises(ValueError):
        SkillFlavor(PERFORMANCE, ConstraintFixedClassPriors(0.5))
    with pytest.raises(ValueError):
        SkillFlavor(PERFORMANCE, ConstraintFixedPredictionRates(0.5))


def test_compatibility_with_constraints():
    priors = ConstraintFixedClassPriors(PRIOR_POS)
    rates = ConstraintFixedPredictionRates(RATE_POS)

    flavor = SkillFlavor(PERFORMANCE)
    assert flavor.isCompatibleWithConstraintOnClassPriors(priors)
    assert not flavor.isCompatibleWithConstraintOnClassPriors(
        ConstraintFixedClassPriors(0.5)
    )
    assert not flavor.isCompatibleWithConstraintOnPredictionRates(rates)

    flavor = SkillFlavor(PERFORMANCE, rates)
    assert flavor.isCompatibleWithConstraintOnPredictionRates(rates)
    assert not flavor.isCompatibleWithConstraintOnClassPriors(priors)
