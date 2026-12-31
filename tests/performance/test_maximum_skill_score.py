# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sorbetto.performance import (
    AbstractScore,
    MaximumSkillScore,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore

# The toy example of Pierard2026Skill-arxiv.
PERFORMANCE = TwoClassClassificationPerformance(0.62, 0.06, 0.22, 0.10)


def _getPerformance(tnr: float, tpr: float, priorPos: float):
    priorNeg = 1.0 - priorPos
    return TwoClassClassificationPerformance(
        tnr * priorNeg, (1.0 - tnr) * priorNeg, (1.0 - tpr) * priorPos, tpr * priorPos
    )


def test_names():
    score = MaximumSkillScore()
    assert isinstance(score, AbstractScore)
    assert score.name == "Maximum Skill"
    assert score.shortLabel == r"$\max_I Skill_I$"
    assert MaximumSkillScore("my name", "MN").longLabel == "my name (MN)"


@pytest.mark.parametrize("priorPos", [0.2, 0.5, 0.9])
def test_theorem_15(priorPos):
    getters = (
        RankingScore.getStandardizedNegativePredictiveValue,
        RankingScore.getStandardizedPositivePredictiveValue,
    )
    for tnr in np.linspace(0.0, 1.0, 11).tolist():
        for tpr in np.linspace(0.0, 1.0, 11).tolist():
            performance = _getPerformance(tnr, tpr, priorPos)
            # One of them is undefined (NaN) when the predicted class is always the same.
            values = [getter(priorPos)(performance) for getter in getters]
            expected = 2.0 * np.nanmax(values) - 1.0
            value = MaximumSkillScore()(performance)
            assert math.isclose(value, expected, abs_tol=1e-9)
            assert -1.0 <= value <= 1.0


def test_sign():
    score = MaximumSkillScore()
    assert score(PERFORMANCE) > 0.0
    assert score(TwoClassClassificationPerformance(0.06, 0.62, 0.10, 0.22)) < 0.0
    for ratePos in (0.0, 0.3, 1.0):
        performance = TwoClassClassificationPerformance.getNonInformative(
            priorPos=0.32, ratePos=ratePos
        )
        assert math.isclose(score(performance), 0.0, abs_tol=1e-9)


def test_class_prior_zero():
    score = MaximumSkillScore()
    assert score(TwoClassClassificationPerformance(0.7, 0.3, 0.0, 0.0)) == -1.0
    assert score(TwoClassClassificationPerformance(0.0, 0.0, 0.3, 0.7)) == -1.0
    assert math.isnan(score(TwoClassClassificationPerformance(1.0, 0.0, 0.0, 0.0)))
    assert math.isnan(score(TwoClassClassificationPerformance(0.0, 0.0, 0.0, 1.0)))


def test_combination_can_be_worse_than_both():
    # The example given in the documentation of the class.
    score = MaximumSkillScore()
    assert math.isclose(score(_getPerformance(1.0, 0.3, 0.5)), 1.0)
    assert math.isclose(score(_getPerformance(0.3, 1.0, 0.5)), 1.0)
    assert math.isclose(score(_getPerformance(0.65, 0.65, 0.5)), 0.3)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("priorPos", [None, 0.32])
def test_draw_in_ROC(priorPos):
    fig, ax = plt.subplots()
    MaximumSkillScore().drawInROC(fig, ax, priorPos=priorPos, resolution=101)
    values = ax.images[0].get_array()
    assert values.shape == (101, 101)
    # The rows are for TPR, and the columns for FPR.
    expected = MaximumSkillScore()(_getPerformance(tnr=0.9, tpr=0.4, priorPos=0.5))
    assert math.isclose(values[40, 10], expected)
    plt.close(fig)
