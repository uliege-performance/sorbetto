# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore, SkillScore, TransformedRankingScore

IMPORTANCES = [
    Importance(1.0, 1.0, 1.0, 1.0),
    Importance(0.2, 0.7, 0.4, 0.9),
    Importance(0.0, 1.0, 1.0, 2.0),
    Importance(3.0, 0.5, 2.0, 0.1),
]
POS = [0.1, 0.35, 0.5, 0.8]


def _getPerformances(pos, fixed="priors"):
    """Performances for which either the prior or the rate of the positive class is pos."""
    result = []
    for x in (0.05, 0.3, 0.6, 0.95):
        for y in (0.1, 0.5, 0.85):
            tn, tp = (1.0 - pos) * x, pos * y
            other_neg, other_pos = (1.0 - pos) * (1.0 - x), pos * (1.0 - y)
            fp, fn = (
                (other_neg, other_pos) if fixed == "priors" else (other_pos, other_neg)
            )
            result.append(TwoClassClassificationPerformance(tn, fp, fn, tp))
    return result


@pytest.mark.parametrize("importance", IMPORTANCES)
@pytest.mark.parametrize("r", [0.01, 0.3, 0.5, 0.9])
def test_three_point_correction(importance, r):
    score = SkillScore(importance, r)
    assert isinstance(score, TransformedRankingScore)
    assert score.importance is importance
    assert score.referenceValue == r
    assert score.constraint is None
    assert score.inducesSamePerformanceOrdering()
    assert np.isclose(score.transformation(0.0), -1.0)
    assert np.isclose(score.transformation(r), 0.0)
    assert np.isclose(score.transformation(1.0), 1.0)
    for performance in _getPerformances(0.3):
        R = RankingScore(importance)(performance)
        expected = ((1 - r) * R - r * (1 - R)) / ((1 - r) * R + r * (1 - R))
        assert np.isclose(score(performance), expected)


@pytest.mark.parametrize("importance", IMPORTANCES)
@pytest.mark.parametrize("pos", POS)
@pytest.mark.parametrize("fixed", ["priors", "rates"])
def test_reference_value_is_max_over_non_informative(importance, pos, fixed):
    grid = np.linspace(0.0, 1.0, 101).tolist()
    if fixed == "priors":
        constraint = ConstraintFixedClassPriors(pos)
        trivial = [
            TwoClassClassificationPerformance.getNonInformative(priorPos=pos, ratePos=x)
            for x in grid
        ]
    else:
        constraint = ConstraintFixedPredictionRates(pos)
        trivial = [
            TwoClassClassificationPerformance.getNonInformative(priorPos=x, ratePos=pos)
            for x in grid
        ]
    score = SkillScore(importance, constraint)
    score_set = SkillScore(
        importance, FiniteSetOfTwoClassClassificationPerformances(trivial)
    )
    assert score.constraint == constraint
    assert score_set.constraint is None
    assert np.isclose(score.referenceValue, score_set.referenceValue)
    values = [score(performance) for performance in trivial]
    assert np.isclose(max(values), 0.0)
    for performance in _getPerformances(pos, fixed):
        assert np.isclose(score(performance), score_set(performance))


@pytest.mark.parametrize("pos", POS)
def test_special_cases_for_fixed_class_priors(pos):
    neg = 1.0 - pos
    constraint = ConstraintFixedClassPriors(pos)
    alpha = SkillScore.getAlpha(pos)
    beta = SkillScore.getBeta(pos)
    varkappa = SkillScore.getVarkappa(pos)
    phi = SkillScore.getPhi(pos)
    snpv = SkillScore(Importance(1.0, 0.0, 1.0, 0.0), constraint)
    sppv = SkillScore(Importance(0.0, 1.0, 0.0, 1.0), constraint)
    kappa = TransformedRankingScore.getCohenKappa(priorPos=pos)
    eta = (neg - pos) ** 2
    for p in _getPerformances(pos):
        tnr, tpr = p.ptn / neg, p.ptp / pos
        accuracy = p.ptn + p.ptp
        c = max(neg, pos)
        expected = 2 * (1 - c) * accuracy
        expected = expected / ((1 - c) * accuracy + c * (1 - accuracy)) - 1
        assert np.isclose(alpha(p), expected)
        assert np.isclose(beta(p), tnr + tpr - 1)
        k = kappa(p)
        assert np.isclose(varkappa(p), k / (eta * k + 1 - eta))
        J = tnr + tpr - 1
        assert np.isclose(varkappa(p), J / (J + 2 * (1 - accuracy)))
        expected = 2 * neg * p.ptp / (pos * p.pfn + pos * p.pfp + neg * p.ptp) - 1
        assert np.isclose(phi(p), expected)
        # Standardized predictive values. For each of them, the ranking score is undefined for
        # one of the two classifiers always predicting the same class.
        assert np.isclose((1 + snpv(p)) / 2, tnr / (tnr + 1 - tpr))
        assert np.isclose((1 + sppv(p)) / 2, tpr / (tpr + 1 - tnr))


@pytest.mark.parametrize("importance", IMPORTANCES)
@pytest.mark.parametrize("constraint_type", ["priors", "rates"])
def test_depends_only_on_the_performance_ordering(importance, constraint_type):
    # Same ordering, but different values of the ranking score.
    other = Importance(
        importance.itn, 5 * importance.ifp, 5 * importance.ifn, importance.itp
    )
    pos = 0.35
    if constraint_type == "priors":
        constraint = ConstraintFixedClassPriors(pos)
    else:
        constraint = ConstraintFixedPredictionRates(pos)
    score_1 = SkillScore(importance, constraint)
    score_2 = SkillScore(other, constraint)
    for performance in _getPerformances(pos, constraint_type):
        assert np.isclose(score_1(performance), score_2(performance))


def test_degenerate_reference_values():
    best = TwoClassClassificationPerformance(0.7, 0.0, 0.0, 0.3)
    middle = TwoClassClassificationPerformance(0.4, 0.3, 0.1, 0.2)
    worst = TwoClassClassificationPerformance(0.0, 0.7, 0.3, 0.0)

    # Always predicting the negative class maximizes the true negative rate.
    tnr = SkillScore(Importance(1.0, 1.0, 0.0, 0.0), ConstraintFixedClassPriors(0.3))
    assert tnr.referenceValue == 1.0
    assert not tnr.inducesSamePerformanceOrdering()
    assert math.isnan(tnr(best))
    assert tnr(middle) == -1.0
    assert tnr(worst) == -1.0

    zero = SkillScore(Importance(1.0, 1.0, 1.0, 1.0), 0.0)
    assert not zero.inducesSamePerformanceOrdering()
    assert zero(best) == 1.0
    assert zero(middle) == 1.0
    assert math.isnan(zero(worst))


def test_constraint_is_enforced():
    importance = Importance(1.0, 1.0, 1.0, 1.0)
    performance = TwoClassClassificationPerformance(0.4, 0.3, 0.1, 0.2)
    for constraint_type in ConstraintFixedClassPriors, ConstraintFixedPredictionRates:
        with pytest.raises(ValueError):
            SkillScore(importance, constraint_type(0.9))(performance)


def test_undefined_values_in_the_finite_set():
    ppv = Importance(0.0, 1.0, 0.0, 1.0)
    undefined = TwoClassClassificationPerformance(0.7, 0.0, 0.3, 0.0)
    defined = TwoClassClassificationPerformance(0.0, 0.7, 0.0, 0.3)
    trivial = FiniteSetOfTwoClassClassificationPerformances([undefined, defined])
    assert np.isclose(SkillScore(ppv, trivial).referenceValue, 0.3)
    with pytest.raises(ValueError):
        SkillScore(ppv, FiniteSetOfTwoClassClassificationPerformances([undefined]))


def test_invalid_arguments():
    importance = Importance(1.0, 1.0, 1.0, 1.0)
    for value in -0.1, 1.1, math.nan:
        with pytest.raises(ValueError):
            SkillScore(importance, value)
    for reference in (1, None, "0.5", TwoClassClassificationPerformance(0.4, 0.3, 0.1, 0.2)):  # fmt: skip
        with pytest.raises(TypeError):
            SkillScore(importance, reference)
    with pytest.raises(TypeError):
        SkillScore(RankingScore(importance), 0.5)


def test_name():
    importance = Importance(1.0, 1.0, 1.0, 1.0)
    assert SkillScore(importance, 0.5, name="my skill").name == "my skill"
    assert "skill" in SkillScore(importance, 0.5).name


@pytest.mark.parametrize(
    "getter, name, symbol",
    [
        (SkillScore.getAlpha, "skill score alpha", r"$\alpha$"),
        (SkillScore.getBeta, "skill score beta", r"$\beta$"),
        (SkillScore.getVarkappa, "skill score varkappa", r"$\varkappa$"),
        (SkillScore.getPhi, "skill score phi", r"$\varphi$"),
    ],
)
def test_getters(getter, name, symbol):
    score = getter(0.3)
    assert isinstance(score, SkillScore)
    assert score.name == name
    assert score.symbol == symbol
    assert score.constraint == ConstraintFixedClassPriors(0.3)
    assert score.inducesSamePerformanceOrdering()
    for value in 0.0, 1.0:
        with pytest.raises(AssertionError):
            getter(value)
