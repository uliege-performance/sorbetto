# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sorbetto.importance import Importance
from sorbetto.math import (
    AbstractFunction,
    LinearFractionalTransformation,
    LinearTransformation,
)
from sorbetto.performance import (
    AbstractScore,
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
    PerformanceOrderingInducedByOneScore,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    UniformDistributionOfTwoClassClassificationPerformances,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors,
    UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates,
)
from sorbetto.performance_operation import OperationNoSkillCohen
from sorbetto.ranking import (
    PerformanceOrderingsInducedByRankingScores,
    RankingScore,
    SkillScore,
    TransformedRankingScore,
)

TRS = TransformedRankingScore

# The classical formulas, as functions of (tn, fp, fn, tp).


def _youden(tn, fp, fn, tp):
    return tn / (tn + fp) + tp / (fn + tp) - 1


def _markedness(tn, fp, fn, tp):
    return tn / (tn + fn) + tp / (fp + tp) - 1


def _kappa(tn, fp, fn, tp):
    chance = (tn + fp) * (tn + fn) + (fn + tp) * (fp + tp)
    return (tn + tp - chance) / (1 - chance)


def _ets(tn, fp, fn, tp):
    chance = (fn + tp) * (fp + tp)
    return (tp - chance) / (tp + fp + fn - chance)


WITHOUT_CONSTRAINT = {
    "getBennettS": lambda tn, fp, fn, tp: tn + tp - fp - fn,
    "getErrorRate": lambda tn, fp, fn, tp: fp + fn,
    "getMisclassificationRate": lambda tn, fp, fn, tp: fp + fn,
    "getFalsePositiveRate": lambda tn, fp, fn, tp: fp / (tn + fp),
    "getFalseNegativeRate": lambda tn, fp, fn, tp: fn / (fn + tp),
    "getFalseOmissionRate": lambda tn, fp, fn, tp: fn / (tn + fn),
    "getFalseDiscoveryRate": lambda tn, fp, fn, tp: fp / (fp + tp),
    "getJaccardDistance": lambda tn, fp, fn, tp: (fp + fn) / (fp + fn + tp),
}
FIXED_PRIORS = {
    "getYoudenJ": _youden,
    "getTrueSkillStatistic": _youden,
    "getPeirceSkillScore": _youden,
    "getInformedness": _youden,
    "getNegativeLikelihoodRatio": lambda tn, fp, fn, tp: (
        (fn / (fn + tp)) / (tn / (tn + fp))
    ),
    "getPositiveLikelihoodRatio": lambda tn, fp, fn, tp: (
        (tp / (fn + tp)) / (fp / (tn + fp))
    ),
}
FIXED_RATES = {
    "getMarkedness": _markedness,
    "getClaytonSkillScore": _markedness,
}
FIXED_PRIORS_OR_RATES = {
    "getProbabilityTrueNegative": lambda tn, fp, fn, tp: tn,
    "getRejectionRate": lambda tn, fp, fn, tp: tn,
    "getProbabilityFalsePositive": lambda tn, fp, fn, tp: fp,
    "getProbabilityFalsePositiveComplement": lambda tn, fp, fn, tp: 1 - fp,
    "getProbabilityFalseNegative": lambda tn, fp, fn, tp: fn,
    "getProbabilityFalseNegativeComplement": lambda tn, fp, fn, tp: 1 - fn,
    "getProbabilityTruePositive": lambda tn, fp, fn, tp: tp,
    "getDetectionRate": lambda tn, fp, fn, tp: tp,
    "getNormalizedConfusionMatrixDeterminant": lambda tn, fp, fn, tp: tn * tp - fp * fn,
    "getCohenKappa": _kappa,
    "getHeidkeSkillScore": _kappa,
    "getEquitableThreatScore": _ets,
    "getGilbertSkillScore": _ets,
}
VALUES = [0.001, 0.3, 0.5, 0.9]
CONSTRAINTS = [("priorPos", v) for v in VALUES] + [("ratePos", v) for v in VALUES]


def _draw(argument=None, value=None, n=50):
    if argument is None:
        distribution = UniformDistributionOfTwoClassClassificationPerformances()
    elif argument == "priorPos":
        distribution = (
            UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors(
                value
            )
        )
    else:
        distribution = UniformDistributionOfTwoClassClassificationPerformancesForFixedPredictionRates(
            value
        )
    return distribution.drawAtRandom(n)


def _check(score, formula, performances):
    assert isinstance(score, TRS)
    for performance in performances:
        expected = formula(*performance.getMassFunction())
        assert np.isclose(score(performance), expected, rtol=1e-6, atol=1e-10)


def test_all_getters_are_tested():
    # The methods that give a score are static, contrary to getCDF.
    getters = {
        name
        for name, member in vars(TRS).items()
        if name.startswith("get") and isinstance(member, staticmethod)
    }
    tested = {
        *WITHOUT_CONSTRAINT,
        *FIXED_PRIORS,
        *FIXED_RATES,
        *FIXED_PRIORS_OR_RATES,
        "getCohenCorrected",
    }
    assert getters == tested


@pytest.mark.parametrize("getter", WITHOUT_CONSTRAINT)
def test_values_without_constraint(getter):
    score = getattr(TRS, getter)()
    assert score.constraint is None
    _check(score, WITHOUT_CONSTRAINT[getter], _draw())


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("getter", FIXED_PRIORS)
def test_values_for_fixed_priors(getter, value):
    score = getattr(TRS, getter)(value)
    assert score.constraint == ConstraintFixedClassPriors(value)
    _check(score, FIXED_PRIORS[getter], _draw("priorPos", value))


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("getter", FIXED_RATES)
def test_values_for_fixed_rates(getter, value):
    score = getattr(TRS, getter)(value)
    assert score.constraint == ConstraintFixedPredictionRates(value)
    _check(score, FIXED_RATES[getter], _draw("ratePos", value))


@pytest.mark.parametrize("argument, value", CONSTRAINTS)
@pytest.mark.parametrize("getter", FIXED_PRIORS_OR_RATES)
def test_values_for_fixed_priors_or_rates(getter, argument, value):
    score = getattr(TRS, getter)(**{argument: value})
    if argument == "priorPos":
        assert score.constraint == ConstraintFixedClassPriors(value)
    else:
        assert score.constraint == ConstraintFixedPredictionRates(value)
    _check(score, FIXED_PRIORS_OR_RATES[getter], _draw(argument, value))


@pytest.mark.parametrize("getter", FIXED_PRIORS_OR_RATES)
def test_bad_priors_or_rates(getter):
    get = getattr(TRS, getter)
    with pytest.raises(RuntimeError):
        get()
    with pytest.raises(RuntimeError):
        get(priorPos=0.3, ratePos=0.3)
    for value in (0.0, 1.0, math.nan):
        with pytest.raises(AssertionError):
            get(priorPos=value)
        with pytest.raises(AssertionError):
            get(ratePos=value)


@pytest.mark.parametrize("argument, value", CONSTRAINTS)
@pytest.mark.parametrize(
    "ranking_score",
    [
        RankingScore.getAccuracy(),
        RankingScore.getTrueNegativeRate(),
        RankingScore.getPositivePredictiveValue(),
        RankingScore.getF(1.0),
        RankingScore(Importance(0.8, 0.3, 0.7, 0.2)),
        RankingScore(Importance(80.0, 30.0, 70.0, 20.0)),
    ],
    ids=["A", "TNR", "PPV", "F1", "canonical", "scaled"],
)
def test_cohen_corrected(ranking_score, argument, value):
    no_skill = OperationNoSkillCohen()
    score = TRS.getCohenCorrected(ranking_score, **{argument: value})
    for performance in _draw(argument, value):
        chance = ranking_score(no_skill(performance))
        expected = (ranking_score(performance) - chance) / (1 - chance)
        assert np.isclose(score(performance), expected, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("argument, value", CONSTRAINTS)
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("ratio", [0.2, 3.0])
@pytest.mark.parametrize("mix", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_cohen_corrected_no_skills_on_equal_footing(mix, ratio, scale, argument, value):
    # Non-canonical scores that put all no-skill performances on an equal footing.
    neg, pos = 1.0 - value, value
    itn, itp = (1.0 - mix) * pos, mix * neg
    i_neg, i_pos = mix * pos, (1.0 - mix) * neg
    ifp, ifn = (i_neg, i_pos) if argument == "priorPos" else (i_pos, i_neg)
    importance = Importance(
        itn * scale, ifp * ratio * scale, ifn * ratio * scale, itp * scale
    )
    ranking_score = RankingScore(importance)
    assert not ranking_score.isCanonical()

    score = TRS.getCohenCorrected(ranking_score, **{argument: value})
    no_skill = OperationNoSkillCohen()
    for performance in _draw(argument, value):
        chance = ranking_score(no_skill(performance))
        expected = (ranking_score(performance) - chance) / (1 - chance)
        assert np.isclose(score(performance), expected, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("argument, value", CONSTRAINTS)
def test_cohen_corrected_not_a_function_of_a_ranking_score(argument, value):
    for ranking_score in (
        RankingScore.getIntersectionOverUnion(),
        RankingScore.getInverseIntersectionOverUnion(),
    ):
        with pytest.raises(ValueError, match="equal footing"):
            TRS.getCohenCorrected(ranking_score, **{argument: value})


@pytest.mark.parametrize("prior_pos", [0.2, 0.5, 0.7])
@pytest.mark.parametrize(
    "ranking_score",
    [
        RankingScore.getAccuracy(),
        RankingScore.getTrueNegativeRate(),
        RankingScore.getF(1.0),
        RankingScore(Importance(80.0, 30.0, 70.0, 20.0)),
        # Not canonical, but they put all no-skill performances on an equal footing.
        RankingScore(Importance(1.0, 0.0, 3.0, 0.0)),
        RankingScore(Importance(0.0, 3.0, 0.0, 1.0)),
        None,
    ],
    ids=["A", "TNR", "F1", "scaled", "NPV-like", "PPV-like", "BA-like"],
)
def test_ordering_cohen_corrected(ranking_score, prior_pos):
    if ranking_score is None:
        neg, pos = 1.0 - prior_pos, prior_pos
        ranking_score = RankingScore(Importance(pos, 3 * pos, 3 * neg, neg))
    ordering = PerformanceOrderingsInducedByRankingScores.getCohenCorrected(
        ranking_score, prior_pos
    )
    no_skill = OperationNoSkillCohen()
    performances = _draw("priorPos", prior_pos)
    chance = np.array([ranking_score(no_skill(p)) for p in performances])
    corrected = (np.array([ranking_score(p) for p in performances]) - chance) / (
        1 - chance
    )
    values = np.array([ordering.score(p) for p in performances])
    order = np.argsort(corrected)
    assert np.all(np.diff(values[order]) > -1e-10)


@pytest.mark.parametrize("prior_pos", [0.2, 0.5, 0.7])
def test_ordering_cohen_corrected_not_induced_by_a_ranking_score(prior_pos):
    for ranking_score in (
        RankingScore.getIntersectionOverUnion(),
        RankingScore.getInverseIntersectionOverUnion(),
    ):
        with pytest.raises(ValueError, match="equal footing"):
            PerformanceOrderingsInducedByRankingScores.getCohenCorrected(
                ranking_score, prior_pos
            )


def test_cohen_corrected_bad_arguments():
    with pytest.raises(ValueError, match="canonical"):
        TRS.getCohenCorrected(RankingScore(Importance(3, 1, 2, 0.5)), priorPos=0.3)
    with pytest.raises(ValueError, match="constraint"):
        balanced_accuracy = RankingScore.getBalancedAccuracy(0.3)
        TRS.getCohenCorrected(balanced_accuracy, priorPos=0.4)
    with pytest.raises(TypeError):
        TRS.getCohenCorrected("accuracy", priorPos=0.3)  # type: ignore


def test_constructor():
    accuracy = RankingScore.getAccuracy()
    transformation = LinearTransformation(3.0, -0.5)
    score = TRS(
        accuracy, transformation, name="my score", abbreviation="MS", symbol="$X$"
    )
    assert isinstance(score, AbstractScore)
    assert score.rankingScore is accuracy
    assert score.transformation is transformation
    assert score.constraint is None
    assert score.longLabel == "my score (MS, $X$)"
    performance = TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4)
    assert np.isclose(score(performance), 3 * 0.5 - 0.5)
    score = TRS(accuracy, LinearTransformation(2.0, -1.0, name="my function"))
    assert score.name == "my function of [Accuracy]"
    assert "(2.0) x + (-1.0)" in str(score)


def test_constructor_bad_arguments():
    accuracy = RankingScore.getAccuracy()
    with pytest.raises(TypeError):
        TRS("accuracy", LinearTransformation(1.0, 0.0))  # type: ignore
    with pytest.raises(TypeError):
        TRS(accuracy, 2.0)  # type: ignore
    with pytest.raises(TypeError):
        TRS(accuracy, LinearTransformation(1.0, 0.0), constraint="constraint")  # type: ignore


def test_constraint():
    performance = TwoClassClassificationPerformance(0.1, 0.2, 0.3, 0.4)
    constraint = ConstraintFixedClassPriors(0.3)

    score = TRS(RankingScore.getAccuracy(), LinearTransformation(2.0, -1.0), constraint)
    assert score.constraint is constraint
    with pytest.raises(ValueError, match="built for a prior"):
        score(performance)

    # By default, the constraint is the one of the ranking score.
    balanced_accuracy = RankingScore.getBalancedAccuracy(0.3)
    assert (
        TRS(balanced_accuracy, LinearTransformation(2.0, -1.0)).constraint == constraint
    )
    assert (
        TRS(balanced_accuracy, LinearTransformation(2.0, -1.0), constraint).constraint
        == constraint
    )
    with pytest.raises(ValueError, match="different"):
        TRS(
            balanced_accuracy,
            LinearTransformation(2.0, -1.0),
            ConstraintFixedClassPriors(0.4),
        )


def test_undefined():
    performance = TwoClassClassificationPerformance(0.0, 0.0, 0.5, 0.5)
    assert math.isnan(TRS.getFalsePositiveRate()(performance))
    score = TRS(RankingScore.getTrueNegativeRate(), LinearTransformation(0.0, 1.0))
    assert math.isnan(score(performance))


class _Function(AbstractFunction):
    """A function that is strictly monotonic on (0,1), or not monotonic at all."""

    def __init__(self, function, sign):
        AbstractFunction.__init__(self, "function")
        self._function = function
        self._sign = sign

    def __call__(self, x: float) -> float:
        return self._function(x)

    def isIncreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self.isStrictlyIncreasing(low, hi)

    def isDecreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self.isStrictlyDecreasing(low, hi)

    def isStrictlyIncreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self._sign > 0 and low >= 0.0 and hi <= 1.0

    def isStrictlyDecreasing(self, low=-math.inf, hi=math.inf) -> bool:
        return self._sign < 0 and low >= 0.0 and hi <= 1.0

    def isContinuous(self, low=-math.inf, hi=math.inf) -> bool:
        return low >= 0.0 and hi <= 1.0


LFT = LinearFractionalTransformation
# The transformations, and the orderings: 1 = same, -1 = inverse, 0 = neither.
TRANSFORMATIONS = {
    "increasing": (LinearTransformation(2.0, -1.0), 1),
    "decreasing": (LinearTransformation(-1.0, 1.0), -1),
    "constant": (LinearTransformation(0.0, 1.0), 0),
    "nearly constant": (LinearTransformation(1e-20, 0.0), 1),
    "x/(2-x)": (LFT(1.0, 0.0, -1.0, 2.0), 1),
    "1/(1+x)": (LFT(0.0, 1.0, 1.0, 1.0), -1),
    "pole inside": (LFT(0.0, 1.0, 1.0, -0.5), 0),
    "pole at 0": (LFT(0.0, 1.0, 1.0, 0.0), 0),
    "pole at 1": (LFT(1.0, 0.0, -1.0, 1.0), 0),
    "square": (_Function(lambda x: x * x, 1), 1),
    "square root": (_Function(math.sqrt, 1), 1),
    "logarithm": (_Function(math.log, 1), 0),
    "not monotonic": (_Function(lambda x: (x - 0.5) ** 2, 0), 0),
    "good jump at 1": (_Function(lambda x: x if x < 1.0 else 2.0, 1), 1),
    "bad jump at 1": (_Function(lambda x: x if x < 1.0 else 0.5, 1), 0),
    "bad jump at 0": (_Function(lambda x: -x if x > 0.0 else -0.5, -1), 0),
}


@pytest.mark.parametrize("key", TRANSFORMATIONS)
def test_performance_ordering(key):
    transformation, expected = TRANSFORMATIONS[key]
    accuracy = RankingScore.getAccuracy()
    score = TRS(accuracy, transformation)
    assert score.inducesSamePerformanceOrdering() is (expected == 1)
    assert score.inducesInversePerformanceOrdering() is (expected == -1)

    # We compare with the orderings of some performances, including the extreme ones.
    performances = [
        TwoClassClassificationPerformance(a / 2, (1 - a) / 2, (1 - a) / 2, a / 2)
        for a in (0.0, 0.1, 0.3, 0.4, 0.6, 0.7, 0.9, 1.0)
    ]
    original = PerformanceOrderingInducedByOneScore(
        accuracy
    ).getRelationWorseOrEquivalent()
    transformed = PerformanceOrderingInducedByOneScore(
        score
    ).getRelationWorseOrEquivalent()
    pairs = [(p1, p2) for p1 in performances for p2 in performances]
    same = all(transformed(p1, p2) == original(p1, p2) for p1, p2 in pairs)
    inverse = all(transformed(p1, p2) == original(p2, p1) for p1, p2 in pairs)
    assert same is (expected == 1)
    assert inverse is (expected == -1)


def test_performance_ordering_of_getters():
    assert TRS.getCohenKappa(priorPos=0.3).inducesSamePerformanceOrdering()
    assert not TRS.getCohenKappa(priorPos=0.3).inducesInversePerformanceOrdering()
    assert TRS.getFalsePositiveRate().inducesInversePerformanceOrdering()
    assert not TRS.getFalsePositiveRate().inducesSamePerformanceOrdering()


def test_transformation_undefined():
    perfect = TwoClassClassificationPerformance(0.5, 0.0, 0.0, 0.5)
    odds = TRS(RankingScore.getAccuracy(), LFT(1.0, 0.0, -1.0, 1.0))
    assert math.isnan(odds(perfect))


def test_likelihood_ratios():
    nlr = TRS.getNegativeLikelihoodRatio(0.4)
    plr = TRS.getPositiveLikelihoodRatio(0.4)
    P = TwoClassClassificationPerformance

    # The constraint on the class priors is checked.
    for get in (TRS.getNegativeLikelihoodRatio, TRS.getPositiveLikelihoodRatio):
        with pytest.raises(ValueError, match="built for a prior"):
            get(0.4)(P(0.1, 0.2, 0.3, 0.4))
        for value in (0.0, 1.0):
            with pytest.raises(AssertionError):
                get(value)

    # The ratios are undefined when the denominator, either TNR or FPR, is zero.
    perfect = P(0.6, 0.0, 0.0, 0.4)
    assert nlr(perfect) == 0.0
    assert math.isnan(plr(perfect))
    worst = P(0.0, 0.6, 0.4, 0.0)
    assert math.isnan(nlr(worst))
    assert plr(worst) == 0.0
    assert not nlr.inducesInversePerformanceOrdering()
    assert not plr.inducesSamePerformanceOrdering()

    # Elsewhere, NLR and PLR induce the orderings of 1-NPV and PPV, respectively.
    performances = _draw("priorPos", 0.4)
    for score, original, sign in (
        (nlr, RankingScore.getNegativePredictiveValue(), -1),
        (plr, RankingScore.getPositivePredictiveValue(), 1),
    ):
        values = np.array([score(p) for p in performances])
        original_values = np.array([original(p) for p in performances])
        assert np.array_equal(np.argsort(values), np.argsort(sign * original_values))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "score",
    [
        TransformedRankingScore.getCohenKappa(priorPos=0.3),
        TransformedRankingScore.getYoudenJ(0.3),
        TransformedRankingScore.getErrorRate(),
        TransformedRankingScore.getFalsePositiveRate(),
        TransformedRankingScore.getPositiveLikelihoodRatio(0.3),
        TransformedRankingScore.getNegativeLikelihoodRatio(0.3),
        SkillScore.getAlpha(0.3),
        SkillScore.getPhi(0.3),
        # The reference value is 1: the skill is either -1 or undefined.
        SkillScore(
            RankingScore.getTrueNegativeRate().importance,
            ConstraintFixedClassPriors(0.3),
        ),
    ],
    ids=lambda score: score.name,
)
def test_draw_in_ROC(score):
    fig, ax = plt.subplots()
    score.drawInROC(fig, ax, priorPos=0.3, resolution=101)
    image = ax.images[0]
    vmin, vmax = image.get_clim()
    # The rows are for TPR, and the columns for FPR.
    for i, j in ((40, 10), (10, 40), (75, 50)):
        fpr, tpr = j / 100, i / 100
        performance = TwoClassClassificationPerformance(
            0.7 * (1.0 - fpr), 0.7 * fpr, 0.3 * (1.0 - tpr), 0.3 * tpr
        )
        expected = min(max(score(performance), vmin), vmax)
        assert math.isclose(image.get_array()[i, j], expected, abs_tol=1e-9)
    if isinstance(score, SkillScore):
        assert (vmin, vmax) == (-1.0, 1.0)
    plt.close(fig)


def test_draw_in_ROC_priors():
    fig, ax = plt.subplots()
    # The prior is given by the constraint of the score.
    SkillScore.getAlpha(0.3).drawInROC(fig, ax, resolution=11)
    assert "0.3" in ax.get_title()
    with pytest.raises(ValueError):
        SkillScore.getAlpha(0.3).drawInROC(fig, ax, priorPos=0.4)
    with pytest.raises(ValueError):
        TransformedRankingScore.getErrorRate().drawInROC(fig, ax)
    with pytest.raises(ValueError):
        TransformedRankingScore.getCohenKappa(ratePos=0.3).drawInROC(
            fig, ax, priorPos=0.3
        )
    plt.close(fig)
