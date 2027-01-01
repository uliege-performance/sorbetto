# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sorbetto.performance import (
    PerformanceOrderingInducedByOneScore,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import Entity, RankingInducedByScore, RankingScore


def _getEntity(accuracy: float, name: str) -> Entity:
    satisfying = 0.5 * accuracy
    unsatisfying = 0.5 - satisfying
    performance = TwoClassClassificationPerformance(
        satisfying, unsatisfying, unsatisfying, satisfying
    )
    return Entity(performance, name=name)


def test_ranks_without_ties():
    # The entities are neither in increasing nor in decreasing order.
    entities = [_getEntity(0.75, "A"), _getEntity(0.25, "B"), _getEntity(0.5, "C")]
    ranking = RankingInducedByScore(entities, RankingScore.getAccuracy())
    for entity, rank in zip(entities, [1, 3, 2]):
        assert ranking.getMinRank(entity) == rank
        assert ranking.getMaxRank(entity) == rank
        assert ranking.getAvgRank(entity) == rank
        assert ranking.getStableRank(entity) == rank
        assert ranking.getEntitiesAtRank(rank) == [entity]


def test_ranks_with_ties():
    entities = [
        _getEntity(0.5, "A"),
        _getEntity(0.75, "B"),
        _getEntity(0.25, "C"),
        _getEntity(0.5, "D"),
    ]
    ranking = RankingInducedByScore(entities, RankingScore.getAccuracy())
    for entity, min_rank, max_rank in zip(entities, [2, 1, 4, 2], [3, 1, 4, 3]):
        assert ranking.getMinRank(entity) == min_rank
        assert ranking.getMaxRank(entity) == max_rank
        assert ranking.getAvgRank(entity) == 0.5 * (min_rank + max_rank)
        assert min_rank <= ranking.getStableRank(entity) <= max_rank


@pytest.mark.parametrize("seed", range(20))
def test_axiom_1(seed):
    """
    Check the bounds given in Axiom 1 of :cite:t:`Pierard2025Foundations`, for the ranks
    of a single entity, as well as their consistency with the ranks of all entities.
    """
    rng = np.random.default_rng(seed)
    score = RankingScore.getF(beta=1.0)
    entities = []
    for i in range(8):
        # Small integers, in order to have ties.
        counts = rng.integers(1, 4, 4)
        ptn, pfp, pfn, ptp = (float(p) for p in counts / counts.sum())
        performance = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp)
        entities.append(Entity(performance, name=str(i)))
    ranking = RankingInducedByScore(entities, score)

    values = [score(entity.performance) for entity in entities]
    for i, entity in enumerate(entities):
        min_rank = 1 + sum(values[i] < value for value in values)
        max_rank = sum(values[i] <= value for value in values)
        assert ranking.getMinRank(entity) == min_rank
        assert ranking.getMaxRank(entity) == max_rank
        assert min_rank <= ranking.getStableRank(entity) <= max_rank
        assert ranking.getMinRank(entity) == ranking.getAllMinRanks()[i]
        assert ranking.getMaxRank(entity) == ranking.getAllMaxRanks()[i]
        assert ranking.getAvgRank(entity) == ranking.getAllAvgRanks()[i]
        assert ranking.getStableRank(entity) == ranking.getAllStableRanks()[i]


def test_constructor_checks_arguments():
    entities = [_getEntity(0.75, "A"), _getEntity(0.25, "B")]
    score = RankingScore.getAccuracy()

    assert RankingInducedByScore(entities, score, "my ranking").name == "my ranking"
    assert list(RankingInducedByScore(tuple(entities), score).getAllMinRanks()) == [
        1,
        2,
    ]

    with pytest.raises(AssertionError):
        RankingInducedByScore(set(entities), score)
    with pytest.raises(AssertionError):
        RankingInducedByScore((entity for entity in entities), score)
    with pytest.raises(AssertionError):
        RankingInducedByScore([entity.performance for entity in entities], score)
    with pytest.raises(AssertionError):
        RankingInducedByScore(entities, lambda performance: 0.5)
    with pytest.raises(AssertionError):
        RankingInducedByScore(entities, score, 3)


def test_undefined_scores():
    # The example given in the documentation.
    a = Entity(TwoClassClassificationPerformance(0.9, 0.0, 0.1, 0.0), name="A")
    b = Entity(TwoClassClassificationPerformance(0.5, 0.0, 0.1, 0.4), name="B")
    c = Entity(TwoClassClassificationPerformance(0.4, 0.3, 0.1, 0.2), name="C")
    ranking = RankingInducedByScore(
        [a, b, c], RankingScore.getPositivePredictiveValue()
    )
    assert np.isnan(ranking.values[0])
    assert list(ranking.getAllMinRanks()) == [1, 1, 2]
    assert list(ranking.getAllMaxRanks()) == [1, 1, 2]
    assert list(ranking.getAllStableRanks()) == [1, 1, 2]
    assert ranking.getEntitiesAtRank(1) == [a, b]
    assert ranking.getEntitiesAtRank(2) == [c]
    assert ranking.getEntitiesAtRank(3) == []


@pytest.mark.parametrize("seed", range(30))
def test_axiom_1_with_undefined_scores(seed):
    """
    Check the bounds given in Axiom 1 of :cite:t:`Pierard2025Foundations`, computed directly
    from the performance ordering, with performances for which the score can be undefined.
    """
    rng = np.random.default_rng(seed)
    score = RankingScore.getPositivePredictiveValue()
    ordering = PerformanceOrderingInducedByOneScore(score)
    preorder = ordering.getRelationWorseOrEquivalent()
    entities = []
    for i in range(12):
        # Small integers, in order to have equal values and equal performances.
        ptn, pfp, pfn, ptp = (int(x) for x in rng.integers(1, 3, 4))
        if rng.random() < 0.5:
            pfp = ptp = 0  # the score is undefined
        total = ptn + pfp + pfn + ptp
        performance = TwoClassClassificationPerformance(
            ptn / total, pfp / total, pfn / total, ptp / total
        )
        entities.append(Entity(performance, name=str(i)))
    ranking = RankingInducedByScore(entities, score)
    stable_ranks = ranking.getAllStableRanks()

    for i, e1 in enumerate(entities):
        p1 = e1.performance
        performances = [e2.performance for e2 in entities]
        min_rank = 1 + sum(
            preorder(p1, p2) and not preorder(p2, p1) for p2 in performances
        )
        max_rank = sum(preorder(p1, p2) for p2 in performances)
        assert ranking.getMinRank(e1) == ranking.getAllMinRanks()[i] == min_rank
        assert ranking.getMaxRank(e1) == ranking.getAllMaxRanks()[i] == max_rank
        assert ranking.getStableRank(e1) == stable_ranks[i]
        assert min_rank <= stable_ranks[i] <= max_rank
        # Equivalent entities have different stable ranks.
        for j, p2 in enumerate(performances):
            if i != j and preorder(p1, p2) and preorder(p2, p1):
                assert stable_ranks[i] != stable_ranks[j]

    # The other entities are ranked as if those with undefined scores were not there.
    defined = [e for e, v in zip(entities, ranking.values) if not np.isnan(v)]
    ranking_defined = RankingInducedByScore(defined, score)
    for entity in defined:
        assert ranking.getMinRank(entity) == ranking_defined.getMinRank(entity)
        assert ranking.getMaxRank(entity) == ranking_defined.getMaxRank(entity)
        assert ranking.getStableRank(entity) == ranking_defined.getStableRank(entity)


@pytest.mark.parametrize("num_defined", [0, 1, 3])
@pytest.mark.parametrize("num_undefined", [0, 1, 2])
def test_draw(num_defined, num_undefined):
    undefined = TwoClassClassificationPerformance(0.9, 0.0, 0.1, 0.0)
    entities = [Entity(undefined, name=f"U{i}") for i in range(num_undefined)]
    entities += [_getEntity(0.25 * (i + 1), f"D{i}") for i in range(num_defined)]
    ranking = RankingInducedByScore(entities, RankingScore.getPositivePredictiveValue())
    fig, ax = ranking.draw()
    texts = [text.get_text() for text in ax.texts]
    plt.close(fig)
    assert sum("(undefined)" in text for text in texts) == num_undefined
    assert not any("nan" in text for text in texts)
    for entity in entities:
        assert sum(text.startswith(entity.name + " (") for text in texts) == 1
