# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import (
    PerformanceOrderingInducedByOneScore,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore

LOW = TwoClassClassificationPerformance(0.25, 0.25, 0.25, 0.25)
HIGH = TwoClassClassificationPerformance(0.5, 0.125, 0.125, 0.25)
# Same accuracy as HIGH.
HIGH_BIS = TwoClassClassificationPerformance(0.25, 0.125, 0.125, 0.5)


@pytest.mark.parametrize(
    "p1, p2, worse, equivalent, better",
    [
        pytest.param(LOW, HIGH, True, False, False, id="worse"),
        pytest.param(HIGH, HIGH_BIS, False, True, False, id="equivalent"),
        pytest.param(HIGH, LOW, False, False, True, id="better"),
    ],
)
def test_relations(p1, p2, worse, equivalent, better):
    ordering = PerformanceOrderingInducedByOneScore(RankingScore.getAccuracy())
    assert ordering.getRelationWorse()(p1, p2) == worse
    assert ordering.getRelationEquivalent()(p1, p2) == equivalent
    assert ordering.getRelationBetter()(p1, p2) == better
    assert ordering.getRelationWorseOrEquivalent()(p1, p2) == (worse or equivalent)
    assert ordering.getRelationBetterOrEquivalent()(p1, p2) == (better or equivalent)
    assert ordering.getRelationComparable()(p1, p2)
    assert not ordering.getRelationIncomparable()(p1, p2)
