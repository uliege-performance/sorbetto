# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import (
    PerformanceOrderingInducedByOneScore,
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore


def _getPerformance(shift: float = 0.0, name: str | None = None):
    return TwoClassClassificationPerformance(0.4 + shift, 0.1 - shift, 0.1, 0.4, name)


def test_equality_is_exact():
    p = _getPerformance(name="p")
    assert p == _getPerformance(name="another name")
    assert not (p != _getPerformance(name="another name"))
    for shift in (1e-6, 1e-12, 1e-15):
        assert p != _getPerformance(shift)
        assert not (p == _getPerformance(shift))


def test_equality_with_other_types():
    p = _getPerformance()
    assert p != 0.4
    assert p != "p"
    assert p is not None and p != None  # noqa: E711


def test_is_close():
    p = _getPerformance()
    assert p.isClose(p, tol=0.0)
    assert p.isClose(_getPerformance(1e-12))
    assert not p.isClose(_getPerformance(1e-6))
    assert p.isClose(_getPerformance(1e-6), tol=1e-5)
    assert _getPerformance(1e-6).isClose(p, tol=1e-5)
    assert not p.isClose(_getPerformance(1e-12), tol=0.0)
    with pytest.raises(AssertionError):
        p.isClose(p, tol=-1.0)
    with pytest.raises(AssertionError):
        p.isClose(0.4)


def test_ordering_of_almost_equal_performances():
    """
    With a tolerance in the equality, these performances would be equivalent when they
    are consecutive, but not all of them: the ordering would not be transitive.
    """
    ordering = PerformanceOrderingInducedByOneScore(RankingScore.getAccuracy())
    preorder = ordering.getRelationWorseOrEquivalent()
    performances = [_getPerformance(i * 1e-6) for i in range(10)]
    for i, p1 in enumerate(performances):
        for j, p2 in enumerate(performances):
            assert preorder(p1, p2) == (i <= j)
