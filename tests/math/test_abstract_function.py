# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from sorbetto.core import Named
from sorbetto.math import AbstractFunction


class _Square(AbstractFunction):
    def __init__(self, name: str | None = None):
        AbstractFunction.__init__(self, "square", name)

    def __call__(self, x: float) -> float:
        return x * x

    def isIncreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        return low >= 0.0

    def isDecreasing(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        return hi <= 0.0

    def isStrictlyIncreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        return low >= 0.0

    def isStrictlyDecreasing(
        self, low: float = -math.inf, hi: float = math.inf
    ) -> bool:
        return hi <= 0.0

    def isContinuous(self, low: float = -math.inf, hi: float = math.inf) -> bool:
        return True


def test_abstract_methods():
    assert AbstractFunction.__abstractmethods__ == {
        "__call__",
        "isIncreasing",
        "isDecreasing",
        "isStrictlyIncreasing",
        "isStrictlyDecreasing",
        "isContinuous",
    }
    with pytest.raises(TypeError):
        AbstractFunction("name")  # type: ignore


def test_child_class():
    function = _Square()
    assert isinstance(function, Named)
    assert function.name == "square"
    assert _Square("my name").name == "my name"
    assert function(3.0) == 9.0
    assert not function.isIncreasing()
    assert not function.isDecreasing()
    assert function.isIncreasing(low=0.0)
    assert function.isDecreasing(hi=0.0)
    assert not function.isConstant()
    assert not function.isConstant(low=0.0)
    assert not function.isStrictlyIncreasing()
    assert not function.isStrictlyDecreasing()
    assert function.isStrictlyIncreasing(low=0.0)
    assert function.isStrictlyDecreasing(hi=0.0)
    assert not function.isMonotonic()
    assert not function.isStrictlyMonotonic()
    for low, hi in ((0.0, math.inf), (-math.inf, 0.0)):
        assert function.isMonotonic(low, hi)
        assert function.isStrictlyMonotonic(low, hi)
    assert function.isContinuous()
