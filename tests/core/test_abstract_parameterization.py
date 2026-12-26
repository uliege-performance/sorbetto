# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

"""
These tests check what is expected from all classes inheriting from
AbstractParameterization. New parameterizations should be added to the list below.
"""

import math
import random

import pytest

from sorbetto.importance import Importance
from sorbetto.parameterization import (
    AbstractParameterization,
    ParameterizationAdaptedToClassPriors,
    ParameterizationAdaptedToPredictionRates,
    ParameterizationDefault,
    ParameterizationFocused,
)
from sorbetto.ranking import RankingScore

PARAMETERIZATIONS = [
    ParameterizationDefault(),
    ParameterizationFocused(Importance(1.0, 2.0, 5.0, 3.0)),
    ParameterizationAdaptedToClassPriors(0.3),
    ParameterizationAdaptedToPredictionRates(0.3),
]


@pytest.mark.parametrize("parameterization", PARAMETERIZATIONS, ids=str)
def test_canonical_ranking_score(parameterization: AbstractParameterization):
    rng = random.Random(0)
    min_1, max_1 = parameterization.getBoundsParameter1()
    min_2, max_2 = parameterization.getBoundsParameter2()
    for _ in range(1000):
        param1 = rng.uniform(min_1, max_1)
        param2 = rng.uniform(min_2, max_2)
        rankingScore = parameterization.getCanonicalRankingScore(param1, param2)
        assert isinstance(rankingScore, RankingScore)
        importance = rankingScore.importance
        itn = importance.itn
        ifp = importance.ifp
        ifn = importance.ifn
        itp = importance.itp
        assert itn >= 0
        assert ifp >= 0
        assert ifn >= 0
        assert itp >= 0
        assert math.isclose(itn + itp, 1)
        assert math.isclose(ifp + ifn, 1)
        assert math.isclose(param1, parameterization.getValueParameter1(rankingScore))
        assert math.isclose(param2, parameterization.getValueParameter2(rankingScore))
