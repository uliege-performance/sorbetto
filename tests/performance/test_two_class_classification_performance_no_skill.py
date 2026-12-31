# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sorbetto.performance import TwoClassClassificationPerformance


@pytest.mark.parametrize(
    "probabilities, position",
    [
        pytest.param((0.4, 0.1, 0.2, 0.3), "above", id="above"),
        pytest.param((0.1, 0.4, 0.3, 0.2), "below", id="below"),
        pytest.param((0.12, 0.28, 0.18, 0.42), "no-skill", id="independent classes"),
        pytest.param((0.0, 0.0, 0.3, 0.7), "no-skill", id="priorNeg=0"),
        pytest.param((0.6, 0.4, 0.0, 0.0), "no-skill", id="priorPos=0"),
        pytest.param((0.0, 0.3, 0.0, 0.7), "no-skill", id="rateNeg=0"),
        pytest.param((0.6, 0.0, 0.4, 0.0), "no-skill", id="ratePos=0"),
        pytest.param((1.0, 0.0, 0.0, 0.0), "no-skill", id="only tn"),
        pytest.param((0.0, 1.0, 0.0, 0.0), "no-skill", id="only fp"),
        pytest.param((0.0, 0.0, 1.0, 0.0), "no-skill", id="only fn"),
        pytest.param((0.0, 0.0, 0.0, 1.0), "no-skill", id="only tp"),
    ],
)
def test_position_with_respect_to_no_skills(probabilities, position):
    performance = TwoClassClassificationPerformance(*probabilities)
    assert performance.isNonInformative() is (position == "no-skill")
    assert performance.isAboveNonInformatives() is (position == "above")
    assert performance.isBelowNonInformatives() is (position == "below")
