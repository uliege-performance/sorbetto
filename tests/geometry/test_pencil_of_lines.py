# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import matplotlib.pyplot as plt
import pytest

from sorbetto.geometry import Line, PencilOfLines
from sorbetto.importance import ConstraintCanonical
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
)

PRIORS = ConstraintFixedClassPriors(0.3)
RATES = ConstraintFixedPredictionRates(0.3)
CANONICAL = ConstraintCanonical()


@pytest.mark.parametrize(
    "of_line_1, of_line_2, of_pencil, expected",
    [
        ([], [], [], []),
        ([PRIORS], [], [], [PRIORS]),
        ([], [], [CANONICAL], [CANONICAL]),
        # An assumption that is equal to another one is not repeated.
        ([PRIORS], [ConstraintFixedClassPriors(0.3)], [], [PRIORS]),
        ([PRIORS], [RATES], [CANONICAL], [CANONICAL, PRIORS, RATES]),
    ],
)
def test_line_of_pencil(of_line_1, of_line_2, of_pencil, expected):
    # The lines x=0 and y=1.
    line_1 = Line(1.0, 0.0, 0.0, "line 1", *of_line_1)
    line_2 = Line(0.0, 1.0, -1.0, "line 2", *of_line_2)
    pencil = PencilOfLines(line_1, line_2, "pencil", *of_pencil)

    line = pencil.getLine(2.0, 3.0)
    assert (line.a, line.b, line.c) == (2.0, 3.0, -3.0)
    assert line.name.startswith("line (2,3) of ")
    assert list(line.assumptions) == expected

    vertex = pencil.getVertex()
    assert (vertex.x, vertex.y) == (0.0, 1.0)
    # The assumptions of the vertex are those of the two lines.
    assert len(vertex.assumptions) == len([c for c in expected if c not in of_pencil])

    fig, ax = plt.subplots()
    pencil.draw(fig, ax, (0.0, 1.0, 0.0, 1.0))
    plt.close(fig)
