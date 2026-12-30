# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math
import random

from sorbetto.geometry import PencilOfLines, Ruler
from sorbetto.math import LinearFractionalTransformationTwoVariables


def _drawTransformation(rng: random.Random):
    # The denominator is positive on the unit square.
    a, b, c = [rng.uniform(-1.0, 1.0) for _ in range(3)]
    d, e, f = [rng.uniform(0.1, 1.0) for _ in range(3)]
    return LinearFractionalTransformationTwoVariables(a, b, c, d, e, f)


def test_pencil_of_lines():
    rng = random.Random(0)
    for _ in range(100):
        transformation = _drawTransformation(rng)
        pencil = PencilOfLines.fromLinearFractionalTransformation(
            transformation, "my pencil"
        )
        assert isinstance(pencil, PencilOfLines)
        assert pencil.name == "my pencil"
        # Any point is on the line corresponding to the value taken at this point.
        x, y = rng.random(), rng.random()
        value = transformation(x, y)
        line = pencil.getLine(1.0 - value, value)
        assert math.isclose(line.a * x + line.b * y + line.c, 0.0, abs_tol=1e-12)


def test_ruler():
    rng = random.Random(1)
    for _ in range(100):
        transformation = _drawTransformation(rng)
        x, y = rng.random(), rng.random()
        ruler = Ruler.fromLinearFractionalTransformation(
            transformation, x, y, 0.0, 1.0, name="my ruler"
        )
        assert isinstance(ruler, Ruler)
        assert ruler.name == "my ruler"
        for value in (0.0, 0.3, 1.0):
            # The function takes, at the position of a tick, the value of this tick.
            point = ruler.getTickPosition(value)
            assert math.isclose(transformation(point.x, point.y), value, abs_tol=1e-9)
