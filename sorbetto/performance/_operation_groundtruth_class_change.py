# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ._linear_operation_on_two_class_classification_performances import (
    LinearOperationOnTwoClassClassificationPerformances,
)


class OperationGroundtruthClassChange(
    LinearOperationOnTwoClassClassificationPerformances
):
    r"""
    The operation :math:`change_{Y}` changes the ground-truth class: each negative sample
    becomes positive, and vice versa. The predicted class is unchanged. It transforms a
    performance :math:`P` into another performance :math:`P'`:

    * :math:`P'(\{tn\}) = P(\{fn\})`
    * :math:`P'(\{fp\}) = P(\{tp\})`
    * :math:`P'(\{fn\}) = P(\{tn\})`
    * :math:`P'(\{tp\}) = P(\{fp\})`

    The two class priors are exchanged, while the prediction rates are unchanged.

    **Link with the ranking scores.** For all importances :math:`I`,
    :math:`R_I \circ change_{Y} = 1 - R_{I'}`, where

    * :math:`I'(tn) = I(fn)`
    * :math:`I'(fp) = I(tp)`
    * :math:`I'(fn) = I(tn)`
    * :math:`I'(tp) = I(fp)`

    On the Tile, this flips the performance orderings around the falling diagonal, and
    inverts them: the inverse of the ordering that was at :math:`(a,b)` is moved to
    :math:`(1-b,1-a)`.

    See :cite:t:`Pierard2024TheTile-arxiv`, Section A.2.1 (Lemma 2).
    """

    _suffix = "ground-truth class changed"

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this operation. Defaults to None.
        """
        # Rows: output. Columns: input. Order: tn, fp, fn, tp.
        transition_matrix = np.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )
        LinearOperationOnTwoClassClassificationPerformances.__init__(
            self, transition_matrix, name
        )
        self._default_name = "ground-truth class change"

    def getInverse(self) -> "OperationGroundtruthClassChange":
        """
        Returns the inverse operation. This operation is its own inverse.

        Returns:
            OperationGroundtruthClassChange: The inverse operation.
        """
        return OperationGroundtruthClassChange()

    def __str__(self) -> str:
        return f"OperationGroundtruthClassChange(name={self.name})"
