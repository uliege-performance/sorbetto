# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ._linear_operation_on_two_class_classification_performances import (
    LinearOperationOnTwoClassClassificationPerformances,
)


class OperationClassesSwap(LinearOperationOnTwoClassClassificationPerformances):
    r"""
    The operation :math:`swap_{-\leftrightarrow+}` swaps the negative and the positive
    classes, for both the ground truth and the prediction. In other words, the class that
    was called negative is now called positive, and vice versa. It transforms a performance
    :math:`P` into another performance :math:`P'`:

    * :math:`P'(\{tn\}) = P(\{tp\})`
    * :math:`P'(\{fp\}) = P(\{fn\})`
    * :math:`P'(\{fn\}) = P(\{fp\})`
    * :math:`P'(\{tp\}) = P(\{tn\})`

    The two class priors are exchanged, and so are the two prediction rates. This operation
    is the composition, in any order, of
    :class:`sorbetto.performance_operation.OperationGroundtruthClassChange` and
    :class:`sorbetto.performance_operation.OperationPredictedClassChange`.

    **Link with the ranking scores.** For all importances :math:`I`,
    :math:`R_I \circ swap_{-\leftrightarrow+} = R_{I'}`, where

    * :math:`I'(tn) = I(tp)`
    * :math:`I'(fp) = I(fn)`
    * :math:`I'(fn) = I(fp)`
    * :math:`I'(tp) = I(tn)`

    On the Tile, this applies a central symmetry to the performance orderings: the ordering
    that was at :math:`(a,b)` is moved to :math:`(1-a,1-b)`.

    See :cite:t:`Pierard2024TheTile-arxiv`, Section A.2.1 (Lemma 4).
    """

    _suffix = "classes swapped"

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this operation. Defaults to None.
        """
        # Rows: output. Columns: input. Order: tn, fp, fn, tp.
        transition_matrix = np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        )
        LinearOperationOnTwoClassClassificationPerformances.__init__(
            self, transition_matrix, name
        )
        self._default_name = "classes swap"

    def getInverse(self) -> "OperationClassesSwap":
        """
        Returns the inverse operation. This operation is its own inverse.

        Returns:
            OperationClassesSwap: The inverse operation.
        """
        return OperationClassesSwap()

    def __str__(self) -> str:
        return f"OperationClassesSwap(name={self.name})"
