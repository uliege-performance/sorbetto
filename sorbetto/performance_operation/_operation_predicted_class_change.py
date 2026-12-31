# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ._linear_operation_on_two_class_classification_performances import (
    LinearOperationOnTwoClassClassificationPerformances,
)


class OperationPredictedClassChange(
    LinearOperationOnTwoClassClassificationPerformances
):
    r"""
    The operation :math:`change_{\hat{Y}}` changes the predicted class: each negative
    prediction becomes positive, and vice versa. The ground-truth class is unchanged. It
    transforms a performance :math:`P` into another performance :math:`P'`:

    * :math:`P'(\{tn\}) = P(\{fp\})`
    * :math:`P'(\{fp\}) = P(\{tn\})`
    * :math:`P'(\{fn\}) = P(\{tp\})`
    * :math:`P'(\{tp\}) = P(\{fn\})`

    The class priors are unchanged, while the two prediction rates are exchanged.

    **Link with the ranking scores.** For all importances :math:`I`,
    :math:`R_I \circ change_{\hat{Y}} = 1 - R_{I'}`, where

    * :math:`I'(tn) = I(fp)`
    * :math:`I'(fp) = I(tn)`
    * :math:`I'(fn) = I(tp)`
    * :math:`I'(tp) = I(fn)`

    On the Tile, this flips the performance orderings around the rising diagonal, and
    inverts them: the inverse of the ordering that was at :math:`(a,b)` is moved to
    :math:`(b,a)`.

    See :cite:t:`Pierard2024TheTile-arxiv`, Section A.2.1 (Lemma 1).
    """

    _suffix = "predicted class changed"

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this operation. Defaults to None.
        """
        # Rows: output. Columns: input. Order: tn, fp, fn, tp.
        transition_matrix = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        LinearOperationOnTwoClassClassificationPerformances.__init__(
            self, transition_matrix, name
        )
        self._default_name = "predicted class change"

    def getInverse(self) -> "OperationPredictedClassChange":
        """
        Returns the inverse operation. This operation is its own inverse.

        Returns:
            OperationPredictedClassChange: The inverse operation.
        """
        return OperationPredictedClassChange()

    def __str__(self) -> str:
        return f"OperationPredictedClassChange(name={self.name})"
