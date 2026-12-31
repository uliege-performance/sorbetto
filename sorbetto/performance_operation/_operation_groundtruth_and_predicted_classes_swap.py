# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ._linear_operation_on_two_class_classification_performances import (
    LinearOperationOnTwoClassClassificationPerformances,
)


class OperationGroundtruthAndPredictedClassesSwap(
    LinearOperationOnTwoClassClassificationPerformances
):
    r"""
    The operation :math:`swap_{Y\leftrightarrow\hat{Y}}` swaps the roles of the ground-truth
    class and of the predicted class. The confusion matrix is thus transposed. It
    transforms a performance :math:`P` into another performance :math:`P'`:

    * :math:`P'(\{tn\}) = P(\{tn\})`
    * :math:`P'(\{fp\}) = P(\{fn\})`
    * :math:`P'(\{fn\}) = P(\{fp\})`
    * :math:`P'(\{tp\}) = P(\{tp\})`

    The class priors become the prediction rates, and vice versa.

    **Link with the ranking scores.** For all importances :math:`I`,
    :math:`R_I \circ swap_{Y\leftrightarrow\hat{Y}} = R_{I'}`, where

    * :math:`I'(tn) = I(tn)`
    * :math:`I'(fp) = I(fn)`
    * :math:`I'(fn) = I(fp)`
    * :math:`I'(tp) = I(tp)`

    On the Tile, this mirrors the performance orderings vertically: the ordering that was
    at :math:`(a,b)` is moved to :math:`(a,1-b)`.

    See :cite:t:`Pierard2024TheTile-arxiv`, Section A.2.1 (Lemma 3).
    """

    _suffix = "ground-truth and predicted classes swapped"

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this operation. Defaults to None.
        """
        # Rows: output. Columns: input. Order: tn, fp, fn, tp.
        transition_matrix = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        LinearOperationOnTwoClassClassificationPerformances.__init__(
            self, transition_matrix, name
        )
        self._default_name = "ground-truth and predicted classes swap"

    def getInverse(self) -> "OperationGroundtruthAndPredictedClassesSwap":
        """
        Returns the inverse operation. This operation is its own inverse.

        Returns:
            OperationGroundtruthAndPredictedClassesSwap: The inverse operation.
        """
        return OperationGroundtruthAndPredictedClassesSwap()

    def __str__(self) -> str:
        return f"OperationGroundtruthAndPredictedClassesSwap(name={self.name})"
