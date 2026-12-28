# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ._abstract_operation_on_two_class_classification_performances import (
    AbstractOperationOnTwoClassClassificationPerformances,
    PerformanceOrFiniteSet,
)
from ._finite_set_of_two_class_classification_performances import (
    FiniteSetOfTwoClassClassificationPerformances,
)
from ._two_class_classification_performance import TwoClassClassificationPerformance


class LinearOperationOnTwoClassClassificationPerformances(
    AbstractOperationOnTwoClassClassificationPerformances
):
    r"""
    A *linear operation* transforms a performance :math:`P` into another performance
    :math:`P'` by multiplying the vector of the elementary probabilities by a
    :math:`4\times4` matrix :math:`M`, called the *transition matrix*:

    .. math::
        \begin{pmatrix}
            P'(\{tn\}) \\ P'(\{fp\}) \\ P'(\{fn\}) \\ P'(\{tp\})
        \end{pmatrix}
        = M
        \begin{pmatrix}
            P(\{tn\}) \\ P(\{fp\}) \\ P(\{fn\}) \\ P(\{tp\})
        \end{pmatrix}

    The rows of :math:`M` correspond to the output and its columns to the input, both in the
    order :math:`tn`, :math:`fp`, :math:`fn`, :math:`tp`. All the elements are non-negative,
    and the sum of each column is 1. These conditions are necessary and sufficient for
    :math:`P'` to be a performance for all :math:`P`. The operation is thus never undefined.

    **Interpretation in terms of a random experiment.** Consider a random experiment whose
    outcome is either :math:`tn`, :math:`fp`, :math:`fn`, or :math:`tp`, and is distributed
    according to :math:`P`. When the outcome is the one of column :math:`j`, it is replaced
    by the one of row :math:`i` with the probability :math:`M_{i,j}`. The final outcome is
    distributed according to :math:`P'`. This is one step of a Markov chain. Note that many
    texts on this topic use the transpose of :math:`M`, in which the sum of each row is 1.

    **Example.** If the predicted class is flipped at random, with a probability
    :math:`\epsilon`, independently of everything else, then

    .. math::
        M = \begin{pmatrix}
            1-\epsilon & \epsilon & 0 & 0 \\
            \epsilon & 1-\epsilon & 0 & 0 \\
            0 & 0 & 1-\epsilon & \epsilon \\
            0 & 0 & \epsilon & 1-\epsilon
        \end{pmatrix}

    **Difference with the filtering.** In a filtering
    (:class:`sorbetto.performance.OperationFiltering`), the outcomes are kept or discarded,
    but never replaced by other ones. As the probabilities are then divided by their sum, a
    filtering is not a linear operation in general.
    """

    # What is added, between parentheses, to the names of the transformed performances and
    # finite sets. The children of this class can override it.
    _suffix = "transformed"

    def __init__(self, transition_matrix: np.ndarray, name: str | None = None):
        r"""
        Args:
            transition_matrix (np.ndarray): The transition matrix :math:`M`, of shape
                (4, 4). The element `transition_matrix[i, j]` is the probability of the
                transition from the outcome `j` to the outcome `i`, in the order tn, fp,
                fn, tp. The array is copied.
            name (str | None, optional): The name of this operation. Defaults to None.

        Raises:
            TypeError: if `transition_matrix` is not an array of real numbers.
            ValueError: if the shape is not (4, 4), if an element is negative or not
                finite, or if the sum of a column is not 1.
        """
        if not isinstance(transition_matrix, np.ndarray):
            raise TypeError(
                f"transition_matrix must be a numpy array, got {type(transition_matrix)}"
            )
        if transition_matrix.dtype.kind not in "iuf":
            raise TypeError(
                f"transition_matrix must contain real numbers, got {transition_matrix.dtype}"
            )
        if transition_matrix.shape != (4, 4):
            raise ValueError(
                f"transition_matrix must have the shape (4, 4), got {transition_matrix.shape}"
            )
        # This condition also rejects NaN. Infinite values are rejected with the sums.
        if not np.all(transition_matrix >= 0):
            raise ValueError(
                f"All elements of transition_matrix must be non-negative, got {transition_matrix}"
            )

        transition_matrix = transition_matrix.astype(float)  # This makes a copy.
        sums = transition_matrix.sum(axis=0)
        if not np.allclose(sums, 1.0, rtol=0.0, atol=1e-8):
            raise ValueError(
                f"The sum of each column of transition_matrix must be 1, got {sums}"
            )

        transition_matrix.flags.writeable = False
        self._transition_matrix = transition_matrix

        AbstractOperationOnTwoClassClassificationPerformances.__init__(
            self, "linear operation", name
        )

    @property
    def transition_matrix(self) -> np.ndarray:
        """
        The transition matrix, :math:`M`. This array is read-only.
        """
        return self._transition_matrix

    def __call__(self, performance: PerformanceOrFiniteSet) -> PerformanceOrFiniteSet:
        """
        Applies the linear operation to a performance, or to all the performances of a
        finite set.

        Args:
            performance (TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances):
                The performance, :math:`P`, or the finite set of performances.

        Raises:
            TypeError: if `performance` is neither a TwoClassClassificationPerformance nor
                a FiniteSetOfTwoClassClassificationPerformances.

        Returns:
            TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances:
                The new performance, :math:`P'`, or the finite set of the new
                performances, in the same order.
        """
        if isinstance(performance, FiniteSetOfTwoClassClassificationPerformances):
            return self._applyToFiniteSet(performance, self._suffix)
        if not isinstance(performance, TwoClassClassificationPerformance):
            raise TypeError(
                "performance must be an instance of TwoClassClassificationPerformance or "
                "FiniteSetOfTwoClassClassificationPerformances, "
                f"got {type(performance)}"
            )

        probabilities = self._transition_matrix @ performance.getMassFunction()
        # In theory, the sum is 1. In practice, the small differences that are tolerated for
        # the columns of the matrix and for the performance could accumulate.
        probabilities = probabilities / probabilities.sum()
        ptn, pfp, pfn, ptp = probabilities.tolist()
        return TwoClassClassificationPerformance(
            ptn, pfp, pfn, ptp, name=f"{performance.name} ({self._suffix})"
        )

    def getInverse(self) -> "LinearOperationOnTwoClassClassificationPerformances":
        r"""
        Returns the inverse operation. It exists only if this operation permutes the
        elementary probabilities.

        In all other cases, either the matrix :math:`M` is singular, or :math:`M^{-1}` has
        negative elements. In the latter case, :math:`M^{-1}` gives back the initial
        performance, but it does not transform all performances into performances. So, it is
        not a linear operation as defined in this class.

        Raises:
            ValueError: if this operation is not a permutation of the elementary
                probabilities.

        Returns:
            LinearOperationOnTwoClassClassificationPerformances: The inverse operation,
                whose transition matrix is :math:`M^{-1}`.
        """
        # A non-negative matrix has a non-negative inverse if and only if there is exactly one
        # non-zero element in each row and in each column. As the sum of each column is 1,
        # these elements are equal to 1. The matrix is thus a permutation matrix, and its
        # inverse is its transpose.
        is_non_zero = self._transition_matrix != 0.0
        if not (
            np.all(is_non_zero.sum(axis=0) == 1)
            and np.all(is_non_zero.sum(axis=1) == 1)
        ):
            raise ValueError(
                "The linear operation is not invertible, because its transition matrix is not a "
                f"permutation matrix: {self._transition_matrix.tolist()}."
            )
        return LinearOperationOnTwoClassClassificationPerformances(
            self._transition_matrix.T
        )

    def __eq__(self, other) -> bool:
        """
        Tests if two linear operations are equal, that is if they transform all performances
        in the same way. This is the case if and only if their transition matrices are
        equal. The names of the operations are ignored, as well as their classes: an
        operation of a child class is equal to the one built directly from its matrix.

        There is no tolerance, as for the equality between performances (see
        :class:`sorbetto.performance.TwoClassClassificationPerformance`). Two operations that
        are equal in theory can thus be different because of rounding errors.

        Args:
            other: the object to compare with this operation.

        Returns:
            bool: True if the operations are equal, False otherwise.
        """
        if not isinstance(other, LinearOperationOnTwoClassClassificationPerformances):
            return NotImplemented
        return np.array_equal(self._transition_matrix, other._transition_matrix)

    def __hash__(self) -> int:
        # Python removes the default hash of the classes that define `__eq__`. This one is
        # consistent with `__eq__`. It cannot change, as the matrix is read-only.
        return hash(tuple(self._transition_matrix.ravel().tolist()))

    def __str__(self) -> str:
        return (
            f"LinearOperationOnTwoClassClassificationPerformances(name={self.name}, "
            f"transition_matrix={self._transition_matrix.tolist()})"
        )
