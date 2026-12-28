# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from ._abstract_operation_on_two_class_classification_performances import (
    AbstractOperationOnTwoClassClassificationPerformances,
    PerformanceOrFiniteSet,
)
from ._finite_set_of_two_class_classification_performances import (
    FiniteSetOfTwoClassClassificationPerformances,
)
from ._two_class_classification_performance import TwoClassClassificationPerformance

if TYPE_CHECKING:
    # The package `sorbetto.importance` imports `sorbetto.performance`. So, importing it
    # here at runtime would create a cycle.
    from sorbetto.importance import Importance


class OperationFiltering(AbstractOperationOnTwoClassClassificationPerformances):
    r"""
    The *filtering* operation, :math:`filter_I`, transforms a performance :math:`P` into
    another performance :math:`P'`, based on an importance :math:`I`.

    **Interpretation in terms of a random experiment.** Consider a random experiment whose
    outcome is either :math:`tn`, :math:`fp`, :math:`fn`, or :math:`tp`, and is distributed
    according to :math:`P`. For example, one draws an input at random, gives it to a
    classifier, and compares the predicted class with the ground-truth class. Filtering
    the outcomes consists in doing the following:

    1. Run the experiment. Let :math:`\omega` be its outcome.
    2. With the probability :math:`\frac{I(\omega)}{I(tn)+I(fp)+I(fn)+I(tp)}`, stop here:
       the outcome is :math:`\omega`.
    3. Otherwise, forget this outcome and restart from step 1.

    The final outcome is distributed according to :math:`P'=filter_I(P)`. Compared to
    :math:`P`, the outcomes that are the most important are thus over-represented, and those
    whose importance is zero never occur. The result is

    .. math::
        P'(\{\omega\}) = \frac{ I(\omega) P(\{\omega\}) }{ E_P[I] }
        \qquad \forall \omega \in \{tn,fp,fn,tp\}

    with

    .. math::
        E_P[I] = I(tn) P(\{tn\}) + I(fp) P(\{fp\}) + I(fn) P(\{fn\}) + I(tp) P(\{tp\})

    Multiplying the importance by a strictly positive constant does not change the
    operation.

    **When it is undefined.** If :math:`E_P[I]=0`, all the outcomes that can occur have a
    zero importance. The procedure described above then never ends, and :math:`filter_I(P)`
    is undefined.

    **Link with the ranking scores.** The value of the ranking score :math:`R_I` for the
    performance :math:`P` is the accuracy of :math:`filter_I(P)`, that is the
    probability that the final outcome is satisfying (:math:`tn` or :math:`tp`):

    .. math::
        R_I(P) = P'(\{tn,tp\})

    Both are defined for the same performances.

    See :cite:t:`Pierard2025Foundations`, Section 4.3, Property 1.
    """

    def __init__(self, importance: "Importance", name: str | None = None):
        """
        Args:
            importance (Importance): The importance, :math:`I`.
            name (str | None, optional): The name of this operation. Defaults to None.

        Raises:
            TypeError: if `importance` is not an Importance.
        """
        # Imported here to avoid a cycle, see above.
        from sorbetto.importance import Importance

        if not isinstance(importance, Importance):
            raise TypeError(
                f"importance must be an instance of Importance, got {type(importance)}"
            )
        self._importance = importance

        AbstractOperationOnTwoClassClassificationPerformances.__init__(
            self, "filtering", name
        )

    @property
    def importance(self) -> "Importance":
        """
        The importance, :math:`I`.
        """
        return self._importance

    def __call__(self, performance: PerformanceOrFiniteSet) -> PerformanceOrFiniteSet:
        """
        Applies the filtering operation to a performance, or to all the performances of a
        finite set.

        Args:
            performance (TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances):
                The performance, :math:`P`, or the finite set of performances.

        Raises:
            TypeError: if `performance` is neither a TwoClassClassificationPerformance nor
                a FiniteSetOfTwoClassClassificationPerformances.
            ValueError: if the operation is undefined for this performance, that is if
                :math:`E_P[I]=0`, or for at least one performance of the set.

        Returns:
            TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances:
                The new performance, :math:`filter_I(P)`, or the finite set of the new
                performances, in the same order.
        """
        if isinstance(performance, FiniteSetOfTwoClassClassificationPerformances):
            return self._applyToFiniteSet(performance, "filtered")
        if not isinstance(performance, TwoClassClassificationPerformance):
            raise TypeError(
                "performance must be an instance of TwoClassClassificationPerformance or "
                "FiniteSetOfTwoClassClassificationPerformances, "
                f"got {type(performance)}"
            )

        tn = self._importance.itn * performance.ptn
        fp = self._importance.ifp * performance.pfp
        fn = self._importance.ifn * performance.pfn
        tp = self._importance.itp * performance.ptp

        expected_importance = tn + fp + fn + tp
        if expected_importance == 0.0:
            raise ValueError(
                f"The filtering operation is undefined for the performance {performance}, "
                "because all the outcomes that can occur have a zero importance "
                f"({self._importance})."
            )

        return TwoClassClassificationPerformance(
            tn / expected_importance,
            fp / expected_importance,
            fn / expected_importance,
            tp / expected_importance,
            name=f"{performance.name} (filtered)",
        )

    def getInverse(self) -> "OperationFiltering":
        r"""
        Returns the inverse operation. It is the filtering based on the importance
        :math:`\frac{1}{I}`.

        Raises:
            ValueError: if one of the importance values is zero. In this case, some outcomes
                are always removed by the filtering, and their initial probability cannot
                be recovered.

        Returns:
            OperationFiltering: The inverse operation, :math:`filter_{1/I}`.
        """
        # Imported here to avoid a cycle, see above.
        from sorbetto.importance import Importance

        itn = self._importance.itn
        ifp = self._importance.ifp
        ifn = self._importance.ifn
        itp = self._importance.itp

        if min(itn, ifp, ifn, itp) == 0.0:
            raise ValueError(
                "The filtering operation is not invertible, because at least one importance "
                f"value is zero ({self._importance})."
            )

        # The filtering does not depend on the scale of the importance. This scale is such
        # that all values are at least 1, as `Importance` rejects the very small ones.
        scale = max(itn, ifp, ifn, itp)
        return OperationFiltering(
            Importance(scale / itn, scale / ifp, scale / ifn, scale / itp)
        )

    def __str__(self) -> str:
        return f"OperationFiltering(name={self.name}, importance={self._importance})"
