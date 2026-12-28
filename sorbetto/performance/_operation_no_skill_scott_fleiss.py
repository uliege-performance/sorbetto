# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from ._abstract_operation_on_two_class_classification_performances import (
    AbstractOperationOnTwoClassClassificationPerformances,
    PerformanceOrFiniteSet,
)
from ._finite_set_of_two_class_classification_performances import (
    FiniteSetOfTwoClassClassificationPerformances,
)
from ._two_class_classification_performance import TwoClassClassificationPerformance


class OperationNoSkillScottFleiss(
    AbstractOperationOnTwoClassClassificationPerformances
):
    r"""
    The operation :math:`noskill` transforms a performance :math:`P`, with the class priors
    :math:`(\pi_-,\pi_+)` and the prediction rates :math:`(\tau_-,\tau_+)`, into the no-skill
    performance :math:`P'` whose class priors and prediction rates are both equal to the
    means :math:`q_-=\frac{\pi_-+\tau_-}{2}` and :math:`q_+=\frac{\pi_++\tau_+}{2}`. The
    elementary probabilities are

    * :math:`P'(\{tn\}) = q_-^2`
    * :math:`P'(\{fp\}) = q_- q_+`
    * :math:`P'(\{fn\}) = q_+ q_-`
    * :math:`P'(\{tp\}) = q_+^2`

    **Interpretation in terms of a random experiment.** Consider a random experiment whose
    outcome is either :math:`tn`, :math:`fp`, :math:`fn`, or :math:`tp`, and is distributed
    according to :math:`P`. This experiment is run twice, independently. For each run, a
    fair coin is tossed to select either the ground-truth class or the predicted class. The
    final outcome is given by the class selected in the first run, used as ground truth, and
    the class selected in the second one, used as prediction. It is distributed according to
    :math:`P'`.

    **Link with Scott's pi and Fleiss's kappa.** This operation gives what
    :cite:t:`Scott1955Reliability` and :cite:t:`Fleiss1971Measuring` consider as achievable
    by chance. In the case of two-class classification, Scott's :math:`\pi` and Fleiss's
    :math:`\kappa` are the same score. With the accuracy :math:`A`, it is given by

    .. math::
        \frac{ A - A \circ noskill }{ 1 - A \circ noskill }

    **Difference with Cohen.** In :class:`sorbetto.performance.OperationNoSkillCohen`, the
    class priors and the prediction rates are unchanged. The two operations give the same
    result if and only if the class priors of :math:`P` are equal to its prediction rates,
    that is if :math:`P(\{fp\})=P(\{fn\})`.

    **Properties.**

    * The operation is defined for all performances.
    * The no-skill performances whose class priors are equal to the prediction rates are
      unchanged, but not the other ones. Applying the operation twice is the same as applying
      it once.
    * It is not a linear operation, as the elementary probabilities of :math:`P'` are
      quadratic functions of those of :math:`P`.
    * It is not invertible, as all the performances with the same means :math:`q_-` and
      :math:`q_+` are transformed into the same one.

    See :cite:t:`Pierard2024TheTile-arxiv`.
    """

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this operation. Defaults to None.
        """
        AbstractOperationOnTwoClassClassificationPerformances.__init__(
            self, "no-skill (Scott and Fleiss)", name
        )

    def __call__(self, performance: PerformanceOrFiniteSet) -> PerformanceOrFiniteSet:
        """
        Applies the no-skill operation to a performance, or to all the performances of a
        finite set.

        Args:
            performance (TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances):
                The performance, :math:`P`, or the finite set of performances.

        Raises:
            TypeError: if `performance` is neither a TwoClassClassificationPerformance nor
                a FiniteSetOfTwoClassClassificationPerformances.

        Returns:
            TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances:
                The no-skill performance, :math:`P'`, or the finite set of the no-skill
                performances, in the same order.
        """
        if isinstance(performance, FiniteSetOfTwoClassClassificationPerformances):
            return self._applyToFiniteSet(performance, "no-skill Scott-Fleiss")
        if not isinstance(performance, TwoClassClassificationPerformance):
            raise TypeError(
                "performance must be an instance of TwoClassClassificationPerformance or "
                "FiniteSetOfTwoClassClassificationPerformances, "
                f"got {type(performance)}"
            )

        proba_neg = 0.5 * (performance._prior_neg() + performance._rate_neg())
        proba_pos = 0.5 * (performance._prior_pos() + performance._rate_pos())

        return TwoClassClassificationPerformance(
            proba_neg * proba_neg,
            proba_neg * proba_pos,
            proba_pos * proba_neg,
            proba_pos * proba_pos,
            name=f"{performance.name} (no-skill Scott-Fleiss)",
        )

    def getInverse(self) -> AbstractOperationOnTwoClassClassificationPerformances:
        """
        This operation has no inverse, see the documentation of the class.

        Raises:
            ValueError: always.
        """
        raise ValueError(
            "The no-skill operation is not invertible, because all the performances with "
            "the same mean of the class priors and prediction rates are transformed into "
            "the same performance."
        )

    def __str__(self) -> str:
        return f"OperationNoSkillScottFleiss(name={self.name})"
