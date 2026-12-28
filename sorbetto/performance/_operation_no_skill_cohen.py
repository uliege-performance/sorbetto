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


class OperationNoSkillCohen(AbstractOperationOnTwoClassClassificationPerformances):
    r"""
    The operation :math:`noskill` transforms a performance :math:`P` into the no-skill
    performance :math:`P'` with the same class priors :math:`(\pi_-,\pi_+)` and the same
    prediction rates :math:`(\tau_-,\tau_+)`. In other words, the ground-truth class
    :math:`Y` and the predicted class :math:`\hat{Y}` become independent, but their
    distributions are unchanged: :math:`P'(Y,\hat{Y})=P(Y)P(\hat{Y})`. The elementary
    probabilities are

    * :math:`P'(\{tn\}) = \pi_- \tau_-`
    * :math:`P'(\{fp\}) = \pi_- \tau_+`
    * :math:`P'(\{fn\}) = \pi_+ \tau_-`
    * :math:`P'(\{tp\}) = \pi_+ \tau_+`

    **Interpretation in terms of a random experiment.** Consider a random experiment whose
    outcome is either :math:`tn`, :math:`fp`, :math:`fn`, or :math:`tp`, and is distributed
    according to :math:`P`. This experiment is run twice, independently. The final outcome
    is given by the ground-truth class of the first run and the predicted class of the
    second one. It is distributed according to :math:`P'`.

    **Link with Cohen's kappa.** This operation gives what Cohen considers as achievable by
    chance. With the accuracy :math:`A`, the score :math:`\kappa` is defined in
    :cite:t:`Cohen1960ACoefficient` as

    .. math::
        \kappa = \frac{ A - A \circ noskill }{ 1 - A \circ noskill }

    **Properties.**

    * The operation is defined for all performances.
    * The no-skill performances are unchanged. Applying the operation twice is thus the same
      as applying it once.
    * It is not a linear operation, as the elementary probabilities of :math:`P'` are
      quadratic functions of those of :math:`P`.
    * It is not invertible, as all the performances with the same class priors and the same
      prediction rates are transformed into the same one.

    For SciPy users, this is what `scipy.stats.contingency.expected_freq` computes when fed
    with a normalized confusion matrix.

    See :cite:t:`Pierard2024TheTile-arxiv`.
    """

    def __init__(self, name: str | None = None):
        """
        Args:
            name (str | None, optional): The name of this operation. Defaults to None.
        """
        AbstractOperationOnTwoClassClassificationPerformances.__init__(
            self, "no-skill (Cohen)", name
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
            return self._applyToFiniteSet(performance, "no-skill Cohen")
        if not isinstance(performance, TwoClassClassificationPerformance):
            raise TypeError(
                "performance must be an instance of TwoClassClassificationPerformance or "
                "FiniteSetOfTwoClassClassificationPerformances, "
                f"got {type(performance)}"
            )

        prior_neg = performance._prior_neg()
        prior_pos = performance._prior_pos()
        rate_neg = performance._rate_neg()
        rate_pos = performance._rate_pos()

        return TwoClassClassificationPerformance(
            prior_neg * rate_neg,
            prior_neg * rate_pos,
            prior_pos * rate_neg,
            prior_pos * rate_pos,
            name=f"{performance.name} (no-skill Cohen)",
        )

    def getInverse(self) -> AbstractOperationOnTwoClassClassificationPerformances:
        """
        This operation has no inverse, see the documentation of the class.

        Raises:
            ValueError: always.
        """
        raise ValueError(
            "The no-skill operation is not invertible, because all the performances with "
            "the same class priors and the same prediction rates are transformed into the "
            "same performance."
        )

    def __str__(self) -> str:
        return f"OperationNoSkillCohen(name={self.name})"
