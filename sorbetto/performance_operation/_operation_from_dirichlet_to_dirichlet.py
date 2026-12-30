# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import numpy as np

from sorbetto.performance import (
    FiniteSetOfTwoClassClassificationPerformances,
    TwoClassClassificationPerformance,
)
from sorbetto.performance_distribution import (
    DirichletDistributionOfTwoClassClassificationPerformances,
)

from ._abstract_operation_on_two_class_classification_performances import (
    AbstractOperationOnTwoClassClassificationPerformances,
    PerformanceOrFiniteSet,
)


class OperationFromDirichletToDirichlet(
    AbstractOperationOnTwoClassClassificationPerformances
):
    r"""
    This operation turns a Dirichlet distribution of performances, the *source*, into another
    one, the *target*: if a performance :math:`P` is drawn at random from the source, then the
    transformed performance :math:`P'` follows the target.

    Several operations have this property. This class implements three variants of the same
    principle. Each of them transforms separately three variables that are independent, and
    follow beta distributions, for all Dirichlet distributions. The first variable is the
    probability of a pair of outcomes, and the two others tell how the probability is shared
    within this pair and within the other one.

    .. list-table::
        :header-rows: 1

        * - Variant
          - First variable
          - Second variable
          - Third variable
        * - `PRIOR_POS`
          - :math:`\pi_+ = P(\{fn,tp\})`
          - :math:`TPR = P(\{tp\}|\{fn,tp\})`
          - :math:`TNR = P(\{tn\}|\{tn,fp\})`
        * - `RATE_POS`
          - :math:`\tau_+ = P(\{fp,tp\})`
          - :math:`PPV = P(\{tp\}|\{fp,tp\})`
          - :math:`NPV = P(\{tn\}|\{tn,fn\})`
        * - `ACCURACY`
          - :math:`A = P(\{tn,tp\})`
          - :math:`P(\{tp\}|\{tn,tp\})`
          - :math:`P(\{fn\}|\{fp,fn\})`

    A variable that follows the beta distribution with parameters :math:`(a,b)` for the source,
    and with parameters :math:`(a',b')` for the target, is transformed from :math:`x` into
    :math:`x'` such that

    .. math::
        F( x' ; a', b' ) = F( x ; a, b )

    where :math:`F(\cdot;a,b)` is the cumulative distribution function of the beta distribution.
    With :math:`\alpha` the concentration parameters, the parameters are, for example,
    :math:`(\alpha_{fn}+\alpha_{tp}, \alpha_{tn}+\alpha_{fp})` for :math:`\pi_+`,
    :math:`(\alpha_{tp},\alpha_{fn})` for :math:`TPR`, and :math:`(\alpha_{tn},\alpha_{fp})` for
    :math:`TNR`.

    The three variants have a geometric interpretation. In the tetrahedron of performances,
    :math:`\pi_+`, :math:`\tau_+`, and :math:`A` are the coordinates along three orthogonal axes.
    The variants differ by the axis that is chosen for the first variable. The performances that
    are in a same plane orthogonal to this axis before the operation are still in a same plane
    orthogonal to it after the operation. For example, with `RATE_POS`, the performances that
    have the same prediction rates before the operation also have the same prediction rates
    after it.

    For all variants, the performances on the boundary of the performance space stay on it, and
    the operation is defined for all performances.

    The source and the target can be uniform distributions, as
    :class:`sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`
    is a particular case of Dirichlet distribution.
    """

    PRIOR_POS = "prior of the positive class"
    RATE_POS = "positive prediction rate"
    ACCURACY = "accuracy"

    _PERMUTATIONS = {
        PRIOR_POS: DirichletDistributionOfTwoClassClassificationPerformances._PERMUTATION_PRIOR_POS,
        RATE_POS: DirichletDistributionOfTwoClassClassificationPerformances._PERMUTATION_RATE_POS,
        ACCURACY: DirichletDistributionOfTwoClassClassificationPerformances._PERMUTATION_ACCURACY,
    }

    def __init__(
        self,
        source: DirichletDistributionOfTwoClassClassificationPerformances,
        target: DirichletDistributionOfTwoClassClassificationPerformances,
        variant: Literal[
            "prior of the positive class",
            "positive prediction rate",
            "accuracy",
        ] = PRIOR_POS,
        name: str | None = None,
    ):
        """
        Args:
            source (DirichletDistributionOfTwoClassClassificationPerformances): The
                distribution before the operation.
            target (DirichletDistributionOfTwoClassClassificationPerformances): The
                distribution after the operation.
            variant (str, optional): Which of the three variants to use, see the documentation
                of the class. It is either `OperationFromDirichletToDirichlet.PRIOR_POS`,
                `OperationFromDirichletToDirichlet.RATE_POS`, or
                `OperationFromDirichletToDirichlet.ACCURACY`. Defaults to `PRIOR_POS`.
            name (str | None, optional): The name of this operation. Defaults to None.

        Raises:
            TypeError: if one of the distributions is not a Dirichlet distribution.
            ValueError: if the variant is unknown.
        """
        for argument, value in (("source", source), ("target", target)):
            if not isinstance(
                value, DirichletDistributionOfTwoClassClassificationPerformances
            ):
                raise TypeError(
                    f"{argument} must be an instance of "
                    "DirichletDistributionOfTwoClassClassificationPerformances, "
                    f"got {type(value)}"
                )
        variants = list(self._PERMUTATIONS)
        if variant not in variants:
            raise ValueError(f"variant must be one of {variants}, got {variant!r}")
        self._source = source
        self._target = target
        self._variant = variant
        AbstractOperationOnTwoClassClassificationPerformances.__init__(
            self, "from Dirichlet to Dirichlet", name
        )

    @property
    def source(self) -> DirichletDistributionOfTwoClassClassificationPerformances:
        """
        The distribution before the operation.
        """
        return self._source

    @property
    def target(self) -> DirichletDistributionOfTwoClassClassificationPerformances:
        """
        The distribution after the operation.
        """
        return self._target

    @property
    def variant(self) -> str:
        """
        The variant of the operation, that is either `PRIOR_POS`, `RATE_POS`, or `ACCURACY`.
        """
        return self._variant

    def __call__(self, performance: PerformanceOrFiniteSet) -> PerformanceOrFiniteSet:
        """
        Applies the operation to a performance, or to all the performances of a finite set.

        Args:
            performance (TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances):
                The performance, or the finite set of performances, to transform.

        Raises:
            TypeError: if `performance` is neither a TwoClassClassificationPerformance nor
                a FiniteSetOfTwoClassClassificationPerformances.

        Returns:
            TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances:
                The new performance, or the finite set of the new performances, in the
                same order.
        """
        suffix = "from Dirichlet to Dirichlet"
        if isinstance(performance, FiniteSetOfTwoClassClassificationPerformances):
            # All performances are transformed at once. This is much faster than one by one.
            return FiniteSetOfTwoClassClassificationPerformances(
                self._applyToList(list(performance), suffix),
                name=f"{performance.name} ({suffix})",
            )
        if not isinstance(performance, TwoClassClassificationPerformance):
            raise TypeError(
                "performance must be an instance of TwoClassClassificationPerformance or "
                "FiniteSetOfTwoClassClassificationPerformances, "
                f"got {type(performance)}"
            )
        return self._applyToList([performance], suffix)[0]

    def _applyToList(
        self, performances: list[TwoClassClassificationPerformance], suffix: str
    ) -> list[TwoClassClassificationPerformance]:
        """
        Applies the operation to a list of performances. The suffix is added, between
        parentheses, to their names.
        """
        # The computation is in the class of the distributions, because it is also needed there,
        # and because `sorbetto.performance_distribution` cannot import this package without
        # creating a cycle.
        mat = DirichletDistributionOfTwoClassClassificationPerformances._transform(
            np.array([performance.getMassFunction() for performance in performances]),
            self._source._getConcentrationParameters(),
            self._target._getConcentrationParameters(),
            self._PERMUTATIONS[self._variant],
        )
        return [
            TwoClassClassificationPerformance(
                *row, name=f"{performance.name} ({suffix})"
            )
            for row, performance in zip(mat, performances)
        ]

    def getInverse(self) -> "OperationFromDirichletToDirichlet":
        """
        Returns the inverse operation, for which the source and the target are swapped. The
        variant is the same.

        In practice, because of the limited numerical precision, the original performance cannot
        be recovered when it is extremely unlikely for the source: the result of the operation
        is then on the boundary of the performance space, or too close to it.

        Returns:
            OperationFromDirichletToDirichlet: The inverse operation.
        """
        return OperationFromDirichletToDirichlet(
            self._target, self._source, self._variant
        )

    def __str__(self) -> str:
        source = self._source._getConcentrationParameters()
        target = self._target._getConcentrationParameters()
        return (
            f"OperationFromDirichletToDirichlet(name={self.name}, source={source}, "
            f"target={target}, variant={self._variant})"
        )
