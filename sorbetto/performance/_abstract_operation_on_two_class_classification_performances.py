# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from typing import TypeVar

from sorbetto.core import Named

from ._finite_set_of_two_class_classification_performances import (
    FiniteSetOfTwoClassClassificationPerformances,
)
from ._two_class_classification_performance import TwoClassClassificationPerformance

# The result of an operation is of the same type as its argument.
PerformanceOrFiniteSet = TypeVar(
    "PerformanceOrFiniteSet",
    TwoClassClassificationPerformance,
    FiniteSetOfTwoClassClassificationPerformances,
)


class AbstractOperationOnTwoClassClassificationPerformances(Named, ABC):
    """
    This is the base class for all operations on two-class classification performances. An
    operation is a function that transforms a performance into another performance. It can
    be undefined for some performances. It can also be applied to a finite set of
    performances, in which case each of them is transformed.
    """

    def __init__(self, default_name: str, name: str | None = None):
        """
        Args:
            default_name (str): The name to use when `name` is None.
            name (str | None, optional): The name of this operation. Defaults to None.
        """
        Named.__init__(self, default_name, name)
        ABC.__init__(self)

    @abstractmethod
    def __call__(self, performance: PerformanceOrFiniteSet) -> PerformanceOrFiniteSet:
        """
        Applies the operation to a performance, or to all the performances of a finite set.

        Args:
            performance (TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances):
                The performance, or the finite set of performances, to transform.

        Raises:
            ValueError: if the operation is undefined for this performance, or for at
                least one performance of the set.

        Returns:
            TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances:
                The new performance, or the finite set of the new performances, in the
                same order.
        """
        ...

    def _applyToFiniteSet(
        self, performances: FiniteSetOfTwoClassClassificationPerformances, suffix: str
    ) -> FiniteSetOfTwoClassClassificationPerformances:
        """
        Applies the operation to each performance of a finite set. This is a helper for the
        implementations of `__call__`.

        Args:
            performances (FiniteSetOfTwoClassClassificationPerformances): The performances
                to transform.
            suffix (str): What to add, between parentheses, to the name of the set.

        Returns:
            FiniteSetOfTwoClassClassificationPerformances: The new performances, in the
                same order.
        """
        return FiniteSetOfTwoClassClassificationPerformances(
            [self(performance) for performance in performances],
            name=f"{performances.name} ({suffix})",
        )

    @abstractmethod
    def getInverse(self) -> "AbstractOperationOnTwoClassClassificationPerformances":
        """
        Returns the inverse operation, that is the one that gives back the initial
        performance when it is applied to the result of this operation.

        Raises:
            ValueError: if this operation is not invertible.

        Returns:
            AbstractOperationOnTwoClassClassificationPerformances: The inverse operation.
        """
        ...
