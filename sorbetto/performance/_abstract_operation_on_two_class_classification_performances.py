# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

from sorbetto.core import Named

from ._two_class_classification_performance import TwoClassClassificationPerformance


class AbstractOperationOnTwoClassClassificationPerformances(Named, ABC):
    """
    This is the base class for all operations on two-class classification performances. An
    operation is a function that transforms a performance into another performance. It can
    be undefined for some performances.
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
    def __call__(
        self, performance: TwoClassClassificationPerformance
    ) -> TwoClassClassificationPerformance:
        """
        Applies the operation to a performance.

        Args:
            performance (TwoClassClassificationPerformance): The performance to transform.

        Raises:
            ValueError: if the operation is undefined for this performance.

        Returns:
            TwoClassClassificationPerformance: The new performance.
        """
        ...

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
