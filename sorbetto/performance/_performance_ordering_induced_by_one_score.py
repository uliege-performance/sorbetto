# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from sorbetto.math import AbstractHomogeneousBinaryRelation
from sorbetto.performance._abstract_score import AbstractScore

from ._two_class_classification_performance import (
    TwoClassClassificationPerformance,
)


class PerformanceOrderingInducedByOneScore(
    AbstractHomogeneousBinaryRelation
):  # It is a preorder
    def __init__(self, score, name=None):
        assert isinstance(score, AbstractScore)
        self._score = score
        if name is None:
            name = "performance ordering induced by {}".format(score.name)
        super().__init__(name)

    # TODO add a warning when the score is not a RankingScore. But how can we do that? The class RankingScore is at a higher level in the modules, and thus unknown here :-(

    @property
    def score(self):
        return self._score

    def isReflexive(self) -> bool:
        return True

    def isIrreflexive(self) -> bool:
        return False

    def isTransitive(self) -> bool:
        return True

    def isSymmetric(self) -> bool:
        # true only in degenerate cases
        return False

    def isAsymmetric(self) -> bool:
        # maybe degenerate cases
        return False

    def isAntisymmetric(self) -> bool:
        return False

    def isEquivalence(self) -> bool:
        """
        An equivalence is reflexive, transitive, and symmetric. The performance ordering
        is not symmetric: when the score takes two different values, :math:`v_1 < v_2`,
        the performance with the value :math:`v_1` is worse than the one with the value
        :math:`v_2`, but not vice versa. The only exceptions are degenerate cases, such as
        a constant score.

        Returns:
            bool: False.
        """
        return False

    def isPreorder(self) -> bool:
        return True

    def isNonStrictOrder(self) -> bool:
        """
        A non-strict order is reflexive, transitive, and antisymmetric. The performance
        ordering is not antisymmetric, because different performances can have the same value for the
        score. Such performances are equivalent, but not equal. For example, the accuracy
        does not change when we swap the probabilities of a true negative and of a true
        positive.

        This is unavoidable, except in degenerate cases: the two-class classification
        performances have three degrees of freedom, and a continuous score cannot give a
        different real value to each of them.

        Returns:
            bool: False.
        """
        return False

    def isStrictOrder(self) -> bool:
        """
        A strict order is irreflexive and transitive. The performance ordering is not
        irreflexive. On the contrary, it is reflexive: any performance is equivalent to
        itself.

        Returns:
            bool: False.
        """
        return False

    def isPartialOrder(self) -> bool:
        """
        A partial order is a non-strict order that is not total. The performance ordering
        is not a non-strict order, see :meth:`isNonStrictOrder`.

        Returns:
            bool: False.
        """
        return False

    def isTotalOrder(self) -> bool:
        """
        A total order is a non-strict order for which all elements are comparable. The
        performance ordering is not a non-strict order, see :meth:`isNonStrictOrder`. This
        is true even when the score is defined for all performances, in which case all
        performances are comparable.

        Returns:
            bool: False.
        """
        return False

    def __str__(self):
        return f"PerformanceOrderingInducedByOneScore(name={self.name}, score={self._score})"

    def __call__(
        self,
        p1: TwoClassClassificationPerformance,
        p2: TwoClassClassificationPerformance,
    ) -> bool:
        """
        Return `True` if and only if the performance `p1` is worse than or equivalent to
        the performance `p2` according to the preorder induced by the score.

        See Theorem 1 of :cite:t:`Pierard2025Foundations`.

        Args:
            p1 (TwoClassClassificationPerformance): the first performance to compare
            p2 (TwoClassClassificationPerformance): the second performance to compare

        Returns:
            bool: the comparison between `p1` and `p2`.
        """

        if p1 == p2:
            return True

        v1 = self._score(p1)
        v2 = self._score(p2)

        # score should return NaN if out of domain of definition

        if np.isnan(v1) or np.isnan(v2):
            return False
        else:
            return v1 <= v2

    # We have four cases depending on the results of self(p1, p2) and self(p2, p1).
    # A.3.2
    def getRelationEquivalent(self) -> AbstractHomogeneousBinaryRelation:
        return self & self.getConverse()

    def getRelationBetter(self) -> AbstractHomogeneousBinaryRelation:
        return (~self) & self.getConverse()

    def getRelationWorse(self) -> AbstractHomogeneousBinaryRelation:
        return self & (~self.getConverse())

    def getRelationIncomparable(
        self,
    ) -> AbstractHomogeneousBinaryRelation:
        return (~self) & (~self.getConverse())

    # TODO: do we want the 10 relationships?
    # - we can choose if we accept equivalent
    # - we can choose if we accept better
    # - we can choose if we accept worse
    # - we can choose if we accept incomparable
    # There are 10, and not 2^4=16 interesting relationships because:
    # - we need to accept at least one;
    # - we need to not accept at least one;
    # - and accepting only one is already in the four above methods.

    def getRelationWorseOrEquivalent(
        self,
    ) -> AbstractHomogeneousBinaryRelation:
        # equivalent or worse
        # <=> (self and converse) or (self and not converse)
        # <=> self
        return self

    def getRelationBetterOrEquivalent(
        self,
    ) -> AbstractHomogeneousBinaryRelation:
        # equivalent or better
        # <=> (self and converse) or (not self and converse)
        # <=> converse
        return self.getConverse()

    def getRelationComparable(self) -> AbstractHomogeneousBinaryRelation:
        return ~self.getRelationIncomparable()
