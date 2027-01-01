# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from functools import reduce
from operator import and_

import numpy as np

from sorbetto.math import AbstractHomogeneousBinaryRelation

from ._abstract_score import AbstractScore
from ._performance_ordering import PerformanceOrdering
from ._two_class_classification_performance import (
    TwoClassClassificationPerformance,
)


class PerformanceOrderingInducedByScores(PerformanceOrdering):
    r"""
    The performance ordering induced by one or several scores.

    With one score :math:`X`, this is the ordering :math:`\lesssim_X` of Theorem 1 of
    :cite:t:`Pierard2025Foundations`: the higher the value of the score, the better the
    performance. The performances for which the score is undefined are equivalent to
    themselves, and incomparable to all others.

    With several scores :math:`X_1, \ldots, X_n`, a performance is worse than or equivalent
    to another one when this is the case for all the scores:

    .. math::
        P_1 \lesssim P_2 \Leftrightarrow
        P_1 \lesssim_{X_1} P_2 \wedge \ldots \wedge P_1 \lesssim_{X_n} P_2

    This is also a preorder, as the intersection of preorders is always a preorder. So,

    - two performances are equivalent when they are equivalent for all the scores;
    - a performance is better than another one when it is better for at least one score,
      and better or equivalent for all the others (this is the Pareto dominance);
    - two performances are incomparable when the scores disagree, or when they are
      incomparable for at least one score.
    """

    class Preorder(AbstractHomogeneousBinaryRelation):
        r"""
        The relation "worse than or equivalent to", :math:`\lesssim_X`, for the performance
        ordering induced by only one score :math:`X`. It is a preorder.
        """

        def __init__(self, score: AbstractScore, name: str | None = None):
            """
            Initializes the preorder induced by a score.

            Args:
                score (AbstractScore): the score.
                name (str | None, optional): the name of the relation. Defaults to None.
            """
            assert isinstance(score, AbstractScore)
            self._score = score
            if name is None:
                name = "preorder induced by {}".format(score.name)
            super().__init__(name)

        @property
        def score(self) -> AbstractScore:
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
            An equivalence is reflexive, transitive, and symmetric. This relation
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
            A non-strict order is reflexive, transitive, and antisymmetric. This relation
            is not antisymmetric, because different performances can have the same value for the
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
            A strict order is irreflexive and transitive. This relation is not
            irreflexive. On the contrary, it is reflexive: any performance is equivalent to
            itself.

            Returns:
                bool: False.
            """
            return False

        def isPartialOrder(self) -> bool:
            """
            A partial order is a non-strict order that is not total. This relation
            is not a non-strict order, see :meth:`isNonStrictOrder`.

            Returns:
                bool: False.
            """
            return False

        def isTotalOrder(self) -> bool:
            """
            A total order is a non-strict order for which all elements are comparable. This
            relation is not a non-strict order, see :meth:`isNonStrictOrder`. This
            is true even when the score is defined for all performances, in which case all
            performances are comparable.

            Returns:
                bool: False.
            """
            return False

        def __str__(self) -> str:
            return f"Preorder(name={self.name}, score={self._score})"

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

    def __init__(
        self,
        scores: AbstractScore | Iterable[AbstractScore],
        name: str | None = None,
    ):
        """
        Initializes the performance ordering induced by one or several scores.

        Args:
            scores (AbstractScore | Iterable[AbstractScore]): the scores, at least one. Their
                order has an effect only on the names. Lists and tuples are accepted, and
                not only sets, because some scores are not hashable. A score can also be
                given directly, when there is only one.
            name (str | None, optional): the name of the ordering. Defaults to None.
        """
        if isinstance(scores, AbstractScore):
            scores = (scores,)
        scores = tuple(scores)
        assert len(scores) > 0
        for score in scores:
            assert isinstance(score, AbstractScore)
        self._scores = scores
        # The intersection of preorders is a preorder.
        preorder = reduce(
            and_,
            (PerformanceOrderingInducedByScores.Preorder(score) for score in scores),
        )
        if name is None:
            names = ", ".join(score.name for score in scores)
            name = "performance ordering induced by {}".format(names)
        super().__init__(preorder, name)

    # TODO add a warning when the score is not a RankingScore. But how can we do that? The class RankingScore is at a higher level in the modules, and thus unknown here :-(

    @property
    def scores(self) -> tuple[AbstractScore, ...]:
        """
        The scores that induce this performance ordering.
        """
        return self._scores

    @property
    def score(self) -> AbstractScore:
        """
        The score that induces this performance ordering, when there is only one.

        Raises:
            ValueError: if there are several scores.
        """
        if len(self._scores) != 1:
            raise ValueError(
                f'The "{self.name}" is induced by {len(self._scores)} scores, not by only one.'
            )
        return self._scores[0]

    def __str__(self) -> str:
        scores = ", ".join(str(score) for score in self._scores)
        return (
            f"PerformanceOrderingInducedByScores(name={self.name}, scores=[{scores}])"
        )
