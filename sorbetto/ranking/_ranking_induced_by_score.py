# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sorbetto.performance import (
    AbstractScore,
    PerformanceOrderingInducedByOneScore,
)

from ._abstract_ranking import AbstractRanking
from ._entity import Entity


class RankingInducedByScore(AbstractRanking):
    r"""
    The ranking of some entities, based on the performance ordering induced by a score.
    The entities with the highest values of the score have the rank 1.

    Several ranks can be acceptable for an entity. Axiom 1 of
    :cite:t:`Pierard2025Foundations` gives the minimal and maximal ones. For a set
    :math:`\mathbb{E}` of entities, the rank of an entity :math:`\epsilon` must satisfy

    .. math::
        | \{ \epsilon' \in \mathbb{E} : eval(\epsilon) < eval(\epsilon') \} | + 1
        \le rank_{\mathbb{E}}(\epsilon) \le
        | \{ \epsilon' \in \mathbb{E} : eval(\epsilon) \lesssim eval(\epsilon') \} |

    where :math:`eval(\epsilon)` is the performance of :math:`\epsilon`. In this class,
    :math:`\lesssim` is the performance ordering induced by a score :math:`X`, as defined in
    Theorem 1 of :cite:t:`Pierard2025Foundations`: :math:`P_1 \lesssim P_2` if and only if
    either :math:`P_1 = P_2`, or :math:`X(P_1)` and :math:`X(P_2)` are both defined and
    :math:`X(P_1) \le X(P_2)`.

    **Entities for which the score is undefined.** A score can be undefined for some
    performances. For example, the precision is undefined when the positive class is never
    predicted. In this case, the value of the score is NaN. By definition of
    :math:`\lesssim`, such a performance is equivalent to the performances that are equal to
    it, and incomparable to all others. This has the following consequences.

    * The entities for which the score is defined are ranked as if the other entities were
      not there: neither better, nor worse.
    * For an entity for which the score is undefined, no entity is better. So, the minimal
      rank is 1, and the maximal rank is the number of entities, including itself, that have
      the same performance.

    For example, let us rank three entities with the precision.

    ======  =========  ====
    Entity  Precision  Rank
    ======  =========  ====
    A       undefined  1
    B       1.0        1
    C       0.4        2
    ======  =========  ====

    Being at rank 1 means that no entity is better. So, one should not conclude that A is as
    good as B: these entities are incomparable. To know if the score is defined for an
    entity, check if the corresponding element of :attr:`values` is NaN. Note also that
    nobody is at rank 3: with undefined scores, there can be no entity at the last ranks.
    """

    def __init__(
        self,
        entities: Sequence[Entity],
        score: AbstractScore,
        name: str | None = None,
    ):
        """
        Args:
            entities (Sequence[Entity]): the entities to rank. All the arrays of ranks and
                of values are given in the order of this sequence.
            score (AbstractScore): the score inducing the performance ordering used to
                rank the entities.
            name (str | None, optional): the name of this ranking. Defaults to None, in
                which case a name is chosen based on the number of entities and the score.
        """
        # A sequence is needed (not a set, nor a generator), because the entities are
        # iterated over several times and because their order matters.
        assert isinstance(entities, Sequence)
        for entity in entities:
            assert isinstance(entity, Entity)
        assert isinstance(score, AbstractScore)
        assert name is None or isinstance(name, str)

        # Precompute a few things.
        N = len(entities)
        vals = np.asarray(
            [score(entity.performance) for entity in entities], dtype=float
        )
        self._vals = vals

        # create a link from entities to their position in the given list, as all
        # arrays of ranks (and of values) are in the order of that list
        self._dico_entities = {entity: idx for idx, entity in enumerate(entities)}

        self._min_ranks = np.empty(N, dtype=int)
        self._max_ranks = np.empty(N, dtype=int)
        self._stable_ranks = np.empty(N, dtype=int)

        # (1) The entities for which the score is defined. They are ranked among themselves,
        # because they are incomparable to the other entities. It is important to exclude the
        # latter here, as NumPy sorts the NaNs last, as if they were the best values.

        idxs_defined = np.flatnonzero(~np.isnan(vals))
        vals_defined = vals[idxs_defined]
        N_defined = idxs_defined.size
        order = np.argsort(vals_defined, kind="stable")

        # num_lt = [ sum([v < val for v in vals_defined]) for val in vals_defined ]
        num_lt = np.searchsorted(vals_defined, vals_defined, side="left", sorter=order)
        self._max_ranks[idxs_defined] = N_defined - num_lt

        # num_le = [ sum([v <= val for v in vals_defined]) for val in vals_defined ]
        num_le = np.searchsorted(vals_defined, vals_defined, side="right", sorter=order)
        self._min_ranks[idxs_defined] = 1 + N_defined - num_le

        self._stable_ranks[idxs_defined[order]] = N_defined - np.arange(N_defined)

        # (2) The entities for which the score is undefined. They are equivalent to the
        # entities with the same performance, and incomparable to all others.

        idxs_undefined = np.flatnonzero(np.isnan(vals))
        for i in idxs_undefined:
            performance = entities[i].performance
            same = [j for j in idxs_undefined if entities[j].performance == performance]
            self._min_ranks[i] = 1
            self._max_ranks[i] = len(same)
            # As for equal values, the rank decreases with the position in the list.
            self._stable_ranks[i] = sum(j >= i for j in same)

        performance_ordering = PerformanceOrderingInducedByOneScore(score)

        if name is None:
            name = "ranking of {} entities induced by the score {}".format(
                len(entities), score.name
            )

        super().__init__(entities, performance_ordering, name)

    @property
    def values(self) -> np.ndarray:
        """
        The values taken by the score, in the order of the entities. The value is NaN when
        the score is undefined.
        """
        return self._vals

    def getAllStableRanks(self) -> np.ndarray:
        """
        Gives one rank per entity, between the minimal and the maximal ones. Equivalent
        entities have different ranks. However, two entities can have the same rank if the
        score is undefined for at least one of them, as they are then incomparable.
        """
        # In case of equivalence (equal values), the returned rank decreases with the
        # position in the list of entities.
        # TODO: Change this implementation to mimic what we did in RankingFlavor for consistency (only).
        # (or vice-versa?)
        return self._stable_ranks.copy()

    def getStableRank(self, entity) -> int:
        """
        Gives the rank of one entity. See :meth:`getAllStableRanks`.
        """
        return self._stable_ranks[self._dico_entities[entity]]

    def getAllMinRanks(self) -> np.ndarray:
        """
        Gives the minimal rank of each entity: 1 plus the number of entities that are better.
        It is 1 for the entities for which the score is undefined.
        """
        return self._min_ranks.copy()

    def getMinRank(self, entity) -> int:
        """
        Gives the minimal rank of one entity. See :meth:`getAllMinRanks`.
        """
        return self._min_ranks[self._dico_entities[entity]]

    def getAllMaxRanks(self) -> np.ndarray:
        """
        Gives the maximal rank of each entity: the number of entities, including itself, that
        are better or equivalent. For the entities for which the score is undefined, it is
        the number of entities with the same performance.
        """
        return self._max_ranks.copy()

    def getMaxRank(self, entity) -> int:
        """
        Gives the maximal rank of one entity. See :meth:`getAllMaxRanks`.
        """
        return self._max_ranks[self._dico_entities[entity]]

    def getEntitiesAtRank(self, rank: int) -> list:
        """
        When the score is undefined for some entities, these entities are at rank 1 (and
        possibly at the next ones), and the list can be empty for the last ranks.

        :param rank: an integer between 1 and the number of entities.
        :return: The list of all entities e such that min_rank(e) <= rank <= max_rank(e)
        """

        min_ranks_all = self.getAllMinRanks()
        max_ranks_all = self.getAllMaxRanks()

        return [
            entity
            for idx, entity in enumerate(self._entities)
            if min_ranks_all[idx] <= rank <= max_ranks_all[idx]
        ]

    def draw(
        self,
        fig: Figure | None = None,
        ax: Axes | None = None,
        value_axis_label: str = "",
    ) -> tuple[Figure, Axes]:
        """
        Draws the ranking. The entities for which the score is undefined are listed below
        the others, because they are incomparable to them.
        """
        if value_axis_label == "":
            score = self.performance_ordering.score
            value_axis_label = 'Value taken by the score\n"{}"'.format(score.name)
        return AbstractRanking.draw(self, fig, ax, value_axis_label)
