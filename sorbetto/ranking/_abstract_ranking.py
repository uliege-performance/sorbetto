# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sorbetto.core import Named
from sorbetto.math import AbstractHomogeneousBinaryRelation

from ._entity import Entity


class AbstractRanking(ABC, Named):
    """
    See Axiom 1 in :cite:t:`Pierard2025Foundations`.
    """

    def __init__(
        self,
        entities: Sequence[Entity],
        performance_ordering: AbstractHomogeneousBinaryRelation,
        name: str | None = None,
    ):
        # A sequence is needed (not a set, nor a generator), because the entities are
        # iterated over several times and because their order matters: the arrays of
        # ranks and of values are in the order of this sequence.
        assert isinstance(entities, Sequence)
        for entity in entities:
            assert isinstance(entity, Entity)

        self._entities = entities

        # Axiom 1 requires the performance ordering to be a preorder.
        assert isinstance(performance_ordering, AbstractHomogeneousBinaryRelation)
        assert performance_ordering.isPreorder()
        self._performance_ordering = performance_ordering

        ABC.__init__(self)
        default_name = f"ranking of {len(entities)} entities induced by the ordering {performance_ordering.name}"
        Named.__init__(self, default_name, name)

    @property
    def entities(self) -> Sequence[Entity]:
        return self._entities

    @property
    def performance_ordering(self) -> AbstractHomogeneousBinaryRelation:
        return self._performance_ordering

    @property
    @abstractmethod
    def values(self) -> np.ndarray: ...

    @abstractmethod
    def getAllStableRanks(self) -> np.ndarray: ...

    @abstractmethod
    def getStableRank(self, entity) -> int: ...

    @abstractmethod
    def getAllMinRanks(self) -> np.ndarray: ...

    @abstractmethod
    def getMinRank(self, entity) -> int: ...

    @abstractmethod
    def getAllMaxRanks(self) -> np.ndarray: ...

    @abstractmethod
    def getMaxRank(self, entity) -> int: ...

    @abstractmethod
    def getEntitiesAtRank(self, rank: int) -> list: ...

    def getAllAvgRanks(self) -> np.ndarray:
        min_ranks = self.getAllMinRanks()
        max_ranks = self.getAllMaxRanks()
        ranks = (min_ranks + max_ranks) * 0.5
        return ranks

    def getAvgRank(self, entity) -> float:
        min_ranks = self.getMinRank(entity)
        max_ranks = self.getMaxRank(entity)
        ranks = (min_ranks + max_ranks) * 0.5
        return ranks

    def draw(
        self,
        fig: Figure | None = None,
        ax: Axes | None = None,
        value_axis_label: str = "",
    ) -> tuple[Figure, Axes]:
        if fig is None:
            fig = plt.figure()
            ax = fig.gca()
        elif ax is None:
            ax = fig.gca()

        u = 0.03

        # value axis
        ax.plot([0, 0], [0, 1.1], "k-")
        ax.plot([-u, 0, u], [1.1 - u, 1.1, 1.1 - u], "k-")
        ax.plot([-u, u], [0, 0], "k-")
        ax.text(-2 * u, 0, "0", ha="right", va="center")
        ax.plot([-u, u], [1, 1], "k-")
        ax.text(-2 * u, 1, "1", ha="right", va="center")
        ax.text(
            0,
            1.1 + u,
            value_axis_label,
            ha="left",
            va="bottom",
        )

        values = self.values

        # The entities whose value is undefined (NaN) cannot be placed on the value axis.
        # They are incomparable to the others, so they are listed separately, at the bottom.
        idxs_defined = [i for i, value in enumerate(values) if not np.isnan(value)]
        idxs_undefined = [i for i, value in enumerate(values) if np.isnan(value)]
        n = len(idxs_defined)

        if n == 1:
            i = idxs_defined[0]
            e = self.entities[i]

            value = values[i]
            ax.plot([-u, u], [value, value], "-", c=e.color)

            y = 0.5
            ax.plot([u, 0.5 - u], [value, y], ":", c=e.color)

            y = 0.5
            ax.plot([0.5 - u, 0.5 + u], [y, y], "-", c=e.color)
            label = "{} ({:g})".format(e.name, value)
            ax.text(0.5 + 2 * u, y, label, ha="left", va="center", c=e.color)

        else:
            min_ranks = self.getAllMinRanks()
            max_ranks = self.getAllMaxRanks()
            stable_ranks = self.getAllStableRanks()

            for i in idxs_defined:
                e = self.entities[i]
                value = values[i]

                min_rank = min_ranks[i]
                max_rank = max_ranks[i]
                if min_rank != max_rank:
                    ax.plot([-u, u], [value, value], "k-")

                    min_y = (n - min_rank) / (n - 1)
                    max_y = (n - max_rank) / (n - 1)
                    ax.plot([0.5 - u, 0.5 - u], [min_y, max_y], "k-")

                    mean_rank = (min_rank + max_rank) / 2
                    y = (n - mean_rank) / (n - 1)
                    ax.plot([u, 0.5 - u], [value, y], "k:")

                else:
                    ax.plot([-u, u], [value, value], "-", c=e.color)

                    mean_rank = (min_rank + max_rank) / 2
                    y = (n - mean_rank) / (n - 1)
                    ax.plot([u, 0.5 - u], [value, y], ":", c=e.color)

                stable_rank = stable_ranks[i]
                y = (n - stable_rank) / (n - 1)
                ax.plot([0.5 - u, 0.5 + u], [y, y], "-", c=e.color)
                label = "{} ({:.3f})".format(e.name, value)
                ax.text(0.5 + 2 * u, y, label, ha="left", va="center", c=e.color)

        for k, i in enumerate(idxs_undefined):
            e = self.entities[i]
            label = "{} (undefined)".format(e.name)
            y = -0.1 * (k + 1)
            ax.text(0.5 + 2 * u, y, label, ha="left", va="center", c=e.color)

        ax.set_xlim([-0.2, 1.2])
        ax.set_ylim([-0.1 * (1 + len(idxs_undefined)), 1.3])
        ax.axis("off")

        return fig, ax

    def __str__(self):
        return self.name
