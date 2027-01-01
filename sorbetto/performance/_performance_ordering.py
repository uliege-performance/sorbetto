# Copyright (c) 2027-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from sorbetto.core import Named
from sorbetto.math import AbstractHomogeneousBinaryRelation


class PerformanceOrdering(Named):
    r"""
    A performance ordering is a group of coherent homogeneous binary relations on
    performances. For any two performances :math:`P_1` and :math:`P_2`, exactly one of
    these four relations holds: :math:`P_1` is *worse* than, *better* than, *equivalent*
    to, or *incomparable* to :math:`P_2`.

    All the relations derive from only one of them, "worse or equivalent",
    :math:`\lesssim`, which has to be a preorder. This is what guarantees their coherence.

    Each relation is given by a property, and can be called with two performances. For
    example, `ordering.isBetterThan(p1, p2)` tells if the performance `p1` is better than the
    performance `p2`. The relation itself is `ordering.isBetterThan`.

    See Sections 3.2 and A.3 of :cite:t:`Pierard2025Foundations`.
    """

    def __init__(
        self,
        relation_worse_or_equivalent: AbstractHomogeneousBinaryRelation,
        name: str | None = None,
    ):
        r"""
        Initializes a new performance ordering.

        Args:
            relation_worse_or_equivalent (AbstractHomogeneousBinaryRelation): the relation
                "worse than or equivalent to", :math:`\lesssim`, on performances. It must be
                a preorder.
            name (str | None, optional): the name of the ordering. Defaults to None.

        Raises:
            NotImplementedError: if it is unknown whether the relation is a preorder.
        """
        assert isinstance(
            relation_worse_or_equivalent, AbstractHomogeneousBinaryRelation
        )
        assert relation_worse_or_equivalent.isPreorder()
        self._relation_worse_or_equivalent = relation_worse_or_equivalent
        default_name = "performance ordering based on {}".format(
            relation_worse_or_equivalent.name
        )
        super().__init__(default_name, name)

        # We have four cases depending on the results of R(p1, p2) and R(p2, p1), where R is
        # the relation "worse or equivalent".
        # A.3.2
        relation = relation_worse_or_equivalent
        converse = relation.getConverse()
        self._relation_equivalent = relation & converse
        self._relation_better = (~relation) & converse
        self._relation_worse = relation & (~converse)
        self._relation_incomparable = (~relation) & (~converse)

        # equivalent or better
        # <=> (R and converse) or (not R and converse)
        # <=> converse
        self._relation_better_or_equivalent = converse
        self._relation_comparable = ~self._relation_incomparable

    @property
    def isWorseThan(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        The relation "worse than", :math:`<`:

        .. math::
            P_1 < P_2 \Leftrightarrow P_1 \lesssim P_2 \wedge \neg ( P_2 \lesssim P_1 )

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is a strict order.
        """
        return self._relation_worse

    @property
    def isBetterThan(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        The relation "better than", :math:`>`:

        .. math::
            P_1 > P_2 \Leftrightarrow \neg ( P_1 \lesssim P_2 ) \wedge P_2 \lesssim P_1

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is a strict order.
        """
        return self._relation_better

    @property
    def areEquivalent(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        The relation "equivalent to", :math:`\sim`:

        .. math::
            P_1 \sim P_2 \Leftrightarrow P_1 \lesssim P_2 \wedge P_2 \lesssim P_1

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is an equivalence.
        """
        return self._relation_equivalent

    # In LaTeX, the symbol is \not\lesseqqgtr. But, MathJax does not put the bar at the right
    # place for this symbol. So, we draw it explicitly in the documentation.

    @property
    def areIncomparable(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        The relation "incomparable to", :math:`\mathrel{\rlap{\kern.15em\raise.1ex{\big/}}{\lesseqqgtr}}`:

        .. math::
            P_1 \mathrel{\rlap{\kern.15em\raise.1ex{\big/}}{\lesseqqgtr}} P_2 \Leftrightarrow
            \neg ( P_1 \lesssim P_2 ) \wedge \neg ( P_2 \lesssim P_1 )

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is irreflexive and
            symmetric.
        """
        return self._relation_incomparable

    @property
    def isWorseThanOrEquivalentTo(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        The relation "worse than or equivalent to", :math:`\lesssim`, from which all the others
        derive.

        Returns:
            AbstractHomogeneousBinaryRelation: the relation given to the constructor, which
            is a preorder.
        """
        return self._relation_worse_or_equivalent

    @property
    def isBetterThanOrEquivalentTo(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        The relation "better than or equivalent to", :math:`\gtrsim`. It is the converse of the
        relation "worse than or equivalent to".

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is a preorder.
        """
        return self._relation_better_or_equivalent

    @property
    def areComparable(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        The relation "comparable to", :math:`\lesseqqgtr`, that is "worse than, better than, or
        equivalent to". It is the complement of the relation "incomparable to":

        .. math::
            P_1 \lesseqqgtr P_2 \Leftrightarrow P_1 \lesssim P_2 \vee P_2 \lesssim P_1

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is reflexive and
            symmetric.
        """
        return self._relation_comparable

    def __str__(self) -> str:
        """
        Returns a description of this performance ordering, with its name.

        Returns:
            str: the description.
        """
        return f"PerformanceOrdering(name={self.name})"
