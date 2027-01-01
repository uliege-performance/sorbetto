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

    def getRelationWorseOrEquivalent(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        Returns the relation "worse than or equivalent to", :math:`\lesssim`, from which all
        the others derive.

        Returns:
            AbstractHomogeneousBinaryRelation: the relation given to the constructor, which
            is a preorder.
        """
        return self._relation_worse_or_equivalent

    # We have four cases depending on the results of R(p1, p2) and R(p2, p1), where R is
    # the relation "worse or equivalent".
    # A.3.2

    def getRelationEquivalent(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        Returns the relation "equivalent to", :math:`\sim`:

        .. math::
            P_1 \sim P_2 \Leftrightarrow P_1 \lesssim P_2 \wedge P_2 \lesssim P_1

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is an equivalence.
        """
        relation = self._relation_worse_or_equivalent
        return relation & relation.getConverse()

    def getRelationBetter(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        Returns the relation "better than", :math:`>`:

        .. math::
            P_1 > P_2 \Leftrightarrow \neg ( P_1 \lesssim P_2 ) \wedge P_2 \lesssim P_1

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is a strict order.
        """
        relation = self._relation_worse_or_equivalent
        return (~relation) & relation.getConverse()

    def getRelationWorse(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        Returns the relation "worse than", :math:`<`:

        .. math::
            P_1 < P_2 \Leftrightarrow P_1 \lesssim P_2 \wedge \neg ( P_2 \lesssim P_1 )

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is a strict order.
        """
        relation = self._relation_worse_or_equivalent
        return relation & (~relation.getConverse())

    def getRelationIncomparable(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        Returns the relation "incomparable to", :math:`\not\lesseqqgtr`:

        .. math::
            P_1 \not\lesseqqgtr P_2 \Leftrightarrow
            \neg ( P_1 \lesssim P_2 ) \wedge \neg ( P_2 \lesssim P_1 )

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is irreflexive and
            symmetric.
        """
        relation = self._relation_worse_or_equivalent
        return (~relation) & (~relation.getConverse())

    # TODO: do we want the 10 relationships?
    # - we can choose if we accept equivalent
    # - we can choose if we accept better
    # - we can choose if we accept worse
    # - we can choose if we accept incomparable
    # There are 10, and not 2^4=16 interesting relationships because:
    # - we need to accept at least one;
    # - we need to not accept at least one;
    # - and accepting only one is already in the four above methods.

    def getRelationBetterOrEquivalent(self) -> AbstractHomogeneousBinaryRelation:
        r"""
        Returns the relation "better than or equivalent to", :math:`\gtrsim`. It is the
        converse of the relation "worse than or equivalent to".

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is a preorder.
        """
        # equivalent or better
        # <=> (R and converse) or (not R and converse)
        # <=> converse
        return self._relation_worse_or_equivalent.getConverse()

    def getRelationComparable(self) -> AbstractHomogeneousBinaryRelation:
        """
        Returns the relation "comparable to", that is "worse than, better than, or
        equivalent to". It is the complement of the relation "incomparable to".

        Returns:
            AbstractHomogeneousBinaryRelation: the relation, which is reflexive and
            symmetric.
        """
        return ~self.getRelationIncomparable()

    def __str__(self) -> str:
        """
        Returns a description of this performance ordering, with its name.

        Returns:
            str: the description.
        """
        return f"PerformanceOrdering(name={self.name})"
