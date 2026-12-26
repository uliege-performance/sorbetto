# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import NoReturn

from sorbetto.core import Named


class AbstractHomogeneousBinaryRelation(ABC, Named):
    r"""
    This is the base class for all homogeneous binary relations. A homogeneous binary
    relation :math:`R` on a set :math:`X` is a subset of :math:`X \times X`. We write
    :math:`x R y` when :math:`(x, y) \in R`, that is, when :math:`x` is in relation with
    :math:`y`.

    The methods whose name starts with "is" tell if the relation has some property. They
    raise a `NotImplementedError` when the answer is unknown. In particular, the
    properties of the relations obtained with the operators `~`, `&`, and `|` cannot
    always be deduced from those of the initial relations. It is assumed that :math:`X`
    is not empty.

    See https://en.wikipedia.org/wiki/Homogeneous_relation
    """

    def __init__(self, name: str | None = None):
        """
        Initializes a new homogeneous binary relation.

        Args:
            name (str | None, optional): the name of the relation. Defaults to None.
        """
        ABC.__init__(self)
        default_name = "unnamed homogeneous binary relation"
        Named.__init__(self, default_name, name)

    # TODO: should we have some tolerance in the following methods ? Instead of bool, one could have something like {yes, perhaps, no}.
    @abstractmethod
    def __call__(self, x, y) -> bool:
        r"""
        Tests if :math:`x` is in relation with :math:`y`.

        Args:
            x: the first element, :math:`x \in X`
            y: the second element, :math:`y \in X`

        Returns:
            bool: True if :math:`x R y`, False otherwise.
        """
        ...

    @abstractmethod
    def isReflexive(self) -> bool:
        r"""
        Tells if the relation is reflexive.

        A relation is reflexive when every element is in relation with itself:

        .. math::
            \forall x \in X : x R x

        Returns:
            bool: True if the relation is reflexive, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isIrreflexive(self) -> bool:
        r"""
        Tells if the relation is irreflexive.

        A relation is irreflexive when no element is in relation with itself:

        .. math::
            \forall x \in X : \neg ( x R x )

        This is not the negation of "reflexive": a relation can be neither reflexive nor
        irreflexive.

        Returns:
            bool: True if the relation is irreflexive, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isTransitive(self) -> bool:
        r"""
        Tells if the relation is transitive.

        A relation is transitive when

        .. math::
            \forall x, y, z \in X : ( x R y \wedge y R z ) \Rightarrow x R z

        Returns:
            bool: True if the relation is transitive, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isSymmetric(self) -> bool:
        r"""
        Tells if the relation is symmetric.

        A relation is symmetric when

        .. math::
            \forall x, y \in X : x R y \Leftrightarrow y R x

        Returns:
            bool: True if the relation is symmetric, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isAsymmetric(self) -> bool:
        r"""
        Tells if the relation is asymmetric.

        A relation is asymmetric when

        .. math::
            \forall x, y \in X : x R y \Rightarrow \neg ( y R x )

        or, equivalently, when no pair is in relation in both directions:

        .. math::
            \nexists x, y \in X : x R y \wedge y R x

        The case :math:`x = y` is included: an asymmetric relation is irreflexive.
        A relation is asymmetric if and only if it is both irreflexive and antisymmetric.
        This is not the negation of "symmetric": a relation can be neither symmetric nor
        asymmetric.

        Returns:
            bool: True if the relation is asymmetric, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isAntisymmetric(self) -> bool:
        r"""
        Tells if the relation is antisymmetric.

        A relation is antisymmetric when two different elements are never in relation in
        both directions:

        .. math::
            \forall x, y \in X : ( x R y \wedge y R x ) \Rightarrow x = y

        or, equivalently,

        .. math::
            \nexists x, y \in X : x \neq y \wedge x R y \wedge y R x

        Contrary to asymmetric relations, :math:`x R x` is allowed.
        This is not the negation of "symmetric": the equality, for example, is both
        symmetric and antisymmetric.

        Returns:
            bool: True if the relation is antisymmetric, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isEquivalence(self) -> bool:
        r"""
        Tells if the relation is an equivalence.

        An equivalence is a relation that is reflexive, symmetric, and transitive.

        Returns:
            bool: True if the relation is an equivalence, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isPreorder(self) -> bool:
        r"""
        Tells if the relation is a preorder.

        A preorder is a relation that is reflexive and transitive. Two different elements
        can be equivalent (:math:`x R y` and :math:`y R x`) or incomparable (neither
        :math:`x R y` nor :math:`y R x`).

        Returns:
            bool: True if the relation is a preorder, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isNonStrictOrder(self) -> bool:
        r"""
        Tells if the relation is a non-strict order.

        A non-strict order, often simply called order, is a relation that is reflexive,
        antisymmetric, and transitive. In other words, it is an antisymmetric preorder.
        A typical example is :math:`\le` on numbers. A non-strict order is either total or
        partial, see :meth:`isTotalOrder` and :meth:`isPartialOrder`.

        Returns:
            bool: True if the relation is a non-strict order, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    @abstractmethod
    def isStrictOrder(self) -> bool:
        r"""
        Tells if the relation is a strict order.

        A strict order is a relation that is irreflexive and transitive or, equivalently,
        asymmetric and transitive. A typical example is :math:`<` on numbers. No relation
        is both a strict order and a non-strict order.

        Returns:
            bool: True if the relation is a strict order, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    def isPartialOrder(self) -> bool:
        r"""
        Tells if the relation is a partial order.

        A partial order is a non-strict order that is not total. In other words, it is a
        non-strict order for which some elements are incomparable:

        .. math::
            \exists x, y \in X : \neg ( x R y ) \wedge \neg ( y R x )

        Note that some authors call "partial orders" all non-strict orders, including the
        total ones.

        Returns:
            bool: True if the relation is a partial order, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        return self.isNonStrictOrder() and not self.isTotalOrder()

    @abstractmethod
    def isTotalOrder(self) -> bool:
        r"""
        Tells if the relation is a total order.

        A total order is a non-strict order for which no elements are incomparable:

        .. math::
            \nexists x, y \in X : \neg ( x R y ) \wedge \neg ( y R x )

        or, equivalently, for which all elements are comparable:

        .. math::
            \forall x, y \in X : x R y \vee y R x

        Returns:
            bool: True if the relation is a total order, False otherwise.

        Raises:
            NotImplementedError: if the answer is unknown.
        """
        ...

    def __invert__(self) -> "AbstractHomogeneousBinaryRelation":
        r"""
        Returns the complement (the negation) of this relation, :math:`\overline{R}`:

        .. math::
            x \overline{R} y \Leftrightarrow \neg ( x R y )

        Returns:
            AbstractHomogeneousBinaryRelation: the complement, `~R`.
        """
        return _Complement(self)

    def __and__(self, other) -> "AbstractHomogeneousBinaryRelation":
        r"""
        Returns the intersection (the conjunction) of this relation and another one:

        .. math::
            x (R \cap S) y \Leftrightarrow ( x R y \wedge x S y )

        Args:
            other (AbstractHomogeneousBinaryRelation): the relation :math:`S`, on the
                same set.

        Returns:
            AbstractHomogeneousBinaryRelation: the intersection, `R & S`.
        """
        return _Intersection(self, other)

    def __or__(self, other) -> "AbstractHomogeneousBinaryRelation":
        r"""
        Returns the union (the disjunction) of this relation and another one:

        .. math::
            x (R \cup S) y \Leftrightarrow ( x R y \vee x S y )

        Args:
            other (AbstractHomogeneousBinaryRelation): the relation :math:`S`, on the
                same set.

        Returns:
            AbstractHomogeneousBinaryRelation: the union, `R | S`.
        """
        return _Union(self, other)

    def getConverse(self) -> "AbstractHomogeneousBinaryRelation":
        r"""
        Returns the converse of this relation, :math:`R^T`, also called its transpose or
        its inverse:

        .. math::
            x R^T y \Leftrightarrow y R x

        Returns:
            AbstractHomogeneousBinaryRelation: the converse.
        """
        return _Converse(self)

    def __str__(self) -> str:
        """
        Returns a description of this relation, with its name.

        Returns:
            str: the description.
        """
        return f"AbstractHomogeneousBinaryRelation(name={self.name})"


def _raiseUndetermined(
    relation: AbstractHomogeneousBinaryRelation, adjective: str
) -> NoReturn:
    raise NotImplementedError(
        f"The known properties are not sufficient to determine if {relation.name} is {adjective}."
    )


def _isAnyTrue(*methods: Callable[[], bool]) -> bool | None:
    # A method raising a NotImplementedError has an unknown answer. Returns None when the
    # known answers do not allow to conclude.
    answers = [_callOrNone(method) for method in methods]
    if True in answers:
        return True
    return None if None in answers else False


def _areAllTrue(*methods: Callable[[], bool]) -> bool | None:
    # See _isAnyTrue.
    answers = [_callOrNone(method) for method in methods]
    if False in answers:
        return False
    return None if None in answers else True


def _callOrNone(method: Callable[[], bool]) -> bool | None:
    try:
        return method()
    except NotImplementedError:
        return None


def _areKnownToBeConverse(
    rel1: AbstractHomogeneousBinaryRelation, rel2: AbstractHomogeneousBinaryRelation
) -> bool:
    # When this function returns False, the two relations can still be the converse of
    # each other.
    if isinstance(rel1, _Converse) and rel1._rel1 is rel2:
        return True
    if isinstance(rel2, _Converse) and rel2._rel1 is rel1:
        return True
    if isinstance(rel1, _Complement) and isinstance(rel2, _Complement):
        # The complement of the converse is the converse of the complement.
        return _areKnownToBeConverse(rel1._rel1, rel2._rel1)
    return False


class _Intersection(AbstractHomogeneousBinaryRelation):
    # The properties of the intersection are deduced from those of the two relations,
    # R1 and R2, assuming that the set on which they are defined is not empty. This is
    # not always possible: a NotImplementedError is raised when the properties of R1 and
    # R2 do not allow to conclude.

    def __init__(
        self,
        rel1: AbstractHomogeneousBinaryRelation,
        rel2: AbstractHomogeneousBinaryRelation,
    ):
        super().__init__(name=f"Conjunction({rel1.name}, {rel2.name})")
        self._rel1 = rel1
        self._rel2 = rel2

    def _getRelationOfWhichItIsTheStrictPart(
        self,
    ) -> AbstractHomogeneousBinaryRelation | None:
        # Returns R if this intersection is known to be the strict part of a relation R,
        # that is, if it has the form (R and not Converse(R)). Otherwise, returns None.
        #
        # The strict part, S, of any relation R is asymmetric:
        #     x S y => not y R x => not y S x
        # It is transitive when R is transitive. If x S y and y S z, then
        #     - x R y and y R z, so x R z;
        #     - z R x is impossible: with x R y, it would give z R y, but y S z.
        # So, x S z.
        rel1, rel2 = self._rel1, self._rel2
        if isinstance(rel2, _Complement) and _areKnownToBeConverse(rel1, rel2._rel1):
            return rel1
        if isinstance(rel1, _Complement) and _areKnownToBeConverse(rel2, rel1._rel1):
            return rel2
        return None

    def isReflexive(self) -> bool:
        if self._getRelationOfWhichItIsTheStrictPart() is not None:
            return False  # because it is asymmetric
        # For all x: (x R1 x and x R2 x) <=> R1 and R2 are both reflexive.
        answer = _areAllTrue(self._rel1.isReflexive, self._rel2.isReflexive)
        if answer is None:
            _raiseUndetermined(self, "reflexive")
        return answer

    def isIrreflexive(self) -> bool:
        if self._getRelationOfWhichItIsTheStrictPart() is not None:
            return True  # because it is asymmetric
        rel1, rel2 = self._rel1, self._rel2
        answer = _isAnyTrue(rel1.isIrreflexive, rel2.isIrreflexive)
        if answer is True:
            return True
        if answer is False and _isAnyTrue(rel1.isReflexive, rel2.isReflexive):
            # When R1 is reflexive, x (R1 and R2) x <=> x R2 x. So, the intersection is
            # irreflexive if and only if R2 is irreflexive, which is not the case here.
            # The same holds when R1 and R2 are swapped.
            return False
        _raiseUndetermined(self, "irreflexive")

    def isTransitive(self) -> bool:
        if _areAllTrue(self._rel1.isTransitive, self._rel2.isTransitive):
            return True
        rel = self._getRelationOfWhichItIsTheStrictPart()
        if rel is not None and _callOrNone(rel.isTransitive):
            return True
        _raiseUndetermined(self, "transitive")

    def isSymmetric(self) -> bool:
        if _areKnownToBeConverse(self._rel1, self._rel2):
            # x (R and Converse(R)) y <=> (x R y and y R x) <=> y (R and Converse(R)) x
            return True
        if _areAllTrue(self._rel1.isSymmetric, self._rel2.isSymmetric):
            return True
        _raiseUndetermined(self, "symmetric")

    def isAsymmetric(self) -> bool:
        # A relation is asymmetric if and only if it is irreflexive and antisymmetric.
        answer = _areAllTrue(self.isIrreflexive, self.isAntisymmetric)
        if answer is None:
            _raiseUndetermined(self, "asymmetric")
        return answer

    def isAntisymmetric(self) -> bool:
        if self._getRelationOfWhichItIsTheStrictPart() is not None:
            return True  # because it is asymmetric
        # Any relation included in an antisymmetric relation is antisymmetric.
        if _isAnyTrue(self._rel1.isAntisymmetric, self._rel2.isAntisymmetric):
            return True
        _raiseUndetermined(self, "antisymmetric")

    def isEquivalence(self) -> bool:
        answer = _areAllTrue(self.isReflexive, self.isSymmetric, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "an equivalence")
        return answer

    def isPreorder(self) -> bool:
        answer = _areAllTrue(self.isReflexive, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "a preorder")
        return answer

    def isNonStrictOrder(self) -> bool:
        answer = _areAllTrue(self.isReflexive, self.isAntisymmetric, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "a non-strict order")
        return answer

    def isStrictOrder(self) -> bool:
        answer = _areAllTrue(self.isIrreflexive, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "a strict order")
        return answer

    def isTotalOrder(self) -> bool:
        if _isAnyTrue(self._rel1.isPartialOrder, self._rel2.isPartialOrder):
            # The elements that are incomparable for R1 or for R2 are also incomparable
            # for the intersection.
            return False
        if not self.isNonStrictOrder():
            return False
        _raiseUndetermined(self, "a total order")

    def __call__(self, x, y):
        return self._rel1(x, y) and self._rel2(x, y)


class _Union(AbstractHomogeneousBinaryRelation):
    # The properties of the union are deduced from those of the two relations, R1 and R2,
    # assuming that the set on which they are defined is not empty. This is not always
    # possible: a NotImplementedError is raised when they do not allow to conclude.

    def __init__(
        self,
        rel1: AbstractHomogeneousBinaryRelation,
        rel2: AbstractHomogeneousBinaryRelation,
    ):
        super().__init__(name=f"Disjunction({rel1.name}, {rel2.name})")
        self._rel1 = rel1
        self._rel2 = rel2

    def isReflexive(self) -> bool:
        rel1, rel2 = self._rel1, self._rel2
        answer = _isAnyTrue(rel1.isReflexive, rel2.isReflexive)
        if answer is True:
            return True
        if answer is False and _isAnyTrue(rel1.isIrreflexive, rel2.isIrreflexive):
            # When R1 is irreflexive, x (R1 or R2) x <=> x R2 x. So, the union is
            # reflexive if and only if R2 is reflexive, which is not the case here.
            # The same holds when R1 and R2 are swapped.
            return False
        _raiseUndetermined(self, "reflexive")

    def isIrreflexive(self) -> bool:
        # There is no x such that (x R1 x or x R2 x) <=> R1 and R2 are both irreflexive.
        answer = _areAllTrue(self._rel1.isIrreflexive, self._rel2.isIrreflexive)
        if answer is None:
            _raiseUndetermined(self, "irreflexive")
        return answer

    def isTransitive(self) -> bool:
        # Even when R1 and R2 are both transitive, the union can be transitive or not.
        _raiseUndetermined(self, "transitive")

    def isSymmetric(self) -> bool:
        if _areKnownToBeConverse(self._rel1, self._rel2):
            # x (R or Converse(R)) y <=> (x R y or y R x) <=> y (R or Converse(R)) x
            return True
        if _areAllTrue(self._rel1.isSymmetric, self._rel2.isSymmetric):
            return True
        _raiseUndetermined(self, "symmetric")

    def isAsymmetric(self) -> bool:
        # A relation is asymmetric if and only if it is irreflexive and antisymmetric.
        answer = _areAllTrue(self.isIrreflexive, self.isAntisymmetric)
        if answer is None:
            _raiseUndetermined(self, "asymmetric")
        return answer

    def isAntisymmetric(self) -> bool:
        # Any relation included in an antisymmetric relation is antisymmetric. So, the
        # union is not antisymmetric when R1 or R2 is not antisymmetric.
        if _areAllTrue(self._rel1.isAntisymmetric, self._rel2.isAntisymmetric) is False:
            return False
        _raiseUndetermined(self, "antisymmetric")

    def isEquivalence(self) -> bool:
        answer = _areAllTrue(self.isReflexive, self.isSymmetric, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "an equivalence")
        return answer

    def isPreorder(self) -> bool:
        answer = _areAllTrue(self.isReflexive, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "a preorder")
        return answer

    def isNonStrictOrder(self) -> bool:
        answer = _areAllTrue(self.isReflexive, self.isAntisymmetric, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "a non-strict order")
        return answer

    def isStrictOrder(self) -> bool:
        # Testing the asymmetry instead of the irreflexivity is equivalent, but allows
        # to conclude more often.
        answer = _areAllTrue(self.isAsymmetric, self.isTransitive)
        if answer is None:
            _raiseUndetermined(self, "a strict order")
        return answer

    def isTotalOrder(self) -> bool:
        if not self.isNonStrictOrder():
            return False
        _raiseUndetermined(self, "a total order")

    def __call__(self, x, y):
        return self._rel1(x, y) or self._rel2(x, y)


class _Complement(AbstractHomogeneousBinaryRelation):
    # The properties of the complement are deduced from those of the relation, assuming
    # that the set on which it is defined is not empty. This is not always possible: a
    # NotImplementedError is raised when they do not allow to conclude.

    def __init__(self, rel1: AbstractHomogeneousBinaryRelation):
        super().__init__(name=f"Negation({rel1.name})")
        self._rel1 = rel1

    def isReflexive(self) -> bool:
        return self._rel1.isIrreflexive()

    def isIrreflexive(self) -> bool:
        return self._rel1.isReflexive()

    def isTransitive(self) -> bool:
        _raiseUndetermined(self, "transitive")

    def isSymmetric(self) -> bool:
        return self._rel1.isSymmetric()

    def isAsymmetric(self) -> bool:
        # A relation is asymmetric if and only if it is irreflexive and antisymmetric.
        return self.isIrreflexive() and self.isAntisymmetric()

    def isAntisymmetric(self) -> bool:
        _raiseUndetermined(self, "antisymmetric")

    def isEquivalence(self) -> bool:
        return self.isReflexive() and self.isSymmetric() and self.isTransitive()

    def isPreorder(self) -> bool:
        return self.isReflexive() and self.isTransitive()

    def isNonStrictOrder(self) -> bool:
        return self.isReflexive() and self.isAntisymmetric() and self.isTransitive()

    def isStrictOrder(self) -> bool:
        return self.isIrreflexive() and self.isTransitive()

    def isTotalOrder(self) -> bool:
        if not self.isNonStrictOrder():
            return False
        _raiseUndetermined(self, "a total order")

    def __call__(self, x, y):
        return not (self._rel1(x, y))


class _Converse(AbstractHomogeneousBinaryRelation):
    # x Converse(R) y <=> y R x. The definitions of all the properties below are
    # unchanged when the two arguments of the relation are swapped. So, the converse has
    # exactly the same properties as the relation itself.

    def __init__(self, rel1: AbstractHomogeneousBinaryRelation):
        super().__init__(name=f"Converse({rel1.name})")
        self._rel1 = rel1

    def isReflexive(self) -> bool:
        return self._rel1.isReflexive()

    def isIrreflexive(self) -> bool:
        return self._rel1.isIrreflexive()

    def isTransitive(self) -> bool:
        return self._rel1.isTransitive()

    def isSymmetric(self) -> bool:
        return self._rel1.isSymmetric()

    def isAsymmetric(self) -> bool:
        return self._rel1.isAsymmetric()

    def isAntisymmetric(self) -> bool:
        return self._rel1.isAntisymmetric()

    def isEquivalence(self) -> bool:
        return self._rel1.isEquivalence()

    def isPreorder(self) -> bool:
        return self._rel1.isPreorder()

    def isNonStrictOrder(self) -> bool:
        return self._rel1.isNonStrictOrder()

    def isStrictOrder(self) -> bool:
        return self._rel1.isStrictOrder()

    def isPartialOrder(self) -> bool:
        return self._rel1.isPartialOrder()

    def isTotalOrder(self) -> bool:
        return self._rel1.isTotalOrder()

    def __call__(self, x, y):
        return self._rel1(y, x)
