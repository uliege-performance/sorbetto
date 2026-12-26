# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

from sorbetto.core import Named


class AbstractHomogeneousBinaryRelation(ABC, Named):
    def __init__(self, name: str | None = None):
        ABC.__init__(self)
        default_name = "unnamed homogeneous binary relation"
        Named.__init__(self, default_name, name)

    # TODO: should we have some tolerance in the following methods ? Instead of bool, one could have something like {yes, perhaps, no}.
    @abstractmethod
    def __call__(self, x, y) -> bool: ...

    @abstractmethod
    def isReflexive(self) -> bool: ...

    @abstractmethod
    def isIrreflexive(self) -> bool: ...

    @abstractmethod
    def isTransitive(self) -> bool: ...

    @abstractmethod
    def isSymmetric(self) -> bool: ...

    @abstractmethod
    def isAsymmetric(self) -> bool: ...

    @abstractmethod
    def isAntisymmetric(self) -> bool: ...

    @abstractmethod
    def isEquivalence(self) -> bool: ...

    @abstractmethod
    def isPreorder(self) -> bool: ...

    @abstractmethod
    def isOrder(self) -> bool: ...

    @abstractmethod
    def isPartialOrder(self) -> bool: ...

    @abstractmethod
    def isTotalOrder(self) -> bool: ...

    def __invert__(self) -> "AbstractHomogeneousBinaryRelation":
        return _Complement(self)

    def __and__(self, other) -> "AbstractHomogeneousBinaryRelation":
        return _Intersection(self, other)

    def __or__(self, other) -> "AbstractHomogeneousBinaryRelation":
        return _Union(self, other)

    def getDual(self):
        return _Dual(self)

    def __str__(self):
        return f"AbstractHomogeneousBinaryRelation(name={self.name})"


class _Intersection(AbstractHomogeneousBinaryRelation):
    def __init__(
        self,
        rel1: AbstractHomogeneousBinaryRelation,
        rel2: AbstractHomogeneousBinaryRelation,
    ):
        super().__init__(name=f"Conjunction({rel1.name}, {rel2.name})")
        self._rel1 = rel1
        self._rel2 = rel2

    def isReflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isIrreflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTransitive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isSymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAsymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAntisymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isEquivalence(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPreorder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPartialOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTotalOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def __call__(self, x, y):
        return self._rel1(x, y) and self._rel2(x, y)


class _Union(AbstractHomogeneousBinaryRelation):
    def __init__(
        self,
        rel1: AbstractHomogeneousBinaryRelation,
        rel2: AbstractHomogeneousBinaryRelation,
    ):
        super().__init__(name=f"Disjonction({rel1.name}, {rel2.name})")
        self._rel1 = rel1
        self._rel2 = rel2

    def isReflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isIrreflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTransitive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isSymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAsymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAntisymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isEquivalence(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPreorder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPartialOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTotalOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def __call__(self, x, y):
        return self._rel1(x, y) or self._rel2(x, y)


class _Complement(AbstractHomogeneousBinaryRelation):
    def __init__(self, rel1: AbstractHomogeneousBinaryRelation):
        super().__init__(name=f"Negation({rel1.name})")
        self._rel1 = rel1

    def isReflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isIrreflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTransitive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isSymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAsymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAntisymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isEquivalence(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPreorder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPartialOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTotalOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def __call__(self, x, y):
        return not (self._rel1(x, y))


class _Dual(AbstractHomogeneousBinaryRelation):
    def __init__(self, rel1: AbstractHomogeneousBinaryRelation):
        super().__init__(name=f"Dual({rel1.name})")
        self._rel1 = rel1

    def isReflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isIrreflexive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTransitive(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isSymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAsymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isAntisymmetric(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isEquivalence(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPreorder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isPartialOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def isTotalOrder(self) -> bool:
        raise NotImplementedError()  # TODO: implement this!

    def __call__(self, x, y):
        return self._rel1(y, x)
