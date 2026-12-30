# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import itertools

import pytest

from sorbetto.math import AbstractHomogeneousBinaryRelation


class _FiniteRelation(AbstractHomogeneousBinaryRelation):
    """A relation on {0, ..., n-1}, whose properties are checked by brute force."""

    def __init__(self, n: int, pairs):
        super().__init__("finite relation")
        self._elements = range(n)
        self._pairs = frozenset(pairs)

    def __call__(self, x, y) -> bool:
        return (x, y) in self._pairs

    def isReflexive(self) -> bool:
        return all(self(x, x) for x in self._elements)

    def isIrreflexive(self) -> bool:
        return not any(self(x, x) for x in self._elements)

    def isTransitive(self) -> bool:
        return all(
            self(x, z) for x, y in self._pairs for z in self._elements if self(y, z)
        )

    def isSymmetric(self) -> bool:
        return all(self(y, x) for x, y in self._pairs)

    def isAsymmetric(self) -> bool:
        return not any(self(y, x) for x, y in self._pairs)

    def isAntisymmetric(self) -> bool:
        return not any(self(y, x) for x, y in self._pairs if x != y)

    def isEquivalence(self) -> bool:
        return self.isReflexive() and self.isSymmetric() and self.isTransitive()

    def isPreorder(self) -> bool:
        return self.isReflexive() and self.isTransitive()

    def isNonStrictOrder(self) -> bool:
        return self.isPreorder() and self.isAntisymmetric()

    def isStrictOrder(self) -> bool:
        return self.isIrreflexive() and self.isTransitive()

    def isTotalOrder(self) -> bool:
        return self.isNonStrictOrder() and all(
            self(x, y) or self(y, x) for x in self._elements for y in self._elements
        )


def _getAllRelations(n: int) -> list[_FiniteRelation]:
    pairs = list(itertools.product(range(n), repeat=2))
    return [
        _FiniteRelation(n, itertools.compress(pairs, selection))
        for selection in itertools.product([False, True], repeat=len(pairs))
    ]


# All the relations on 1 or 2 elements, and some of the 512 relations on 3 elements.
RELATIONS = {
    1: _getAllRelations(1),
    2: _getAllRelations(2),
    3: _getAllRelations(3)[::7],
}


METHOD_NAMES = [
    "isReflexive",
    "isIrreflexive",
    "isTransitive",
    "isSymmetric",
    "isAsymmetric",
    "isAntisymmetric",
    "isEquivalence",
    "isPreorder",
    "isNonStrictOrder",
    "isStrictOrder",
    "isPartialOrder",
    "isTotalOrder",
]


@pytest.mark.parametrize("method_name", METHOD_NAMES)
def test_properties_of_intersection(method_name):
    answers = set()
    for n, relations in RELATIONS.items():
        for rel1, rel2 in itertools.product(relations, repeat=2):
            try:
                answer = getattr(rel1 & rel2, method_name)()
            except NotImplementedError:
                continue  # the properties of rel1 and rel2 do not allow to conclude
            expected = _FiniteRelation(n, rel1._pairs & rel2._pairs)
            assert answer == getattr(expected, method_name)()
            answers.add(answer)
    if method_name == "isTotalOrder":
        # The intersection of two total orders is total only when they are equal.
        assert answers == {False}
    else:
        assert True in answers


def test_undetermined_property_of_intersection():
    # Neither relation is symmetric. The first intersection is, but not the second one.
    rel1 = _FiniteRelation(2, [(0, 1)])
    rel2 = _FiniteRelation(2, [(1, 0)])
    for intersection in (rel1 & rel2, rel1 & rel1):
        with pytest.raises(NotImplementedError):
            intersection.isSymmetric()


@pytest.mark.parametrize("method_name", METHOD_NAMES)
def test_properties_of_converse(method_name):
    for n, relations in RELATIONS.items():
        for rel in relations:
            expected = _FiniteRelation(n, [(y, x) for x, y in rel._pairs])
            answer = getattr(rel.getConverse(), method_name)()
            assert answer == getattr(expected, method_name)()


@pytest.mark.parametrize("method_name", METHOD_NAMES)
def test_properties_of_complement(method_name):
    for n, relations in RELATIONS.items():
        pairs = set(itertools.product(range(n), repeat=2))
        for rel in relations:
            expected = _FiniteRelation(n, pairs - rel._pairs)
            try:
                answer = getattr(~rel, method_name)()
            except NotImplementedError:
                # These methods can always conclude.
                assert method_name not in (
                    "isReflexive",
                    "isIrreflexive",
                    "isSymmetric",
                )
                continue
            assert answer == getattr(expected, method_name)()


def test_intersection_with_the_converse_is_symmetric():
    for relations in RELATIONS.values():
        for rel in relations:
            converse = rel.getConverse()
            for intersection in (
                rel & converse,
                converse & rel,
                ~rel & ~converse,
                ~converse & ~rel,
            ):
                assert intersection.isSymmetric()
            # This is not true for all relations.
            if not rel.isSymmetric():
                with pytest.raises(NotImplementedError):
                    (~rel & converse).isSymmetric()


def test_intersection_with_the_converse_when_the_symmetry_is_unknown():
    rel1 = _FiniteRelation(2, [(0, 0), (0, 1)])
    rel2 = _FiniteRelation(2, [(0, 1), (1, 1)])
    rel = rel1 & rel2
    with pytest.raises(NotImplementedError):
        rel.isSymmetric()
    assert (rel & rel.getConverse()).isSymmetric()


@pytest.mark.parametrize("method_name", METHOD_NAMES)
def test_properties_of_union(method_name):
    answers = set()
    for n, relations in RELATIONS.items():
        for rel1, rel2 in itertools.product(relations, repeat=2):
            try:
                answer = getattr(rel1 | rel2, method_name)()
            except NotImplementedError:
                # This method can always conclude.
                assert method_name != "isIrreflexive"
                continue
            expected = _FiniteRelation(n, rel1._pairs | rel2._pairs)
            assert answer == getattr(expected, method_name)()
            answers.add(answer)
    # The union of two relations is never known to be transitive or antisymmetric.
    if method_name in ("isReflexive", "isIrreflexive", "isSymmetric"):
        assert True in answers
    elif method_name != "isTransitive":
        assert answers == {False}


def test_union_with_the_converse_is_symmetric():
    for relations in RELATIONS.values():
        for rel in relations:
            converse = rel.getConverse()
            for union in (
                rel | converse,
                converse | rel,
                ~rel | ~converse,
                ~converse | ~rel,
            ):
                assert union.isSymmetric()


def test_union_with_a_relation_whose_properties_are_unknown():
    unknown = _FiniteRelation(2, [(0, 0)]) & _FiniteRelation(2, [(1, 1)])
    with pytest.raises(NotImplementedError):
        unknown.isIrreflexive()
    # The order of the two relations does not matter.
    reflexive = _FiniteRelation(2, [(0, 0), (1, 1)])
    for union in (unknown | reflexive, reflexive | unknown):
        assert union.isReflexive()
        assert not union.isIrreflexive()


def test_non_strict_orders_are_either_partial_or_total():
    total = _FiniteRelation(2, [(0, 0), (0, 1), (1, 1)])
    partial = _FiniteRelation(2, [(0, 0), (1, 1)])
    strict = _FiniteRelation(2, [(0, 1)])
    for rel, expected in (
        (total, (True, False, True)),
        (partial, (True, True, False)),
        (strict, (False, False, False)),
    ):
        answer = (rel.isNonStrictOrder(), rel.isPartialOrder(), rel.isTotalOrder())
        assert answer == expected
    assert (total & partial).isPartialOrder()


def test_intersection_with_a_relation_whose_properties_are_unknown():
    unknown = _FiniteRelation(2, [(0, 0)]) | _FiniteRelation(2, [(1, 1)])
    for method in (unknown.isReflexive, unknown.isAntisymmetric):
        with pytest.raises(NotImplementedError):
            method()
    # The order of the two relations does not matter.
    asymmetric = _FiniteRelation(2, [(0, 1)])
    for intersection in (unknown & asymmetric, asymmetric & unknown):
        assert not intersection.isReflexive()
        assert intersection.isIrreflexive()
        assert intersection.isAntisymmetric()
        assert intersection.isAsymmetric()
        assert not intersection.isNonStrictOrder()


def test_strict_and_non_strict_orders():
    non_strict = _FiniteRelation(2, [(0, 0), (0, 1), (1, 1)])
    strict = _FiniteRelation(2, [(0, 1)])
    neither = _FiniteRelation(2, [(0, 0), (0, 1)])
    for rel, expected in (
        (non_strict, (True, False)),
        (strict, (False, True)),
        (neither, (False, False)),
    ):
        assert (rel.isNonStrictOrder(), rel.isStrictOrder()) == expected
        converse = rel.getConverse()
        assert (converse.isNonStrictOrder(), converse.isStrictOrder()) == expected


def test_strict_part():
    for relations in RELATIONS.values():
        for rel in relations:
            converse = rel.getConverse()
            for strict_part, pairs in (
                (rel & ~converse, rel._pairs - {(y, x) for x, y in rel._pairs}),
                (~converse & rel, rel._pairs - {(y, x) for x, y in rel._pairs}),
                (~rel & converse, {(y, x) for x, y in rel._pairs} - rel._pairs),
                (converse & ~rel, {(y, x) for x, y in rel._pairs} - rel._pairs),
            ):
                expected = _FiniteRelation(rel._elements.stop, pairs)
                assert expected.isAsymmetric() and strict_part.isAsymmetric()
                assert not strict_part.isReflexive()
                if rel.isTransitive():
                    assert expected.isStrictOrder() and strict_part.isStrictOrder()
                elif not expected.isTransitive():
                    with pytest.raises(NotImplementedError):
                        strict_part.isTransitive()
