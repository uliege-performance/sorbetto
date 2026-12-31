# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from ._abstract_flavor import AbstractFlavor
from ._abstract_numeric_flavor import AbstractNumericFlavor
from ._abstract_symbolic_flavor import AbstractSymbolicFlavor
from ._best_value_flavor import BestValueFlavor
from ._correlation_flavor import CorrelationFlavor
from ._entity_flavor import EntityFlavor
from ._no_skills_equivalence_flavor import NoSkillsEquivalenceFlavor
from ._ranking_flavor import RankingFlavor
from ._skill_flavor import SkillFlavor
from ._value_flavor import ValueFlavor
from ._worst_value_flavor import WorstValueFlavor

__all__ = [
    "AbstractFlavor",
    "AbstractNumericFlavor",
    "AbstractSymbolicFlavor",
    "WorstValueFlavor",
    "CorrelationFlavor",
    "EntityFlavor",
    "RankingFlavor",
    "SkillFlavor",
    "BestValueFlavor",
    "ValueFlavor",
    "NoSkillsEquivalenceFlavor",
]
