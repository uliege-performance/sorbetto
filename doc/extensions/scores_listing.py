# Copyright (c) 2027-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

"""
Sphinx extension providing the directive `scores-listing`: an alphabetical table of all the
scores and performance orderings implemented in Sorbetto. The table is built from the code, so
it does not have to be updated when a method is added.
"""

import importlib
import inspect
import pkgutil
import re
import unicodedata
from dataclasses import dataclass, field

from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

import sorbetto
from sorbetto.performance import AbstractScore
from sorbetto.ranking import PerformanceOrderingsInducedByRankingScores, RankingScore

logger = logging.getLogger(__name__)

# The names are those of the objects returned by the methods, called with these arguments.
ARGUMENTS = {
    "priorPos": 0.3,
    "ratePos": 0.3,
    "rankingScore": RankingScore.getAccuracy(),
    "theta": 1.0,
    "weightClassPos": 0.5,
    "weightPos": 0.5,
}

# The name and the abbreviation or symbol, when those of the returned object depend on the
# value of an argument.
GENERIC_NAMES = {
    "getCohenCorrected": ("Cohen-corrected version of a score", ""),
    "getF": ("F-score", r"$F_\beta$"),
    "getInverseF": ("Inverse F-score", r"$F_\beta$-Inv"),
    "getSimilarityCoefficientsS": ("Similarity Coefficients S", r"$S_\theta$"),
    "getSimilarityCoefficientsT": ("Similarity Coefficients T", r"$T_\theta$"),
    "getWeightedAccuracy": ("Weighted Accuracy", "WA"),
}


@dataclass
class Row:
    name: str
    short: str
    scores: list[str] = field(default_factory=list)
    orderings: list[str] = field(default_factory=list)


def _getClassesOfScores() -> dict[str, type]:
    # All public classes of scores, with the path under which they are documented.
    classes = {}
    for package_name in _getSubpackages():
        package = importlib.import_module(package_name)
        for name in getattr(package, "__all__", []):
            cls = getattr(package, name)
            if inspect.isclass(cls) and issubclass(cls, AbstractScore):
                classes[f"{package_name}.{name}"] = cls
    return classes


def _getSubpackages() -> list[str]:
    modules = pkgutil.iter_modules(sorbetto.__path__, "sorbetto.")
    return [module.name for module in modules if module.ispkg]


def _getGetters(cls: type) -> dict:
    # Only the methods defined in this class, and not the inherited ones.
    return {
        name: member.__func__
        for name, member in vars(cls).items()
        if name.startswith("get") and isinstance(member, staticmethod)
    }


def _describe(score: AbstractScore) -> tuple[str, str]:
    name = score.name[0].upper() + score.name[1:]
    return name, score.symbol or score.abbreviation or ""


def _describeGetter(method_name: str, getter) -> tuple[str, str]:
    if method_name in GENERIC_NAMES:
        return GENERIC_NAMES[method_name]
    try:
        parameters = inspect.signature(getter).parameters
        kwargs = {
            name: ARGUMENTS[name]
            for name, parameter in parameters.items()
            if parameter.default is inspect.Parameter.empty
        }
        if "priorPos" in parameters:
            # It is either required, or an alternative to ratePos.
            kwargs["priorPos"] = ARGUMENTS["priorPos"]
        result = getter(**kwargs)
        return _describe(result if isinstance(result, AbstractScore) else result.score)
    except Exception as e:
        logger.warning(
            "scores-listing: the name of the score given by %s is unknown (%r). Add its "
            "arguments to ARGUMENTS or its name to GENERIC_NAMES.",
            method_name,
            e,
        )
        return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", method_name[3:]), ""


def getRows() -> list[Row]:
    """
    Returns the rows of the table, sorted by name. The methods with the same name, in different
    classes, are in the same row.
    """
    rows: dict[str, Row] = {}

    def getRow(method_name, getter) -> Row:
        if method_name not in rows:
            rows[method_name] = Row(*_describeGetter(method_name, getter))
        return rows[method_name]

    for path, cls in _getClassesOfScores().items():
        for method_name, getter in _getGetters(cls).items():
            row = getRow(method_name, getter)
            row.scores.append(f":meth:`~{path}.{method_name}` (:class:`~{path}`)")
        if not inspect.isabstract(cls) and all(
            parameter.default is not inspect.Parameter.empty
            for parameter in inspect.signature(cls).parameters.values()
        ):
            # A class without any required argument is a score by itself.
            rows[path] = Row(*_describe(cls()), scores=[f":class:`~{path}`"])

    cls = PerformanceOrderingsInducedByRankingScores
    path = f"sorbetto.ranking.{cls.__name__}"
    for method_name, getter in _getGetters(cls).items():
        row = getRow(method_name, getter)
        row.orderings.append(f":meth:`~{path}.{method_name}`")

    def key(row: Row) -> str:
        decomposed = unicodedata.normalize("NFKD", row.name.casefold())
        return "".join(c for c in decomposed if not unicodedata.combining(c))

    return sorted(rows.values(), key=key)


def _toRst(text: str) -> str:
    # Converts $...$ into the math role. The escaped spaces separate it from the other text.
    return re.sub(r"\$([^$]+)\$", r"\\ :math:`\1`\\ ", text)


class ScoresListing(SphinxDirective):
    def run(self):
        # The page is read again when one of these files changes.
        self.env.note_dependency(__file__)
        for cls in (
            *_getClassesOfScores().values(),
            PerformanceOrderingsInducedByRankingScores,
        ):
            self.env.note_dependency(inspect.getsourcefile(cls))

        lines = [
            ".. list-table::",
            "   :header-rows: 1",
            "   :widths: 40 60",
            "",
            "   * - Name",
            "     - Methods",
        ]
        for row in getRows():
            short = f" ({_toRst(row.short)})" if row.short else ""
            lines.append(f"   * - {row.name}{short}")
            # There are too many characters in the names of the methods to put the scores and
            # the orderings in different columns. So, there is one link per line.
            links = [f"Score: {link}" for link in row.scores]
            links += [f"Ordering: {link}" for link in row.orderings]
            lines.append(f"     - | {links[0]}")
            lines += [f"       | {link}" for link in links[1:]]
        return self.parse_text_to_nodes("\n".join(lines))


def setup(app):
    app.add_directive("scores-listing", ScoresListing)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
