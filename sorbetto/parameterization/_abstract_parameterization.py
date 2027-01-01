# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import numpy as np

from sorbetto.core import Named
from sorbetto.geometry import AbstractGeometricObject2D, Point
from sorbetto.importance import (
    BilinearImportanceSurface,
    ConstraintCanonical,
    ConstraintLinearHomogeneousOnImportance,
    Importance,
    LinearInterpolationOfImportances,
)
from sorbetto.performance import (
    PerformanceOrderingInducedByScores,
)
from sorbetto.performance._constraint_fixed_class_priors import (
    ConstraintFixedClassPriors,
)
from sorbetto.performance._constraint_fixed_prediction_rates import (
    ConstraintFixedPredictionRates,
)
from sorbetto.ranking import RankingScore
from sorbetto.ranking._ranking_score_inducing_ordering import (
    getRankingScoreInducingOrdering,
)


class AbstractParameterization(ABC, Named):
    """
    This is the base class for all possible ways of mapping all (or a subset of)
    4D importances (that is some application-related preferences) onto 2D Tiles.
    This mechanism allows to map ranking scores, importance values, performance
    orderings, and rankings onto Tiles.

    All ranking scores inducing the same performance ordering should be mapped
    to the same point. It is recommended that the subclasses implement continuous
    mappings between the four importance values and the two parameters.

    Also, it is recommended that:
    (1) the ranking scores giving no importance at all to the true positives are
    mapped to points on the left border (minimal value for the first parameter);
    (2) the ranking scores giving no importance at all to the true negatives are
    mapped to points on the right border (maximal value for the first parameter);
    (3) the ranking scores giving no importance at all to the false positives are
    mapped to points on the lower border (minimal value for the second parameter);
    and (4) the ranking scores giving no importance at all to the false negatives
    are mapped to points on the upper border (maximal value for the second parameter).

    An example of parameterization is the "default" parameterization
    :math:`(x, y)=(a(I), b(I))` that has been defined in :cite:t:`Pierard2024TheTile-arxiv`.
    """

    def __init__(self, name: str | None = None):
        """
        Constructor.

        Args:
            name (str | None, optional): the name of the parameterization.
        """
        ABC.__init__(self)
        Named.__init__(self, "unnamed parameterization", name)

    @abstractmethod
    def getNameParameter1(self) -> str:
        """
        Returns the name of the first parameter (the horizontal coordinate, :math:`x`, in Tiles)

        Returns:
            str: The name of the first parameter.
        """
        ...

    @abstractmethod
    def getNameParameter2(self) -> str:
        """
        Returns the name of the second parameter (the vertical coordinate, :math:`y`, in Tiles)

        Returns:
            str: The name of the second parameter.
        """
        ...

    @abstractmethod
    def getBoundsParameter1(self) -> tuple[float, float]:
        r"""
        Returns the bounds for the first parameter (the horizontal coordinate, :math:`x`, in Tiles)

        Returns:
            tuple[float, float]: The bounds :math:`(\min_x, \max_x)` for the first parameter, with :math:`\min_x < \max_x`.
        """
        ...

    @abstractmethod
    def getBoundsParameter2(self) -> tuple[float, float]:
        r"""
        Returns the bounds for the second parameter (the vertical coordinate, :math:`y`, in Tiles)

        Returns:
            tuple[float, float]: The bounds :math:`(\min_y, \max_y)` for the second parameter, with :math:`\min_y < \max_y`.
        """
        ...

    def getExtent(self) -> tuple[float, float, float, float]:
        r"""
        The axis-aligned bounding box, :math:`(\min_x, \max_x, \min_y, \max_y)`,
        of Tiles with this parameterization :math:`(x, y)`. This bounding box is
        such that :math:`\min_x < \max_x` and :math:`\min_y < \max_y`.

        Returns:
            tuple[float, float, float, float]: The axis-aligned bounding box.
        """
        min_x, max_x = self.getBoundsParameter1()
        assert min_x < max_x
        min_y, max_y = self.getBoundsParameter2()
        assert min_y < max_y
        return (min_x, max_x, min_y, max_y)

    def getImportance(
        self,
        param1: float,
        param2: float,
        constraintOnImportances: ConstraintLinearHomogeneousOnImportance,
    ) -> Importance:
        """
        Returns the importance that corresponds to the given parameters and that satisfies the
        given constraint. See :meth:`getImportanceVectorized`.

        Args:
            param1 (float): The first parameter.
            param2 (float): The second parameter.
            constraintOnImportances (ConstraintLinearHomogeneousOnImportance): The constraint.

        Raises:
            RuntimeError: if the constraint is not valid, see
                :meth:`sorbetto.importance.ConstraintLinearHomogeneousOnImportance.isValid`.

        Returns:
            Importance: The importance.
        """
        assert isinstance(param1, float)
        assert isinstance(param2, float)
        values = self.getImportanceVectorized(
            np.array([param1]), np.array([param2]), constraintOnImportances
        )
        return Importance(*values[0].tolist())

    @abstractmethod
    def getImportanceVectorized(
        self,
        param1: np.ndarray,
        param2: np.ndarray,
        constraintOnImportances: ConstraintLinearHomogeneousOnImportance,
    ) -> np.ndarray:
        r"""
        Computes the importances that correspond to the given parameters and that satisfy the
        given constraint.

        All the importances that correspond to given parameters lead to the same performance
        ordering, but to different values for the ranking scores. The constraint determines
        which one is chosen, up to a positive scale. Here, the scale is such that the four
        importance values sum up to 2. So, with :class:`sorbetto.importance.ConstraintCanonical`,
        :math:`I(tn) + I(tp) = I(fp) + I(fn) = 1`.

        This needs to be implemented by subclasses.

        Args:
            param1 (np.ndarray): The first parameter array.
            param2 (np.ndarray): The second parameter array, of the same shape.
            constraintOnImportances (ConstraintLinearHomogeneousOnImportance): The constraint.
                For example, :class:`sorbetto.importance.ConstraintImportanceAdaptedToClassPriors`
                or :class:`sorbetto.importance.ConstraintImportanceAdaptedToPredictionRates`.

        Raises:
            RuntimeError: if the constraint is not valid, see
                :meth:`sorbetto.importance.ConstraintLinearHomogeneousOnImportance.isValid`.

        Returns:
            np.ndarray: The importances. The shape is the one of the parameters, with an
                additional last axis that corresponds to (itn, ifp, ifn, itp).
        """
        ...

    def getCanonicalRankingScore(self, param1: float, param2: float) -> RankingScore:
        importance = self.getImportance(param1, param2, ConstraintCanonical())
        return RankingScore(importance)

    @abstractmethod
    def getValueParameter1(self, rankingScore: RankingScore) -> float:
        """
        Returns the value of the first parameter (the horizontal coordinate, :math:`x`, in Tiles)
        corresponding to the given ranking score.

        Args:
            rankingScore (RankingScore): The ranking score.

        Returns:
            float: The value of the first parameter.
        """
        ...

    @abstractmethod
    def getValueParameter2(self, rankingScore: RankingScore) -> float:
        """
        Returns the value of the second parameter (the vertical coordinate, :math:`y`, in Tiles)
        corresponding to the given ranking score.

        Args:
            rankingScore (RankingScore): The ranking score.

        Returns:
            float: The value of the second parameter.
        """
        ...

    def locateRankingScore(self, rankingScore: RankingScore) -> Point:
        """
        Locates any *Ranking Score*.
        """
        assert isinstance(rankingScore, RankingScore)
        param1 = self.getValueParameter1(rankingScore)
        param2 = self.getValueParameter2(rankingScore)
        assumption = rankingScore.constraint
        if assumption is not None:
            return Point(param1, param2, None, assumption)
        else:
            return Point(param1, param2)

    def locateOrdering(self, ordering: PerformanceOrderingInducedByScores) -> Point:
        r"""
        Locates the performance ordering induced by a single score, which is either a ranking
        score, :math:`R_I`, or a transformation of it, :math:`f \circ R_I`, such that :math:`f`
        is strictly increasing on :math:`(0,1)`. In both cases, this is the location of
        :math:`R_I`.

        Args:
            ordering (PerformanceOrderingInducedByScores): the performance ordering.

        Returns:
            Point: the location. The constraint of the score, if any, is an assumption.

        Raises:
            TypeError: if the score is neither a ranking score nor a transformation of it.
            ValueError: if the ordering is induced by several scores, or if the transformation
                is not strictly increasing on the open interval (0, 1).
        """
        rankingScore = getRankingScoreInducingOrdering(ordering)
        param1 = self.getValueParameter1(rankingScore)
        param2 = self.getValueParameter2(rankingScore)
        assumption = ordering.score.constraint
        if assumption is not None:
            return Point(param1, param2, None, assumption)
        else:
            return Point(param1, param2)

    @abstractmethod
    def locateBilinearImportanceSurface(
        self,
        surface: BilinearImportanceSurface,
        should_be_a_line: bool,
        assumption=None,
    ) -> AbstractGeometricObject2D:
        """
        Determines the curve that corresponds to the given bilinear surface in the
        space of importances. The curve has the same name as the surface.

        Args:
            surface (BilinearImportanceSurface): the surface in the space of importances.
            should_be_a_line (bool): True if it is known in advance that the curve is a
                line with this parameterization. This allows the implementation to ignore
                the rounding errors that would prevent it from being recognized as such.
                False if the curve is not a line, or if this is not known.
            assumption (optional): the assumption under which the curve is valid (e.g.,
                a constraint on the class priors or on the prediction rates). Defaults
                to None.

        Returns:
            AbstractGeometricObject2D: the corresponding curve with this parameterization.
        """
        ...

    @abstractmethod
    def locateLinearInterpolationOfImportances(
        self, importances: LinearInterpolationOfImportances, name=None, assumption=None
    ) -> AbstractGeometricObject2D:
        """
        Determines the curve that corresponds to the given line segment in the
        space of importances.

        Args:
                importances (LinearInterpolationOfImportances): the line segment in the
            space of importances.
            name (_type_, optional): _description_. Defaults to None.
            assumption (_type_, optional): _description_. Defaults to None.

        Returns:
                AbstractGeometricObject2D: the corresponding curve with this parameterization.
        """
        ...

    def locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors(
        self, priorPos: float
    ) -> AbstractGeometricObject2D:
        r"""
        Locates the set of performance orderings induced by ranking scores that put all no-skill
        performances, for given class priors :math:`(\pi_-, \pi_+)`, on an equal footing is given by

        .. math::
            \left\{ \pi_+^2 I(tp) I(fn) = \pi_-^2 I(tn) I(fp) \right\}


        See :cite:t:`Pierard2024TheTile-arxiv`, Figure 6, left.
        # See Theorem 3 of :cite:t:`Pierard2025TheManifold-unpublished`.
        # See :cite:t:`Pierard2024TheTile-arxiv`, Figure 8.

        Args:
            priorPos (float): the prior of the positive class, :math:`\pi_+`

        Returns:
            AbstractGeometricObject2D: The locus (a curve).
        """
        assert isinstance(priorPos, float)
        assert 0.0 <= priorPos and priorPos <= 1.0
        priorNeg = 1.0 - priorPos
        i1 = Importance(priorPos, 0.0, priorNeg, 0.0)
        i2 = Importance(0.0, priorPos, 0.0, priorNeg)
        # Let I = k I1 + (1-k) I2. We have:
        # I(tn) = k priorPos
        # I(fp) = (1-k) priorPos
        # I(fn) = k priorNeg
        # I(tp) = (1-k) priorNeg
        # It is easy to see that this importance satisfies
        # priorPos^2 I(tp) I(fn) = priorNeg^2 I(tn) I(fp).
        # This is why we can implement this method as follows.
        i = LinearInterpolationOfImportances(i1, i2)
        name = "locus of performance orderings putting all no-skill performances with the class priors ({:g}, {:g}) on an equal footing".format(
            priorNeg, priorPos
        )
        assumption = ConstraintFixedClassPriors(priorPos=priorPos)
        return self.locateLinearInterpolationOfImportances(i, name, assumption)

    def locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates(
        self, ratePos: float
    ) -> AbstractGeometricObject2D:
        r"""
        Locates the set of performance orderings induced by ranking scores that put all no-skill
        performances, for given prediction rates :math:`(\tau_-, \tau_+)`, on an equal footing is given by

        .. math::
            \left\{ \tau_+^2 I(tp) I(fp) = \tau_-^2 I(tn) I(fn) \right\}

        See :cite:t:`Pierard2024TheTile-arxiv`, Figure 6, right.
        # See Theorem 4 of :cite:t:`Pierard2025TheManifold-unpublished`.

        Args:
            ratePos (float): the prediction rate for the positive class, :math:`\tau_+`

        Returns:
            AbstractGeometricObject2D: The locus (a curve).
        """
        assert isinstance(ratePos, float)
        assert 0.0 <= ratePos and ratePos <= 1.0
        rateNeg = 1.0 - ratePos
        i1 = Importance(ratePos, rateNeg, 0.0, 0.0)
        i2 = Importance(0.0, 0.0, ratePos, rateNeg)
        # Let I = k I1 + (1-k) I2. We have:
        # I(tn) = k ratePos
        # I(fp) = k rateNeg
        # I(fn) = (1-k) ratePos
        # I(tp) = (1-k) rateNeg
        # It is easy to see that this importance satisfies
        # ratePos^2 I(tp) I(fp) = rateNeg^2 I(tn) I(fn).
        # This is why we can implement this method as follows.
        i = LinearInterpolationOfImportances(i1, i2)
        name = "locus of performance orderings putting all no-skill performances with the prediction rates ({:g}, {:g}) on an equal footing".format(
            rateNeg, ratePos
        )
        assumption = ConstraintFixedPredictionRates(ratePos=ratePos)
        return self.locateLinearInterpolationOfImportances(i, name, assumption)

    def locateOrderingsInvertedWithOpChangePredictedClass(
        self,
    ) -> AbstractGeometricObject2D:
        r"""
        Locates the set of performance orderings induced by ranking scores
        that are inverted when the operation that consists in changing the
        predicted class is applied to all performances.
        :math:`\hat{Y}=c_-` becomes :math:`\hat{Y}=c_+` and vice-versa.
        A performance :math:`P` becomes a performance :math:`P'` such that:

        - :math:`P'(\{tn\}) = P(\{fp\})`
        - :math:`P'(\{fp\}) = P(\{tn\})`
        - :math:`P'(\{fn\}) = P(\{tp\})`
        - :math:`P'(\{tp\}) = P(\{fn\})`

        As demonstrated in Theorem 1 of :cite:t:`Pierard2025TheManifold-unpublished`,
        the set is

        .. math::
            \left\{ I: I(tp) I(fp) = I(tn) I(fn) \right\}
        """
        i1 = Importance(0.5, 0.5, 0.0, 0.0)
        i2 = Importance(0.0, 0.0, 0.5, 0.5)
        # Let I = k I1 + (1-k) I2. We have:
        # I(tn) = k/2
        # I(fp) = k/2
        # I(fn) = (1-k)/2
        # I(tp) = (1-k)/2
        # It is easy to see that this importance satisfies
        # I(tp) I(fp) = I(tn) I(fn).
        # This is why we can implement this method as follows.
        i = LinearInterpolationOfImportances(i1, i2)
        name = "orderings that are inverted when the predicted class changes"
        return self.locateLinearInterpolationOfImportances(i, name)

    def locateOrderingsInvertedWithOpChangeGroundtruthClass(
        self,
    ) -> AbstractGeometricObject2D:
        r"""
        Locates the set of performance orderings induced by ranking scores
        that are inverted when the operation that consists in changing the
        groundtruth class is applied to all performances.
        :math:`Y=c_-` becomes :math:`Y=c_+` and vice-versa.
        A performance :math:`P` becomes a performance :math:`P'` such that:

        - :math:`P'(\{tn\}) = P(\{fn\})`
        - :math:`P'(\{fp\}) = P(\{tp\})`
        - :math:`P'(\{fn\}) = P(\{tn\})`
        - :math:`P'(\{tp\}) = P(\{fp\})`

        As demonstrated in Theorem 2 of :cite:t:`Pierard2025TheManifold-unpublished`,
        the set is

        .. math::
            \left\{ I: I(tp) I(fn) = I(tn) I(fp) \right\}
        """
        i1 = Importance(0.5, 0.0, 0.5, 0.0)
        i2 = Importance(0.0, 0.5, 0.0, 0.5)
        # Let I = k I1 + (1-k) I2. We have:
        # I(tn) = k/2
        # I(fp) = (1-k)/2
        # I(fn) = k/2
        # I(tp) = (1-k)/2
        # It is easy to see that this importance satisfies
        # I(tp) I(fn) = I(tn) I(fp).
        # This is why we can implement this method as follows.
        i = LinearInterpolationOfImportances(i1, i2)
        name = "orderings that are inverted when the groundtruth class changes"
        return self.locateLinearInterpolationOfImportances(i, name)

    def locateRelativeImportanceSatisfying(
        self, itn: float, itp: float
    ) -> AbstractGeometricObject2D:
        r"""
        Locates the set of performance orderings induced by the ranking scores
        corresponding to some given values of importance for the satisfying samples
        (the elements :math:`\omega` of the sample space :math:`\Omega` such that
        :math:`S(\omega)=1` are :math:`S^{-1}(1)=\{tn, tp\}`). The importance
        values :math:`I(tn)` and :math:`I(tp)` are provided up to a positive
        scale factor. This is related to the first parameter (the horizontal
        coordinate, :math:`x`, in Tiles).

        Args:
            itn (float): The (relative) importance given to the true negatives, :math:`I(tn) \ge 0`
            itp (float): The (relative) importance given to the true positives, :math:`I(tp) \ge 0`

        Returns:
            AbstractGeometricObject2D: The locus on the Tile.
        """
        i1 = Importance(itn, 0.0, 1.0, itp)
        i2 = Importance(itn, 1.0, 0.0, itp)
        i = LinearInterpolationOfImportances(i1, i2)
        name = "relative importance of satisfying"
        return self.locateLinearInterpolationOfImportances(i, name)

    def locateRelativeImportanceUnsatisfying(
        self, ifp: float, ifn: float
    ) -> AbstractGeometricObject2D:
        r"""
        Locates the set of performance orderings induced by the ranking scores
        corresponding to some given values of importance for the unsatisfying samples
        (the elements :math:`\omega` of the sample space :math:`\Omega` such that
        :math:`S(\omega)=0` are :math:`S^{-1}(0)=\{fp, fn\}`). The importance
        values :math:`I(fp)` and :math:`I(fn)` are provided up to a positive
        scale factor. This is related to the second parameter (the vertical
        coordinate, :math:`y`, in Tiles).

        Args:
            ifp (float): The (relative) importance given to the false positives, :math:`I(fp) \ge 0`
            ifn (float): The (relative) importance given to the false negatives, :math:`I(fn) \ge 0`

        Returns:
            AbstractGeometricObject2D: The locus on the Tile.
        """
        i1 = Importance(0.0, ifp, ifn, 1.0)
        i2 = Importance(1.0, ifp, ifn, 0.0)
        i = LinearInterpolationOfImportances(i1, i2)
        name = "relative importance of unsatisfying"
        return self.locateLinearInterpolationOfImportances(i, name)

    def __str__(self):
        return 'parameterization "{}"'.format(self.name)
