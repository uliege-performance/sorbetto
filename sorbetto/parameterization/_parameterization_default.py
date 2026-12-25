# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np

from sorbetto.geometry import (
    BilinearCurve,
    Line,
    LinearFractionalTransformationTwoVariables,
    PencilOfLines,
)
from sorbetto.geometry._point import Point
from sorbetto.importance import (
    BilinearImportanceSurface,
    Importance,
    LinearInterpolationOfImportances,
)
from sorbetto.performance import (
    ConstraintFixedClassPriors,
    ConstraintFixedPredictionRates,
)
from sorbetto.performance._two_class_classification_performance import (
    TwoClassClassificationPerformance,
)
from sorbetto.ranking import RankingScore

from ._abstract_parameterization import (
    AbstractParameterization,
)

# TODO: Seb would like to have a parent class for the parameterizations that behave
# .     like a magnifier around any performance ordering. The parameterizations
# .     adapted to the class priors and adapted to the prediction rates are particular
# .     cases as both parameters are monotonic transformations of "a" and "b", changing
# .     which performance ordering is placed at the center.

# TODO: Seb would like a grandparent class for the parameterizations for which
# .     both parameters are ratios of linear functions of itn, ifp, ifn, and itp
# .     (maybe should we have a class to represent these linear ratios?).
# .     Note that some research remains to be done in order to determine the
# .     conditions on the 20 coefficients in order to be sure that all importances
# .     leading to the same performance ordering are projected on the same point.
# .     The motivation to introduce this grandparent is that a line segment
# .      in the importance space (I = (1-lambda) I1 + lambda I2) gives a bilinear curve.
# .      This is because the two parameters are LinearFractionalTransformation
# .      of the interpolation weight (lambda). By taking the inverses, we can express this
# .      weight in terms of each parameters. And, as the inverse of a
# .      LinearFractionalTransformation is also a LinearFractionalTransformation,
# .      this means that we have the equality between a LinearFractionalTransformation of
# .      the first parameter and a LinearFractionalTransformation of the second parameter.
# .      This leads to a BilinearCurve. Seb thinks that it is likely that the methods
# .      - locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors;
# .      - locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates;
# .      - locateOrderingsInvertedWithOpChangePredictedClass;
# .      - locateOrderingsInvertedWithOpChangeGroundtruthClass;
# .      - locateRelativeImportanceSatisfying;
# .      - locateRelativeImportanceUnsatisfying
# .      can be implemented by specifying a line segment in the importance space.
# .      Seb is unsure if it is also the case for these methods:
# .      - _locateEqualFooting;
# .      - _locateNoSkillForNegativeClassFixedClassPriors;
# .      - and _locateNoSkillForPositiveClassFixedClassPriors.
# .      There is also (most probably) a link to establish with the class
# .      PerformanceOrderingsInterpolator as the shortest paths are linear
# .      interpolations of some importances.


class ParameterizationDefault(AbstractParameterization):
    r"""
    This is the parameterization described in :cite:t:`Pierard2024TheTile-arxiv`:

    .. math::
        a = \frac{ I(tp) }{ I(tn) + I(tp) }

    .. math::
        b = \frac{ I(fn) }{ I(fp) + I(fn) }
    """

    def __init__(self):
        AbstractParameterization.__init__(self)

    def getNameParameter1(self):
        return "a(I)"

    def getNameParameter2(self):
        return "b(I)"

    def getBoundsParameter1(self) -> tuple[float, float]:
        return 0.0, 1.0

    def getBoundsParameter2(self) -> tuple[float, float]:
        return 0.0, 1.0

    def getCanonicalImportance(self, param1, param2) -> Importance:
        assert isinstance(param1, float)
        assert param1 >= 0.0
        assert param1 <= 1.0

        assert isinstance(param2, float)
        assert param2 >= 0.0
        assert param2 <= 1.0

        a = param1
        b = param2

        itn = 1.0 - a
        ifp = 1.0 - b
        ifn = b
        itp = a

        return Importance(itn, ifp, ifn, itp)

    def getCanonicalImportanceVectorized(
        self, param1: np.ndarray, param2: np.ndarray
    ) -> np.ndarray:
        assert isinstance(param1, np.ndarray)
        assert isinstance(param2, np.ndarray)
        assert np.all(param1 >= 0.0)
        assert np.all(param1 <= 1.0)
        assert np.all(param2 >= 0.0)
        assert np.all(param2 <= 1.0)
        assert param1.shape == param2.shape

        a = param1
        b = param2

        itn = 1.0 - a
        ifp = 1.0 - b
        ifn = b
        itp = a

        return np.stack([itn, ifp, ifn, itp], axis=-1)

    def getValueParameter1(self, rankingScore: RankingScore) -> float:
        assert isinstance(rankingScore, RankingScore)
        importance = rankingScore.importance
        itn = importance.itn
        # ifp = importance.ifp
        # ifn = importance.ifn
        itp = importance.itp
        a = itp / (itn + itp)
        return a

    def getValueParameter2(self, rankingScore: RankingScore) -> float:
        assert isinstance(rankingScore, RankingScore)
        importance = rankingScore.importance
        # itn = importance.itn
        ifp = importance.ifp
        ifn = importance.ifn
        # itp = importance.itp
        b = ifn / (ifp + ifn)
        return b

    def locateBilinearImportanceSurface(
        self,
        surface: BilinearImportanceSurface,
        should_be_a_line: bool,
        assumption=None,
    ) -> BilinearCurve | Line:
        assert isinstance(surface, BilinearImportanceSurface)
        assert isinstance(should_be_a_line, bool)
        # substitute (1-a, 1-b, b, a) into the surface equation.
        K = surface.coef_tn_fp
        Ka = surface.coef_tp_fp - K
        Kb = surface.coef_tn_fn - K
        Kab = surface.coef_tp_fn - Ka - Kb - K
        assumptions = list()
        if assumption is not None:
            assumptions.append(assumption)
        if should_be_a_line:
            assert abs(Kab) < 1e-8 * max(abs(K), abs(Ka), abs(Kb))
            Kab = 0.0
        if Kab == 0.0:
            return Line(Ka, Kb, K, surface.name, *assumptions)
        else:
            return BilinearCurve(Kab, Ka, Kb, K, surface.name, *assumptions)

    def locateLinearInterpolationOfImportances(
        self, importances: LinearInterpolationOfImportances, name=None, assumption=None
    ) -> BilinearCurve | Line | Point:
        assert isinstance(importances, LinearInterpolationOfImportances)

        # first parameter: a = itp / (itn + itp)
        coef_num_tn, coef_num_fp, coef_num_fn, coef_num_tp = 0.0, 0.0, 0.0, 1.0
        coef_den_tn, coef_den_fp, coef_den_fn, coef_den_tp = 1.0, 0.0, 0.0, 1.0
        a_as_fct_of_lambda = importances.getLinearRatio(
            coef_num_tn,
            coef_num_fp,
            coef_num_fn,
            coef_num_tp,
            coef_den_tn,
            coef_den_fp,
            coef_den_fn,
            coef_den_tp,
        )

        # second parameter: b = ifn / (ifp + ifn)
        coef_num_tn, coef_num_fp, coef_num_fn, coef_num_tp = 0.0, 0.0, 1.0, 0.0
        coef_den_tn, coef_den_fp, coef_den_fn, coef_den_tp = 0.0, 1.0, 1.0, 0.0
        b_as_fct_of_lambda = importances.getLinearRatio(
            coef_num_tn,
            coef_num_fp,
            coef_num_fn,
            coef_num_tp,
            coef_den_tn,
            coef_den_fp,
            coef_den_fn,
            coef_den_tp,
        )

        # A naive solution would be to compute
        #     lambda_as_fct_of_a = a_as_fct_of_lambda.getInverse()
        #     lambda_as_fct_of_b = b_as_fct_of_lambda.getInverse()
        # and then to rewrite the equation
        #     lambda_as_fct_of_a = lambda_as_fct_of_b
        # as
        #     Kab a b + Ka a + Kb b + K = 0
        # The coefficients would then be
        #     Kab = (
        #         lambda_as_fct_of_a.a * lambda_as_fct_of_b.c
        #         - lambda_as_fct_of_a.c * lambda_as_fct_of_b.a
        #     )
        #     Ka = (
        #         lambda_as_fct_of_a.a * lambda_as_fct_of_b.d
        #         - lambda_as_fct_of_a.c * lambda_as_fct_of_b.b
        #     )
        #     Kb = (
        #         lambda_as_fct_of_a.b * lambda_as_fct_of_b.c
        #         - lambda_as_fct_of_a.d * lambda_as_fct_of_b.a
        #     )
        #     K = (
        #         lambda_as_fct_of_a.b * lambda_as_fct_of_b.d
        #         - lambda_as_fct_of_a.d * lambda_as_fct_of_b.b
        #     )
        # But a_as_fct_of_lambda and b_as_fct_of_lambda do not have
        # an inverse when they are constant.
        #
        # The first fix one can think of is to directly work with the
        # coefficient of a_as_fct_of_lambda and b_as_fct_of_lambda
        # instead of lambda_as_fct_of_a and lambda_as_fct_of_b. This leads to
        #     Kab = (
        #         -a_as_fct_of_lambda.d * b_as_fct_of_lambda.c
        #         + a_as_fct_of_lambda.c * b_as_fct_of_lambda.d
        #     )
        #     Ka = (
        #         a_as_fct_of_lambda.d * b_as_fct_of_lambda.a
        #         - a_as_fct_of_lambda.c * b_as_fct_of_lambda.b
        #     )
        #     Kb = (
        #         a_as_fct_of_lambda.b * b_as_fct_of_lambda.c
        #         - a_as_fct_of_lambda.a * b_as_fct_of_lambda.d
        #     )
        #     K = (
        #         -a_as_fct_of_lambda.b * b_as_fct_of_lambda.a
        #         + a_as_fct_of_lambda.a * b_as_fct_of_lambda.b
        #     )
        # But then another problem occurs: when a or b is constant, one can
        # obtain a degenerated conic with two lines instead of a single Line,
        # and when both are constant we still do not have a Point.
        #
        # So, here is a correct implementation.

        try:
            lambda_as_fct_of_a = a_as_fct_of_lambda.getInverse()
        except RuntimeError:
            # a_as_fct_of_lambda is constant
            lambda_as_fct_of_a = None
            i = importances(0.5)
            itn = i.itn
            itp = i.itp
            cst_a = itp / (itn + itp)

        try:
            lambda_as_fct_of_b = b_as_fct_of_lambda.getInverse()
        except RuntimeError:
            # b_as_fct_of_lambda is constant
            lambda_as_fct_of_b = None
            i = importances(0.5)
            ifp = i.ifp
            ifn = i.ifn
            cst_b = ifn / (ifp + ifn)

        assumptions = list()
        if assumption is not None:
            assumptions.append(assumption)

        if lambda_as_fct_of_a is None:
            if lambda_as_fct_of_b is None:
                return Point(cst_a, cst_b, name, *assumptions)
            else:
                return Line(1.0, 0.0, -cst_a, name, *assumptions)
        else:
            if lambda_as_fct_of_b is None:
                return Line(0.0, 1.0, -cst_b, name, *assumptions)
            else:
                Kab = (
                    lambda_as_fct_of_a.a * lambda_as_fct_of_b.c
                    - lambda_as_fct_of_a.c * lambda_as_fct_of_b.a
                )
                Ka = (
                    lambda_as_fct_of_a.a * lambda_as_fct_of_b.d
                    - lambda_as_fct_of_a.c * lambda_as_fct_of_b.b
                )
                Kb = (
                    lambda_as_fct_of_a.b * lambda_as_fct_of_b.c
                    - lambda_as_fct_of_a.d * lambda_as_fct_of_b.a
                )
                K = (
                    lambda_as_fct_of_a.b * lambda_as_fct_of_b.d
                    - lambda_as_fct_of_a.d * lambda_as_fct_of_b.b
                )
                return BilinearCurve(Kab, Ka, Kb, K, name, *assumptions)

    def locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors(
        self, priorPos: float
    ) -> BilinearCurve | Line:
        r"""
        The set of performance orderings induced by ranking scores that put all no-skill
        performances, for given class priors :math:`(\pi_-, \pi_+)`, on an equal footing is given by

        .. math::
             \left\{ \pi_+^2 I(tp) I(fn) = \pi_-^2 I(tn) I(fp) \right\}

        See :cite:t:`Pierard2024TheTile-arxiv`, Figure 6, left.
        See Theorem 3 of :cite:t:`Pierard2025TheManifold-unpublished`.
        See :cite:t:`Pierard2024TheTile-arxiv`, Figure 8.

        Args:
            priorPos (float): the prior of the positive class, :math:`\pi_+`

        Returns:
            BilinearCurve: The locus (a curve).
        """
        surface = BilinearImportanceSurface.whereNoSkillPerformancesArePutOnAnEqualFootingForFixedClassPriors(
            priorPos
        )
        assumption = ConstraintFixedClassPriors(priorPos=priorPos)
        should_be_a_line = bool(priorPos == 0.5)  # cast in case of np.bool_
        return self.locateBilinearImportanceSurface(
            surface, should_be_a_line, assumption
        )

    def locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates(
        self, ratePos: float
    ) -> BilinearCurve | Line:
        r"""
        The set of performance orderings induced by ranking scores that put all no-skill
        performances, for given prediction rates :math:`(\tau_-, \tau_+)`, on an equal footing is given by

        .. math::
            \left\{ \tau_+^2 I(tp) I(fp) = \tau_-^2 I(tn) I(fn) \right\}

        See :cite:t:`Pierard2024TheTile-arxiv`, Figure 6, right.
        See Theorem 4 of :cite:t:`Pierard2025TheManifold-unpublished`.

        Args:
            ratePos (float): the prediction rate for the positive class, :math:`\tau_+`

        Returns:
            AbstractGeometricObject2D: The locus (a curve).
        """
        surface = BilinearImportanceSurface.whereNoSkillPerformancesArePutOnAnEqualFootingForFixedPredictionRates(
            ratePos
        )
        assumption = ConstraintFixedPredictionRates(ratePos=ratePos)
        should_be_a_line = bool(ratePos == 0.5)  # cast in case of np.bool_
        return self.locateBilinearImportanceSurface(
            surface, should_be_a_line, assumption
        )

    def locateOrderingsInvertedWithOpChangePredictedClass(self) -> Line:
        surface = (
            BilinearImportanceSurface.whereOrderingsInvertedWithOpChangePredictedClass()
        )
        should_be_a_line = True
        return self.locateBilinearImportanceSurface(surface, should_be_a_line)

    def locateOrderingsInvertedWithOpChangeGroundtruthClass(self) -> Line:
        surface = BilinearImportanceSurface.whereOrderingsInvertedWithOpChangeGroundtruthClass()
        should_be_a_line = True
        return self.locateBilinearImportanceSurface(surface, should_be_a_line)

    def locateRelativeImportanceSatisfying(self, itn: float, itp: float) -> Line:
        surface = BilinearImportanceSurface.whereRelativeImportanceSatisfying(itn, itp)
        should_be_a_line = True
        return self.locateBilinearImportanceSurface(surface, should_be_a_line)

    def locateRelativeImportanceUnsatisfying(self, ifp: float, ifn: float) -> Line:
        surface = BilinearImportanceSurface.whereRelativeImportanceUnsatisfying(
            ifp, ifn
        )
        should_be_a_line = True
        return self.locateBilinearImportanceSurface(surface, should_be_a_line)

    def _locateEqualFooting(
        self,
        p1: TwoClassClassificationPerformance,
        p2: TwoClassClassificationPerformance,
        name: str,
        assumption=None,
    ) -> BilinearCurve | Line:
        """
        Locate the performance orderings induced by ranking scores that put the
        two given performances on an equal footing.

        Args:
            p1 (TwoClassClassificationPerformance): the first performance
            p2 (TwoClassClassificationPerformance): the second performance
            name (str): the name of the locus
            assumption (optional): the assumption under which the locus is valid.
                Defaults to None.

        Returns:
            BilinearCurve | Line: The locus (a curve)

        Raises:
            AssertionError: if the locus is not a curve, in particular when the two
                performances are equal.
        """
        surface = BilinearImportanceSurface.whereEqualFooting(p1, p2)
        surface.name = name

        # Let us pose, for k in {1,2}:
        #     Xk = ptpk - ptnk
        #     Yk = pfnk - pfpk
        # The coefficient multiplying a b in the equation of the locus is
        #     Kab = X1 Y2 - X2 Y1
        # If both performances have class priors of 0.5, then
        #     ptnk + pfpk = pfnk + ptpk  =>  Xk = -Yk  =>  Kab = 0
        # If both performances have prediction rates of 0.5, then
        #     ptnk + pfnk = pfpk + ptpk  =>  Xk = Yk  =>  Kab = 0
        # In both cases, the locus is a line. These conditions are sufficient, but not
        # necessary: posing uk = Xk + Yk = priorPosk - priorNegk and
        # vk = Xk - Yk = ratePosk - rateNegk, we have Kab = ( v1 u2 - u1 v2 ) / 2.
        def areAllHalves(*probabilities: float) -> bool:
            # The tolerance is only there to absorb the rounding errors.
            return all(math.isclose(p, 0.5, abs_tol=1e-14) for p in probabilities)

        should_be_a_line = areAllHalves(
            p1._prior_neg(), p1._prior_pos(), p2._prior_neg(), p2._prior_pos()
        ) or areAllHalves(
            p1._rate_neg(), p1._rate_pos(), p2._rate_neg(), p2._rate_pos()
        )
        return self.locateBilinearImportanceSurface(
            surface, should_be_a_line, assumption
        )

    def _locateNoSkillForNegativeClassFixedClassPriors(
        self, performance: TwoClassClassificationPerformance
    ) -> BilinearCurve | Line:
        """
        Locate the performance orderings induced by ranking scores that put the
        given performance on an equal footing with the one of the classifier
        predicting always the negative class, for the same class priors.
        Args:
            performance (TwoClassClassificationPerformance): the performance

        Returns:
            BilinearCurve | Line: The locus (a curve)
        """
        prior_neg = performance._prior_neg()
        prior_pos = performance._prior_pos()
        ptn = prior_neg
        pfp = 0.0
        pfn = prior_pos
        ptp = 0.0
        name = "no-skill neg"
        no_skill_neg = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name)
        assumption = ConstraintFixedClassPriors(prior_pos)
        return self._locateEqualFooting(performance, no_skill_neg, name, assumption)

    def _locateNoSkillForPositiveClassFixedClassPriors(
        self, performance: TwoClassClassificationPerformance
    ) -> BilinearCurve | Line:
        """
        Locate the performance orderings induced by ranking scores that put the
        given performance on an equal footing with the one of the classifier
        predicting always the positive class, for the same class priors.
        Args:
            performance (TwoClassClassificationPerformance): the performance

        Returns:
            BilinearCurve | Line: The locus (a curve)
        """
        prior_neg = performance._prior_neg()
        prior_pos = performance._prior_pos()
        ptn = 0.0
        pfp = prior_neg
        pfn = 0.0
        ptp = prior_pos
        name = "no-skill pos"
        no_skill_pos = TwoClassClassificationPerformance(ptn, pfp, pfn, ptp, name)
        assumption = ConstraintFixedClassPriors(prior_pos)
        return self._locateEqualFooting(performance, no_skill_pos, name, assumption)

    @staticmethod
    def getParameter1ForValueZeroInROC(
        priorPos: float,
    ) -> LinearFractionalTransformationTwoVariables:
        r"""
        Returns the function :math:`f : \mathbb{R}^2 \rightarrow [0,1] : (fpr, tpr) \mapsto a(I)`,
        under the assumptions that :math:`R_I(P)=0`, :math:`P(Y=c_+)=\pi_+`, :math:`FPR(P)=fpr`, and
        :math:`TPR(P)=tpr`. Note that this function is extended to allow :math:`fpr` and :math:`tpr`
        to be out of the :math:`[0,1]` range.

        It turns out that all ranking scores :math:`R_I` achieve their minimal value (:math:`0`) when

        .. math::
            R_I ( P ) = 0
            \Leftrightarrow
            I(tn) P(\{tn\}) + I(tp) P(\{tp\}) = 0

        so that

        .. math::
            \underbrace{
                \frac{
                    I(tp)
                }{
                    I(tn) + I(tp)
                }
            }_{=a(I)}
            = \underbrace{
                \frac{
                    P(\{tn\})
                }{
                    P(\{tn\}) - P(\{tp\})
                }
            }_{=f(P)}

        Note that the left hand side depends only on the importance :math:`I`
        and the right hand side depends only on the performance :math:`P` and
        is an expected value ratio score.

        When the class priors are fixed and given by :math:`(\pi_-, \pi_+)`,

        .. math::
            f(P) = \frac{ (1-fpr) \, \pi_- }{ (1-fpr) \, \pi_- - tpr \, \pi_+}

        which is the returned function. When :math:`a` is known, one can use this
        function to retrieve the line in ROC where :math:`R_I(P)=0`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            LinearFractionalTransformationTwoVariables: The function :math:`f`.
        """
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        a = -priorNeg
        b = 0.0
        c = priorNeg
        d = -priorNeg
        e = -priorPos
        f = priorNeg

        return LinearFractionalTransformationTwoVariables(a, b, c, d, e, f)

    def getPencilParameter1ForValueZeroInROC(
        self,
        priorPos: float,
    ) -> PencilOfLines:
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        parameter_name = self.getNameParameter1()

        # Let us take a look at the case in which the score takes the value 0:
        #     itn ptn + itp ptp = 0
        # <=> itn ( (1-fpr) priorNeg ) + itp ( tpr priorPos ) = 0
        # <=> fpr ( - itn priorNeg ) + tpr ( itp priorPos ) + ( itn priorNeg ) = 0
        # The coefficients of this line depend only on the importance values
        # given to the true negatives and to the true positives. So, only the
        # first parameter (i.e., a) is responsible for moving this line.

        # When the first parameter (a) takes the value 0, it means that
        # itn = 1 and itp = 0:
        # => fpr ( - priorNeg ) + tpr ( 0 ) + ( priorNeg ) = 0
        a = -priorNeg
        b = 0.0
        c = priorNeg
        line_0 = Line(a, b, c, "line for value {}=0".format(parameter_name))

        # When the first parameter (a) takes the value 1, it means that
        # itn = 0 and itp = 1:
        # => fpr ( 0 ) + tpr ( priorPos ) + ( 0 ) = 0
        a = 0.0
        b = priorPos
        c = 0.0
        line_1 = Line(a, b, c, "line for value {}=1".format(parameter_name))

        # For canonical ranking scores, itn=1-a and itp=a. Thus,
        #     fpr ( - itn priorNeg ) + tpr ( itp priorPos ) + ( itn priorNeg ) = 0
        #  => fpr ( - (1-a) priorNeg ) + tpr ( a priorPos ) + ( (1-a) priorNeg ) = 0
        # <=> (1-a) [ fpr ( - priorNeg ) + tpr ( 0 ) + ( priorNeg ) ] + a [ fpr ( 0 ) + tpr ( priorPos ) + ( 0 ) ] = 0
        # <=> (1-a) line_0 + a line_1 = 0
        # This gives the meaning of the pencil's parameters: (1-a) and a for,
        # respectively, line_0 and line_1.

        name = (
            "pencil in ROC for parameter {} and a prior of positive class of {}".format(
                parameter_name, priorPos
            )
        )
        return PencilOfLines(line_0, line_1, name)

    @staticmethod
    def getParameter2ForValueOneInROC(
        priorPos: float,
    ) -> LinearFractionalTransformationTwoVariables:
        r"""
        Returns the function :math:`f : \mathbb{R}^2 \rightarrow [0,1] : (fpr, tpr) \mapsto b(I)`,
        under the assumptions that :math:`R_I(P)=1`, :math:`P(Y=c_+)=\pi_+`, :math:`FPR(P)=fpr`, and
        :math:`TPR(P)=tpr`. Note that this function is extended to allow :math:`fpr` and :math:`tpr`
        to be out of the :math:`[0,1]` range.

        It turns out that all ranking scores :math:`R_I` achieve their maximal value (:math:`1`) when

        .. math::
            R_I ( P ) = 1
            \Leftrightarrow
            I(fp) P(\{fp\}) + I(fn) P(\{fn\}) = 0

        so that

        .. math::
            \underbrace{
                \frac{
                    I(fn)
                }{
                    I(fp) + I(fn)
                }
            }_{=b(I)}
            = \underbrace{
                \frac{
                    P(\{fp\})
                }{
                    P(\{fp\}) - P(\{fn\})
                }
            }_{=f(P)}

        Note that the left hand side depends only on the importance :math:`I`
        and the right hand side depends only on the performance :math:`P` and
        is an expected value ratio score.

        When the class priors are fixed and given by :math:`(\pi_-, \pi_+)`,

        .. math::
            f(P) = \frac{ fpr \, \pi_- }{ fpr \, \pi_- - (1-tpr) \, \pi_+}

        which is the returned function. When :math:`b` is known, one can use this
        function to retrieve the line in ROC where :math:`R_I(P)=1`.

        Args:
            priorPos (float): The prior of the positive class, :math:`\pi_+\in(0,1)`.

        Returns:
            LinearFractionalTransformationTwoVariables: The function :math:`f`.
        """
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        a = priorNeg
        b = 0.0
        c = 0.0
        d = priorNeg
        e = priorPos
        f = -priorPos

        return LinearFractionalTransformationTwoVariables(a, b, c, d, e, f)

    def getPencilParameter2ForValueOneInROC(
        self,
        priorPos: float,
    ) -> PencilOfLines:
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        parameter_name = self.getNameParameter2()

        # Let us take a look at the case in which the score takes the value 1:
        #     ifp pfp + ifn pfn = 0
        # <=> ifp ( fpr priorNeg ) + ifn ( (1-tpr) priorPos ) = 0
        # <=> fpr ( ifp priorNeg ) + tpr ( - ifn priorPos ) + ( ifn priorPos ) = 0
        # The coefficients of this line depend only on the importance values
        # given to the false positives and to the false negatives. So, only the
        # second parameter (i.e., b) is responsible for moving this line.

        # When the second parameter (b) takes the value 0, it means that
        # ifp = 1 and ifn = 0:
        # => fpr ( priorNeg ) + tpr ( 0 ) + ( 0 ) = 0
        a = priorNeg
        b = 0.0
        c = 0.0
        line_0 = Line(a, b, c, "line for value {}=0".format(parameter_name))

        # When the second parameter (b) takes the value 1, it means that
        # ifp = 0 and ifn = 1:
        # => fpr ( 0 ) + tpr ( - priorPos ) + ( priorPos ) = 0
        a = 0.0
        b = -priorPos
        c = priorPos
        line_1 = Line(a, b, c, "line for value {}=1".format(parameter_name))

        # For canonical ranking scores, ifp=1-b and ifn=b. Thus,
        #     fpr ( ifp priorNeg ) + tpr ( - ifn priorPos ) + ( ifn priorPos ) = 0
        #  => fpr ( (1-b) priorNeg ) + tpr ( - b priorPos ) + ( b priorPos ) = 0
        # <=> (1-b) [ fpr ( priorNeg ) + tpr ( 0 ) + ( 0 ) ] + b [ fpr ( 0 ) + tpr ( - priorPos ) + ( priorPos ) ] = 0
        # <=> (1-b) line_0 + b line_1 = 0
        # This gives the meaning of the pencil's parameters: (1-b) and b for,
        # respectively, line_0 and line_1.

        name = (
            "pencil in ROC for parameter {} and a prior of positive class of {}".format(
                parameter_name, priorPos
            )
        )
        return PencilOfLines(line_0, line_1, name)

    def getName(self):
        return "default"

    def __str__(self):
        return "default parameterization"
