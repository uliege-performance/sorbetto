# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from sorbetto.geometry import (
    BilinearCurve,
    Line,
    LinearFractionalTransformationTwoVariables,
    PencilOfLines,
)
from sorbetto.geometry._point import Point
from sorbetto.importance import Importance, LinearInterpolationOfImportances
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
    ) -> BilinearCurve:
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
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        priorPosSq = priorPos * priorPos
        priorNegSq = priorNeg * priorNeg

        #     pi_pos^2 itp ifn = pi_neg^2 itn ifp
        # <=> pi_pos^2 a b = pi_neg^2 (1-a) (1-b)
        # <=> ( pi_pos^2 - pi_neg^2 ) a b + ( pi_neg^2 ) a + ( pi_neg^2 ) b + ( - pi_neg^2 ) = 0

        Kab = priorPosSq - priorNegSq
        Ka = priorNegSq
        Kb = priorNegSq
        K = -priorNegSq

        name = "locus of performance orderings putting all no-skill performances with the class priors ({:g}, {:g}) on an equal footing".format(
            priorNeg, priorPos
        )
        assumption = ConstraintFixedClassPriors(priorPos=priorPos)
        return BilinearCurve(Kab, Ka, Kb, K, name, assumption)

    def locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates(
        self, ratePos: float
    ) -> BilinearCurve:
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
        assert isinstance(ratePos, float)
        assert ratePos > 0.0
        assert ratePos < 1.0
        rateNeg = 1.0 - ratePos

        ratePosSq = ratePos * ratePos
        rateNegSq = rateNeg * rateNeg

        #     tau_pos^2 itp ifp = tau_neg^2 itn ifn
        # <=> tau_pos^2 a (1-b) = tau_neg^2 (1-a) b
        # <=> ( tau_neg^2 - tau_pos^2 ) a b + ( tau_pos^2 ) a + ( - tau_neg^2 ) b + ( 0 ) = 0

        Kab = rateNegSq - ratePosSq
        Ka = ratePosSq
        Kb = -rateNegSq
        K = 0.0

        name = "locus of performance orderings putting all no-skill performances with the prediction rates ({:g}, {:g}) on an equal footing".format(
            rateNeg, ratePos
        )
        assumption = ConstraintFixedPredictionRates(ratePos=ratePos)
        return BilinearCurve(Kab, Ka, Kb, K, name, assumption)

    def locateOrderingsInvertedWithOpChangePredictedClass(self) -> Line:
        # Solution:
        #     I(tp) I(fp) = I(tn) I(fn)
        #  => x (1-y) = (1-x) y
        # <=> x = y
        #
        # Equation of geometric object:
        # a x + b y + c = 0
        a = 1.0
        b = -1.0
        c = 0.0
        name = "orderings that are inverted when the predicted class changes"
        return Line(a, b, c, name=name)

    def locateOrderingsInvertedWithOpChangeGroundtruthClass(self) -> Line:
        # Solution:
        #     I(tp) I(fn) = I(tn) I(fp)
        #  => x y = (1-x) (1-y)
        # <=> x + y - 1 = 0
        #
        # Equation of geometric object:
        # a x + b y + c = 0
        a = 1.0
        b = 1.0
        c = -1.0
        name = "orderings that are inverted when the groundtruth class changes"
        return Line(a, b, c, name=name)

    def locateRelativeImportanceSatisfying(self, itn: float, itp: float) -> Line:
        # Solution:
        # x = itp / ( itn + itp )
        #
        # Equation of geometric object:
        # a x + b y + c = 0
        a = -1.0
        b = 0.0
        c = itp / (itn + itp)
        name = "relative importance of satisfying"
        return Line(a, b, c, name=name)

    def locateRelativeImportanceUnsatisfying(self, ifp: float, ifn: float) -> Line:
        # Solution:
        # y = ifn / ( ifp + ifn )
        #
        # Equation of geometric object:
        # a x + b y + c = 0
        a = 0.0
        b = -1.0
        c = ifn / (ifp + ifn)
        name = "relative importance of unsatisfying"
        return Line(a, b, c, name=name)

    def _locateEqualFooting(
        self,
        p1: TwoClassClassificationPerformance,
        p2: TwoClassClassificationPerformance,
        name: str,
        *assumptions,
    ) -> BilinearCurve:
        """
        Locate the performance orderings induced by ranking scores that put the
        two given performances on an equal footing.

        Args:
            p1 (TwoClassClassificationPerformance): the first performance
            p2 (TwoClassClassificationPerformance): the second performance

        Returns:
            BilinearCurve: The locus (a curve)
        """

        ptn1 = p1.ptn
        pfp1 = p1.pfp
        pfn1 = p1.pfn
        ptp1 = p1.ptp

        ptn2 = p2.ptn
        pfp2 = p2.pfp
        pfn2 = p2.pfn
        ptp2 = p2.ptp

        #     [ (1-a) ptn1 + a ptp1 ] / [ (1-b) pfp1 + b pfn1 ] = [ (1-a) ptn2 + a ptp2 ] / [ (1-b) pfp2 + b pfn2 ]
        # <=> [ (1-a) ptn1 + a ptp1 ] [ (1-b) pfp2 + b pfn2 ] - [ (1-a) ptn2 + a ptp2 ] [ (1-b) pfp1 + b pfn1 ] = 0
        # <=> [ a (ptp1-ptn1) + ptn1 ] [ b (pfn2-pfp2) + pfp2 ] - [ a (ptp2-ptn2) + ptn2 ] [ b (pfn1-pfp1) + pfp1 ] = 0
        # <=> [ a Xa1 + Ya1 ] [ b Xb2 + Yb2 ] - [ a Xa2 + Ya2 ] [ b Xb1 + Yb1 ] = 0

        Xa1 = ptp1 - ptn1
        Ya1 = ptn1
        Xb1 = pfn1 - pfp1
        Yb1 = pfp1

        Xa2 = ptp2 - ptn2
        Ya2 = ptn2
        Xb2 = pfn2 - pfp2
        Yb2 = pfp2

        # <=> [ a Xa1 + Ya1 ] [ b Xb2 + Yb2 ] - [ a Xa2 + Ya2 ] [ b Xb1 + Yb1 ] = 0
        # <=> [ Xa1 Xb2 - Xa2 Xb1 ] a b + [ Xa1 Yb2 - Xa2 Yb1 ] a + [ Ya1 Xb2 - Ya2 Xb1 ] b + [ Ya1 Yb2 - Ya2 Yb1 ] = 0
        # <=> Kab a b + Ka a + Kb b + K = 0

        Kab = Xa1 * Xb2 - Xa2 * Xb1
        Ka = Xa1 * Yb2 - Xa2 * Yb1
        Kb = Ya1 * Xb2 - Ya2 * Xb1
        K = Ya1 * Yb2 - Ya2 * Yb1

        return BilinearCurve(Kab, Ka, Kb, K, name, *assumptions)

    def _locateNoSkillForNegativeClassFixedClassPriors(
        self, performance: TwoClassClassificationPerformance
    ) -> BilinearCurve:
        """
        Locate the performance orderings induced by ranking scores that put the
        given performance on an equal footing with the one of the classifier
        predicting always the negative class, for the same class priors.
        Args:
            performance (TwoClassClassificationPerformance): the performance

        Returns:
            BilinearCurve: The locus (a curve)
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
    ) -> BilinearCurve:
        """
        Locate the performance orderings induced by ranking scores that put the
        given performance on an equal footing with the one of the classifier
        predicting always the positive class, for the same class priors.
        Args:
            performance (TwoClassClassificationPerformance): the performance

        Returns:
            BilinearCurve: The locus (a curve)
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
