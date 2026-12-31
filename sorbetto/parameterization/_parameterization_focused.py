# Copyright (c) 2026-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from sorbetto.geometry import (
    BilinearCurve,
    Line,
    Point,
)
from sorbetto.importance import (
    BilinearImportanceSurface,
    ConstraintLinearHomogeneousOnImportance,
    Importance,
    LinearInterpolationOfImportances,
)
from sorbetto.math import LinearFractionalTransformation
from sorbetto.performance._constraint_fixed_class_priors import (
    ConstraintFixedClassPriors,
)
from sorbetto.performance._constraint_fixed_prediction_rates import (
    ConstraintFixedPredictionRates,
)
from sorbetto.ranking import RankingScore

from ._abstract_parameterization import AbstractParameterization


class ParameterizationFocused(AbstractParameterization):
    r"""
    This parameterization behaves like a magnifier around the performance ordering
    induced by the ranking score :math:`R_{I_{focus}}`, which is placed at the center
    of the Tile. The two parameters are

    .. math::
        a^*(I) = \frac{ I(tp) \, I_{focus}(tn) }{ I(tn) \, I_{focus}(tp) + I(tp) \, I_{focus}(tn) }

    .. math::
        b^*(I) = \frac{ I(fn) \, I_{focus}(fp) }{ I(fp) \, I_{focus}(fn) + I(fn) \, I_{focus}(fp) }

    These are the parameters :math:`a` and :math:`b` of
    :class:`ParameterizationDefault` for the importance :math:`I / I_{focus}`.
    """

    def __init__(self, focus: Importance, name: str | None = None):
        r"""
        Args:
            focus (Importance): the importance placed at the center,
                :math:`I_{focus}`. Its four values must be positive.
            name (str | None, optional): the name of the parameterization. By default,
                it is based on the name of the focus.

        Raises:
            ValueError: if one of the four values of the focus is zero. In that case,
                (at least) one of the two parameters would be constant.
        """
        if not isinstance(focus, Importance):
            raise TypeError(f"Expected an Importance, got {type(focus)}")
        if min(focus.itn, focus.ifp, focus.ifn, focus.itp) <= 0.0:
            raise ValueError(f"All values of the focus must be positive. Got {focus}")
        self._focus = focus
        if name is None:
            name = "focused on {}".format(focus.name)
        AbstractParameterization.__init__(self, name)

    @property
    def focus(self) -> Importance:
        """
        The importance placed at the center of the Tile.

        Returns:
            Importance: :math:`I_{focus}`
        """
        return self._focus

    def getNameParameter1(self) -> str:
        return "$a^*(I)$"

    def getNameParameter2(self) -> str:
        return "$b^*(I)$"

    def getBoundsParameter1(self) -> tuple[float, float]:
        return 0.0, 1.0

    def getBoundsParameter2(self) -> tuple[float, float]:
        return 0.0, 1.0

    def getImportanceVectorized(
        self,
        param1: np.ndarray,
        param2: np.ndarray,
        constraintOnImportances: ConstraintLinearHomogeneousOnImportance,
    ) -> np.ndarray:
        assert isinstance(param1, np.ndarray)
        assert isinstance(param2, np.ndarray)
        assert np.all(param1 >= 0.0)
        assert np.all(param1 <= 1.0)
        assert np.all(param2 >= 0.0)
        assert np.all(param2 <= 1.0)
        assert param1.shape == param2.shape
        assert isinstance(
            constraintOnImportances, ConstraintLinearHomogeneousOnImportance
        )
        if not constraintOnImportances.isValid():
            raise RuntimeError("Only for valid constraints.")

        # The importance ( I_focus(tn) (1-param1), I_focus(fp) (1-param2),
        # I_focus(fn) param2, I_focus(tp) param1 ) has the given parameters.
        itn = self._focus.itn * (1.0 - param1)
        ifp = self._focus.ifp * (1.0 - param2)
        ifn = self._focus.ifn * param2
        itp = self._focus.itp * param1

        # The performance ordering does not change when ( I(tn), I(tp) ) and ( I(fp), I(fn) )
        # are scaled separately. The constraint is
        #     l_tn I(tn) + l_tp I(tp) = - ( l_fp I(fp) + l_fn I(fn) )
        # As it is valid, l_tn and l_tp have the same sign, and l_fp and l_fn have the other
        # one. So, the constraint is
        #     |l_tn| I(tn) + |l_tp| I(tp) = |l_fp| I(fp) + |l_fn| I(fn)
        # and it is satisfied after dividing ( I(tn), I(tp) ) by the left-hand side, and
        # ( I(fp), I(fn) ) by the right-hand side. Both are positive, for all importances.
        l_tn, l_fp, l_fn, l_tp = (abs(c) for c in constraintOnImportances.components)
        satisfying = l_tn * itn + l_tp * itp
        unsatisfying = l_fp * ifp + l_fn * ifn
        importances = np.stack(
            [
                itn / satisfying,
                ifp / unsatisfying,
                ifn / unsatisfying,
                itp / satisfying,
            ],
            axis=-1,
        )
        return 2.0 * importances / np.sum(importances, axis=-1, keepdims=True)

    def _computeParameter1(self, importance: Importance) -> float:
        u = importance.itp * self._focus.itn
        v = importance.itn * self._focus.itp
        return u / (u + v)

    def _computeParameter2(self, importance: Importance) -> float:
        u = importance.ifn * self._focus.ifp
        v = importance.ifp * self._focus.ifn
        return u / (u + v)

    def getValueParameter1(self, rankingScore: RankingScore) -> float:
        assert isinstance(rankingScore, RankingScore)
        return self._computeParameter1(rankingScore.importance)

    def getValueParameter2(self, rankingScore: RankingScore) -> float:
        assert isinstance(rankingScore, RankingScore)
        return self._computeParameter2(rankingScore.importance)

    @staticmethod
    def getTransformationOfParameter1(
        src: "ParameterizationFocused", dst: "ParameterizationFocused"
    ) -> LinearFractionalTransformation:
        r"""
        Computes the transformation from the first parameter of a focused
        parameterization to the first parameter of another one. For all importances
        :math:`I`, it maps :math:`a^*_{src}(I)` to :math:`a^*_{dst}(I)`:

        .. math::
            a^*_{dst} = \frac{ p \, a^*_{src} }{ p \, a^*_{src} + q \, (1-a^*_{src}) }

        with

        .. math::
            p = I_{dst}(tn) \, I_{src}(tp)
            \qquad \textrm{and} \qquad
            q = I_{dst}(tp) \, I_{src}(tn)

        where :math:`I_{src}` and :math:`I_{dst}` are the two focuses. This is an
        increasing function on :math:`[0,1]`, with :math:`0 \mapsto 0` and
        :math:`1 \mapsto 1`.

        Args:
            src (ParameterizationFocused): the parameterization to start from
            dst (ParameterizationFocused): the parameterization to go to

        Returns:
            LinearFractionalTransformation: the transformation.
        """
        assert isinstance(src, ParameterizationFocused)
        assert isinstance(dst, ParameterizationFocused)

        # Let us denote here the first parameter by a, instead of a^*. We have:
        #     a_src / (1-a_src) = ( I(tp) / I(tn) ) ( I_src(tn) / I_src(tp) )
        #     a_dst / (1-a_dst) = ( I(tp) / I(tn) ) ( I_dst(tn) / I_dst(tp) )
        # Eliminating I(tp) / I(tn) gives
        #     a_dst / (1-a_dst) = ( p / q ) a_src / (1-a_src)
        # with
        #     p = I_dst(tn) I_src(tp)
        #     q = I_dst(tp) I_src(tn)
        # So,
        #     a_dst = p a_src / ( p a_src + q (1-a_src) )
        #           = ( p a_src + 0 ) / ( (p-q) a_src + q )
        # The determinant is p q > 0, as the values of the focuses are positive.
        p = dst._focus.itn * src._focus.itp
        q = dst._focus.itp * src._focus.itn
        return LinearFractionalTransformation(p, 0.0, p - q, q)

    @staticmethod
    def getTransformationOfParameter2(
        src: "ParameterizationFocused", dst: "ParameterizationFocused"
    ) -> LinearFractionalTransformation:
        r"""
        Computes the transformation from the second parameter of a focused
        parameterization to the second parameter of another one. For all importances
        :math:`I`, it maps :math:`b^*_{src}(I)` to :math:`b^*_{dst}(I)`:

        .. math::
            b^*_{dst} = \frac{ p \, b^*_{src} }{ p \, b^*_{src} + q \, (1-b^*_{src}) }

        with

        .. math::
            p = I_{dst}(fp) \, I_{src}(fn)
            \qquad \textrm{and} \qquad
            q = I_{dst}(fn) \, I_{src}(fp)

        where :math:`I_{src}` and :math:`I_{dst}` are the two focuses. This is an
        increasing function on :math:`[0,1]`, with :math:`0 \mapsto 0` and
        :math:`1 \mapsto 1`.

        Args:
            src (ParameterizationFocused): the parameterization to start from
            dst (ParameterizationFocused): the parameterization to go to

        Returns:
            LinearFractionalTransformation: the transformation.
        """
        assert isinstance(src, ParameterizationFocused)
        assert isinstance(dst, ParameterizationFocused)

        # Let us denote here the second parameter by b, instead of b^*. We have:
        #     b_src / (1-b_src) = ( I(fn) / I(fp) ) ( I_src(fp) / I_src(fn) )
        #     b_dst / (1-b_dst) = ( I(fn) / I(fp) ) ( I_dst(fp) / I_dst(fn) )
        # The same reasoning as in getTransformationOfParameter1 gives
        #     b_dst = ( p b_src + 0 ) / ( (p-q) b_src + q )
        # with
        #     p = I_dst(fp) I_src(fn)
        #     q = I_dst(fn) I_src(fp)
        p = dst._focus.ifp * src._focus.ifn
        q = dst._focus.ifn * src._focus.ifp
        return LinearFractionalTransformation(p, 0.0, p - q, q)

    def locateBilinearImportanceSurface(
        self,
        surface: BilinearImportanceSurface,
        should_be_a_line: bool,
        assumption=None,
    ) -> BilinearCurve | Line:
        assert isinstance(surface, BilinearImportanceSurface)
        assert isinstance(should_be_a_line, bool)
        # Let us pose:
        #     den_1 = I(tn) I_focus(tp) + I(tp) I_focus(tn),
        #     den_0 = I(fp) I_focus(fn) + I(fn) I_focus(fp).
        # To simplify the notation, I denote here the two parameters by a and b
        # instead of A^* and b^b. We have:
        #     I(tn) = (1-a) den_1 / I_focus(tp),
        #     I(fp) = (1-b) den_0 / I_focus(fn),
        #     I(fn) = b den_0 / I_focus(fp),
        #     I(tp) = a den_1 / I_focus(tn).
        # So, the equation
        #     k_tn_fp I(tn) I(fp) + k_tn_fn I(tn) I(fn) + k_tp_fp I(tp) I(fp) + k_tp_fn I(tp) I(fn) = 0
        # becomes
        #       k_tn_fp (1-a)/I_focus(tp) (1-b)/I_focus(fn)
        #     + k_tn_fn (1-a)/I_focus(tp) b/I_focus(fp)
        #     + k_tp_fp a/I_focus(tn) (1-b)/I_focus(fn)
        #     + k_tp_fn a/I_focus(tn) b/I_focus(fp)
        #     = 0
        # or
        #       k_tn_fp (1-a) (1-b) I_focus(tn) I_focus(fp)
        #     + k_tn_fn (1-a)    b  I_focus(tn) I_focus(fn)
        #     + k_tp_fp    a  (1-b) I_focus(tp) I_focus(fp)
        #     + k_tp_fn    a     b  I_focus(tp) I_focus(fn)
        #     = 0
        k_tn_fp = surface.coef_tn_fp * self._focus.itn * self._focus.ifp
        k_tn_fn = surface.coef_tn_fn * self._focus.itn * self._focus.ifn
        k_tp_fp = surface.coef_tp_fp * self._focus.itp * self._focus.ifp
        k_tp_fn = surface.coef_tp_fn * self._focus.itp * self._focus.ifn
        #     k_tn_fp (1-a) (1-b) + k_tn_fn (1-a) b + k_tp_fp a (1-b) + k_tp_fn a b = 0
        # <=> Kab a b + Ka a + Kb b + K = 0
        K = k_tn_fp
        Ka = k_tp_fp - k_tn_fp
        Kb = k_tn_fn - k_tn_fp
        Kab = (k_tp_fn - k_tn_fn) - (k_tp_fp - k_tn_fp)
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

        ftn, ffp, ffn, ftp = (
            self._focus.itn,
            self._focus.ifp,
            self._focus.ifn,
            self._focus.itp,
        )

        # first parameter: a = itp ftn / (itn ftp + itp ftn)
        coef_num_tn, coef_num_fp, coef_num_fn, coef_num_tp = 0.0, 0.0, 0.0, ftn
        coef_den_tn, coef_den_fp, coef_den_fn, coef_den_tp = ftp, 0.0, 0.0, ftn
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

        # second parameter: b = ifn ffp / (ifp ffn + ifn ffp)
        coef_num_tn, coef_num_fp, coef_num_fn, coef_num_tp = 0.0, 0.0, ffp, 0.0
        coef_den_tn, coef_den_fp, coef_den_fn, coef_den_tp = 0.0, ffn, ffp, 0.0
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
            cst_a = self._computeParameter1(i)

        try:
            lambda_as_fct_of_b = b_as_fct_of_lambda.getInverse()
        except RuntimeError:
            # b_as_fct_of_lambda is constant
            lambda_as_fct_of_b = None
            i = importances(0.5)
            cst_b = self._computeParameter2(i)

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
        # With the notations of the method locateBilinearImportanceSurface, the curve is
        # a line if and only if
        #     Kab = k_tn_fp - k_tn_fn - k_tp_fp + k_tp_fn = 0
        # and the focus is on the surface if and only if
        #     k_tn_fp + k_tn_fn + k_tp_fp + k_tp_fn = 0
        # Here, k_tn_fn = k_tp_fp = 0. So, these two conditions are equivalent.
        #
        # Another way of seeing that:
        # The curve connects two opposite corners of the Tile. It is a line if
        # and only if it passes through the center of the Tile, where the focus
        # is projected. In other words, it is a line if and only if the focus
        # is on the surface in the importance space.
        should_be_a_line = surface.contains(self._focus)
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
        # Here, k_tn_fp = k_tp_fn = 0. So, the curve is a line if and only if the focus is
        # on the surface (see the explanation for the fixed class priors).
        #
        # Another way of seeing that:
        # The curve connects two opposite corners of the Tile. It is a line if
        # and only if it passes through the center of the Tile, where the focus
        # is projected. In other words, it is a line if and only if the focus
        # is on the surface in the importance space.
        should_be_a_line = surface.contains(self._focus)
        return self.locateBilinearImportanceSurface(
            surface, should_be_a_line, assumption
        )

    def locateOrderingsInvertedWithOpChangePredictedClass(
        self,
    ) -> BilinearCurve | Line:
        surface = (
            BilinearImportanceSurface.whereOrderingsInvertedWithOpChangePredictedClass()
        )
        # Same reasoning as for the fixed prediction rates.
        #
        # Another way of seeing that:
        # The curve connects two opposite corners of the Tile. It is a line if
        # and only if it passes through the center of the Tile, where the focus
        # is projected. In other words, it is a line if and only if the focus
        # is on the surface in the importance space.
        should_be_a_line = surface.contains(self._focus)
        return self.locateBilinearImportanceSurface(surface, should_be_a_line)

    def locateOrderingsInvertedWithOpChangeGroundtruthClass(
        self,
    ) -> BilinearCurve | Line:
        surface = BilinearImportanceSurface.whereOrderingsInvertedWithOpChangeGroundtruthClass()
        # Same reasoning as for the fixed class priors.
        #
        # Another way of seeing that:
        # The curve connects two opposite corners of the Tile. It is a line if
        # and only if it passes through the center of the Tile, where the focus
        # is projected. In other words, it is a line if and only if the focus
        # is on the surface in the importance space.
        should_be_a_line = surface.contains(self._focus)
        return self.locateBilinearImportanceSurface(surface, should_be_a_line)
