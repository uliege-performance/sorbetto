# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0


import math

from sorbetto.core._named import Named
from sorbetto.performance._two_class_classification_performance import (
    TwoClassClassificationPerformance,
)

from ._importance import Importance


class BilinearImportanceSurface(Named):
    r"""
    This class represents surfaces in the importance space given by

    .. math::
        k_{tn,fp} \, I(tn) \, I(fp)
        + k_{tn,fn} \, I(tn) \, I(fn)
        + k_{tp,fp} \, I(tp) \, I(fp)
        + k_{tp,fn} \, I(tp) \, I(fn)
        = 0
    
    .. math::
        \Leftrightarrow\left(\begin{array}{cc}
        I(tn) & I(tp)\end{array}\right)\left(\begin{array}{cc}
        k_{tn,fp} & k_{tn,fn}\\
        k_{tp,fp} & k_{tp,fn}
        \end{array}\right)\left(\begin{array}{c}
        I(fp)\\
        I(fn)
        \end{array}\right)=0

    where :math:`k_{tn,fp}`, :math:`k_{tn,fn}`, :math:`k_{tp,fp}`, :math:`k_{tp,fn}`
    are constants.

    The name of this class comes from the fact that

     * if we fix the importances for the satisfying samples (i.e., :math:`I(tn)` and
       :math:`I(tp)`), then we have a linear equation in the importances for the
       unsatisfying samples (i.e., :math:`I(fp)` and :math:`I(fn)`);
     * if we fix the importances for the unsatisfying samples (i.e., :math:`I(fp)` and
       :math:`I(fn)`), then we have a linear equation in the importances for the
       satisfying samples (i.e., :math:`I(tn)` and :math:`I(tp)`).

    Note that it is required that :math:`k_{tn,fp} = k_{tn,fn} = k_{tp,fp} = k_{tp,fn}`
    is not true because in that case either the equation is degenerated into :math:`0=0`
    or into :math:`(I(tn)+I(tp))(I(fp)+I(fn))=0` which is not possible as :math:`I(tn)+I(tp)>0`
    and :math:`I(fp)+I(fn)>0`.

    """

    def __init__(
        self,
        coef_tn_fp: float,
        coef_tn_fn: float,
        coef_tp_fp: float,
        coef_tp_fn: float,
        name: str | None = None,
    ):
        assert isinstance(coef_tn_fp, float)
        assert isinstance(coef_tn_fn, float)
        assert isinstance(coef_tp_fp, float)
        assert isinstance(coef_tp_fn, float)

        assert math.isfinite(coef_tn_fp)
        assert math.isfinite(coef_tn_fn)
        assert math.isfinite(coef_tp_fp)
        assert math.isfinite(coef_tp_fn)

        self._coef_tn_fp = coef_tn_fp
        self._coef_tn_fn = coef_tn_fn
        self._coef_tp_fp = coef_tp_fp
        self._coef_tp_fn = coef_tp_fn

        min_coef = min(coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn)
        max_coef = max(coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn)
        assert not math.isclose(min_coef, max_coef, abs_tol=1e-8)

        Named.__init__(self, "bilinear importance surface", name)

    @property
    def coef_tn_fp(self) -> float:
        """
        The coefficient multiplying :math:`I(tn) I(fp)`.

        Returns:
            float: :math:`k_{tn,fp}`
        """
        return self._coef_tn_fp

    @property
    def coef_tn_fn(self) -> float:
        """
        The coefficient multiplying :math:`I(tn) I(fn)`.

        Returns:
            float: :math:`k_{tn,fn}`
        """
        return self._coef_tn_fn

    @property
    def coef_tp_fp(self) -> float:
        """
        The coefficient multiplying :math:`I(tp) I(fp)`.

        Returns:
            float: :math:`k_{tp,fp}`
        """
        return self._coef_tp_fp

    @property
    def coef_tp_fn(self) -> float:
        """
        The coefficient multiplying :math:`I(tp) I(fn)`.

        Returns:
            float: :math:`k_{tp,fn}`
        """
        return self._coef_tp_fn

    @staticmethod
    def whereNoSkillPerformancesArePutOnAnEqualFootingForFixedClassPriors(
        priorPos: float,
    ) -> "BilinearImportanceSurface":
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
            BilinearImportanceSurface: The locus (a surface).
        """
        assert isinstance(priorPos, float)
        assert priorPos > 0.0
        assert priorPos < 1.0
        priorNeg = 1.0 - priorPos

        coef_tn_fp = -priorNeg * priorNeg
        coef_tn_fn = 0.0
        coef_tp_fp = 0.0
        coef_tp_fn = priorPos * priorPos

        name = "locus of performance orderings putting all no-skill performances with the class priors ({:g}, {:g}) on an equal footing".format(
            priorNeg, priorPos
        )
        return BilinearImportanceSurface(
            coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn, name
        )

    @staticmethod
    def whereNoSkillPerformancesArePutOnAnEqualFootingForFixedPredictionRates(
        ratePos: float,
    ) -> "BilinearImportanceSurface":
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
            BilinearImportanceSurface: The locus (a surface).
        """
        assert isinstance(ratePos, float)
        assert ratePos > 0.0
        assert ratePos < 1.0
        rateNeg = 1.0 - ratePos

        coef_tn_fp = 0.0
        coef_tn_fn = -rateNeg * rateNeg
        coef_tp_fp = ratePos * ratePos
        coef_tp_fn = 0.0

        name = "locus of performance orderings putting all no-skill performances with the prediction rates ({:g}, {:g}) on an equal footing".format(
            rateNeg, ratePos
        )
        return BilinearImportanceSurface(
            coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn, name
        )

    @staticmethod
    def whereOrderingsInvertedWithOpChangePredictedClass() -> (
        "BilinearImportanceSurface"
    ):
        # I(tp) I(fp) = I(tn) I(fn)

        coef_tn_fp = 0.0
        coef_tn_fn = -1.0
        coef_tp_fp = 1.0
        coef_tp_fn = 0.0

        name = "orderings that are inverted when the predicted class changes"
        return BilinearImportanceSurface(
            coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn, name
        )

    @staticmethod
    def whereOrderingsInvertedWithOpChangeGroundtruthClass() -> (
        "BilinearImportanceSurface"
    ):
        # I(tp) I(fn) = I(tn) I(fp)

        coef_tn_fp = -1.0
        coef_tn_fn = 0.0
        coef_tp_fp = 0.0
        coef_tp_fn = 1.0

        name = "orderings that are inverted when the groundtruth class changes"
        return BilinearImportanceSurface(
            coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn, name
        )

    @staticmethod
    def whereRelativeImportanceSatisfying(
        itn: float, itp: float
    ) -> "BilinearImportanceSurface":
        # Check arguments

        assert isinstance(itn, float)
        assert math.isfinite(itn) and itn >= 0.0

        assert isinstance(itp, float)
        assert math.isfinite(itp) and itp >= 0.0

        assert itn + itp > 0.0

        #     [ I(tn), I(tp) ] is proportional to [ itn, itp ]
        # <=> itn I(tp) = itp I(tn)
        # <=> [ itn I(tp) - itp I(tn) ] [ I(fp) + I(fn) ] = 0 as I(fp) + I(fn) > 0
        # <=> - itp I(tn) I(fp) - itp I(tn) I(fn) + itn I(tp) I(fp) + itn I(tp) I(fn) = 0
        coef_tn_fp = -itp
        coef_tn_fn = -itp
        coef_tp_fp = itn
        coef_tp_fn = itn

        name = "relative importance of satisfying"
        return BilinearImportanceSurface(
            coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn, name
        )

    @staticmethod
    def whereRelativeImportanceUnsatisfying(
        ifp: float, ifn: float
    ) -> "BilinearImportanceSurface":
        # Check arguments

        assert isinstance(ifp, float)
        assert math.isfinite(ifp) and ifp >= 0.0

        assert isinstance(ifn, float)
        assert math.isfinite(ifn) and ifn >= 0.0

        assert ifp + ifn > 0.0

        #     [ I(fp), I(fn) ] is proportional to [ ifp, ifn ]
        # <=> ifp I(fn) = ifn I(fp)
        # <=> [ ifp I(fn) - ifn I(fp) ] [ I(tn) + I(tp) ] = 0 as I(tn) + I(tp) ] > 0
        # <=> - ifn I(tn) I(fp) + ifp I(tn) I(fn) - ifn I(tp) I(fp) + ifp I(tp) I(fn) = 0
        coef_tn_fp = -ifn
        coef_tn_fn = ifp
        coef_tp_fp = -ifn
        coef_tp_fn = ifp

        name = "relative importance of unsatisfying"
        return BilinearImportanceSurface(
            coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn, name
        )

    @staticmethod
    def whereEqualFooting(
        p1: TwoClassClassificationPerformance,
        p2: TwoClassClassificationPerformance,
    ) -> "BilinearImportanceSurface":
        r"""
        The set of importances :math:`I` for which the ranking score :math:`R_I` puts
        the two given performances on an equal footing, that is

        .. math::
            \left\{ I : R_I(P_1) = R_I(P_2) \right\}

        The surface also contains the importances for which :math:`R_I(P_1)` or
        :math:`R_I(P_2)` is undefined (:math:`\frac{0}{0}`). It contains no importance
        at all when one of the two performances is better than the other one for all
        ranking scores.

        Args:
            p1 (TwoClassClassificationPerformance): the first performance, :math:`P_1`
            p2 (TwoClassClassificationPerformance): the second performance, :math:`P_2`

        Returns:
            BilinearImportanceSurface: The locus (a surface).

        Raises:
            AssertionError: if the four coefficients are equal, so that the locus is not
                a surface. This is the case, in particular, when the two performances
                are equal.
        """
        assert isinstance(p1, TwoClassClassificationPerformance)
        assert isinstance(p2, TwoClassClassificationPerformance)

        # Let us pose, for k in {1,2}:
        #     Sk = I(tn) ptnk + I(tp) ptpk     (satisfying)
        #     Uk = I(fp) pfpk + I(fn) pfnk     (unsatisfying)
        #     R_I(Pk) = Sk / ( Sk + Uk )
        # We have:
        #     R_I(P1) = R_I(P2)
        # <=> S1 ( S2 + U2 ) = S2 ( S1 + U1 )
        # <=> S1 U2 - S2 U1 = 0
        # <=> [ I(tn) ptn1 + I(tp) ptp1 ] [ I(fp) pfp2 + I(fn) pfn2 ]
        #     - [ I(tn) ptn2 + I(tp) ptp2 ] [ I(fp) pfp1 + I(fn) pfn1 ] = 0
        coef_tn_fp = p1.ptn * p2.pfp - p2.ptn * p1.pfp
        coef_tn_fn = p1.ptn * p2.pfn - p2.ptn * p1.pfn
        coef_tp_fp = p1.ptp * p2.pfp - p2.ptp * p1.pfp
        coef_tp_fn = p1.ptp * p2.pfn - p2.ptp * p1.pfn

        name = "equal footing for {} and {}".format(p1.name, p2.name)
        return BilinearImportanceSurface(
            coef_tn_fp, coef_tn_fn, coef_tp_fp, coef_tp_fn, name
        )

    def contains(self, importance: Importance, rel_tol: float = 1e-12) -> bool:
        """
        Tests if the given importance satisfies the equation of this surface, up to the
        rounding errors. The result depends neither on the scale of the importance, nor
        on the scale of the coefficients of the surface.

        Args:
            importance (Importance): the importance to test
            rel_tol (float, optional): the tolerance, relative to the largest (in
                absolute value) of the four terms of the equation. Defaults to 1e-12.

        Returns:
            bool: True if the importance is on the surface, False otherwise.
        """
        assert isinstance(importance, Importance)
        assert isinstance(rel_tol, float)
        assert rel_tol >= 0.0

        terms = (
            self._coef_tn_fp * importance.itn * importance.ifp,
            self._coef_tn_fn * importance.itn * importance.ifn,
            self._coef_tp_fp * importance.itp * importance.ifp,
            self._coef_tp_fn * importance.itp * importance.ifn,
        )
        # "<=" and not "<", because the four terms can be zero.
        return bool(abs(math.fsum(terms)) <= rel_tol * max(map(abs, terms)))

    def __eq__(self, other) -> bool:
        if not isinstance(other, BilinearImportanceSurface):
            return NotImplemented

        # We test if the vectors of parameters for the two surfaces are proportional.
        # This is the case if and only if the angle between the two vectors is 0 or pi.

        def dot(surface1, surface2):
            return (
                surface1._coef_tn_fp * surface2._coef_tn_fp
                + surface1._coef_tn_fn * surface2._coef_tn_fn
                + surface1._coef_tp_fp * surface2._coef_tp_fp
                + surface1._coef_tp_fn * surface2._coef_tp_fn
            )

        norm_self = math.sqrt(dot(self, self))
        norm_other = math.sqrt(dot(other, other))
        cos_theta = dot(self, other) / norm_self / norm_other
        if math.isclose(cos_theta, -1.0):
            return True
        if math.isclose(cos_theta, 1.0):
            return True
        return False
