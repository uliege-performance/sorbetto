# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from sorbetto.core._named import Named
from sorbetto.geometry._linear_fractional_transformation import (
    LinearFractionalTransformation,
)
from sorbetto.importance._importance import Importance


class LinearInterpolationOfImportances(Named):
    def __init__(
        self,
        importance_1: Importance,
        importance_2: Importance,
        name: str | None = None,
    ):
        """
        Builds an object to represent the linear interpolation between two
        importances, :math:`I_1` and :math:`I_2`.

        Args:
            importance_1 (Importance): the first importance, :math:`I_1`
            importance_2 (Importance): the second importance, :math:`I_2`
            name (str | None, optional): the name. Defaults to None.
        """
        assert isinstance(importance_1, Importance)
        assert isinstance(importance_2, Importance)
        self._importance_1 = importance_1
        self._importance_2 = importance_2

        default_name = "linear interpolation between {} and {}".format(
            importance_1.name, importance_2.name
        )
        Named.__init__(self, default_name, name)

    def getImportance1(self) -> Importance:
        """
        Returns the first importance.

        Returns:
            Importance: :math:`I_1`
        """
        return self._importance_1

    def getImportance2(self) -> Importance:
        """
        Returns the second importance.

        Returns:
            Importance: :math:`I_2`
        """
        return self._importance_2

    def __call__(self, weight: float) -> Importance:
        r"""
        Returns the interpolated importance between the two importances,
        with the given weight. A weight out of the :math:`[0,1]` range can be
        given. In this case, it is an extrapolation.

        Note that an exception is raised when the extrapolated importance is not
        licit (it has negative values).

        Args:
            weight (float): the interpolation weight :math:`\lambda`

        Returns:
            Importance: the interpolated importance :math:`I = (1-\lambda) \, I_1 + \lambda \, I_2`
        """
        assert isinstance(weight, float)
        itn = (1.0 - weight) * self._importance_1.itn + weight * self._importance_2.itn
        ifp = (1.0 - weight) * self._importance_1.ifp + weight * self._importance_2.ifp
        ifn = (1.0 - weight) * self._importance_1.ifn + weight * self._importance_2.ifn
        itp = (1.0 - weight) * self._importance_1.itp + weight * self._importance_2.itp
        importance = Importance(itn, ifp, ifn, itp)
        return importance

    def getLinearRatio(
        self,
        coef_num_tn: float,
        coef_num_fp: float,
        coef_num_fn: float,
        coef_num_tp: float,
        coef_den_tn: float,
        coef_den_fp: float,
        coef_den_fn: float,
        coef_den_tp: float,
    ) -> LinearFractionalTransformation:
        r"""Returns the function

        .. math::
            \frac{a \, \lambda + b}{c \, \lambda + d}

        that is equal to

        .. math::
            \frac{\mu_{tn} \, I(tn) + \mu_{fp} \, I(fp) + \mu_{fn} \, I(fn) + \mu_{tp} \, I(tp)}{\nu_{tn} \, I(tn) + \nu_{fp} \, I(fp) + \nu_{fn} \, I(fn) + \nu_{tp} \, I(tp)}

        when :math:`I=(1-\lambda) \, I_1 + \lambda \, I_2`.

        Args:
            coef_num_tn (float): the coefficient :math:`\mu_{tn}`
            coef_num_fp (float): the coefficient :math:`\mu_{fp}`
            coef_num_fn (float): the coefficient :math:`\mu_{fn}`
            coef_num_tp (float): the coefficient :math:`\mu_{tp}`
            coef_den_tn (float): the coefficient :math:`\nu_{tn}`
            coef_den_fp (float): the coefficient :math:`\nu_{fp}`
            coef_den_fn (float): the coefficient :math:`\nu_{fn}`
            coef_den_tp (float): the coefficient :math:`\nu_{tp}`

        Returns:
            LinearFractionalTransformation: the function of :math:`\lambda`
        """
        assert isinstance(coef_num_tn, float)
        assert isinstance(coef_num_fp, float)
        assert isinstance(coef_num_fn, float)
        assert isinstance(coef_num_tp, float)

        assert isinstance(coef_den_tn, float)
        assert isinstance(coef_den_fp, float)
        assert isinstance(coef_den_fn, float)
        assert isinstance(coef_den_tp, float)

        # itn = m_itn * lambda + p_itn
        m_itn = self._importance_2.itn - self._importance_1.itn
        p_itn = self._importance_1.itn

        # ifp = m_ifp * lambda + p_ifp
        m_ifp = self._importance_2.ifp - self._importance_1.ifp
        p_ifp = self._importance_1.ifp

        # ifn = m_ifn * lambda + p_ifn
        m_ifn = self._importance_2.ifn - self._importance_1.ifn
        p_ifn = self._importance_1.ifn

        # itp = m_itp * lambda + p_itp
        m_itp = self._importance_2.itp - self._importance_1.itp
        p_itp = self._importance_1.itp

        m_num = (
            m_itn * coef_num_tn
            + m_ifp * coef_num_fp
            + m_ifn * coef_num_fn
            + m_itp * coef_num_tp
        )
        p_num = (
            p_itn * coef_num_tn
            + p_ifp * coef_num_fp
            + p_ifn * coef_num_fn
            + p_itp * coef_num_tp
        )

        m_den = (
            m_itn * coef_den_tn
            + m_ifp * coef_den_fp
            + m_ifn * coef_den_fn
            + m_itp * coef_den_tp
        )
        p_den = (
            p_itn * coef_den_tn
            + p_ifp * coef_den_fp
            + p_ifn * coef_den_fn
            + p_itp * coef_den_tp
        )

        return LinearFractionalTransformation(m_num, p_num, m_den, p_den)
