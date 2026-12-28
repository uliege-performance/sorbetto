# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from ._abstract_operation_on_two_class_classification_performances import (
    PerformanceOrFiniteSet,
)
from ._constraint_fixed_prediction_rates import ConstraintFixedPredictionRates
from ._finite_set_of_two_class_classification_performances import (
    FiniteSetOfTwoClassClassificationPerformances,
)
from ._operation_filtering import OperationFiltering
from ._two_class_classification_performance import TwoClassClassificationPerformance


class OperationPredictionRatesShift(OperationFiltering):
    r"""
    The *prediction rates shift* operation, :math:`shift_{\tau\rightarrow\tau'}`, transforms
    a performance :math:`P` with the prediction rates :math:`(\tau_-,\tau_+)` into another
    performance :math:`P'` with the prediction rates :math:`(\tau_-',\tau_+')`. It is the
    counterpart of :class:`sorbetto.performance.OperationClassPriorsShift`, with the
    predicted class instead of the ground-truth class.

    The probability of each element of the sample space is multiplied by the ratio
    between the new and the old prediction rates of the corresponding predicted class:

    * :math:`P'(\{tn\}) = P(\{tn\}) \frac{ \tau_-' }{ \tau_- }`
    * :math:`P'(\{fp\}) = P(\{fp\}) \frac{ \tau_+' }{ \tau_+ }`
    * :math:`P'(\{fn\}) = P(\{fn\}) \frac{ \tau_-' }{ \tau_- }`
    * :math:`P'(\{tp\}) = P(\{tp\}) \frac{ \tau_+' }{ \tau_+ }`

    **Interpretation.** This gives the performance that one would have if only the
    proportions of the two predicted classes were different, the distribution of the
    ground-truth class within each predicted class being unchanged. The scores :math:`NPV`
    and :math:`PPV` are thus not affected, as long as they are defined, while the class
    priors, :math:`TNR`, and :math:`TPR` are affected in general. Note that this is not what
    happens when one tunes the decision threshold of a classifier, as the class priors
    would then remain the same.

    **This is a filtering.** This operation is the particular case of
    :class:`sorbetto.performance.OperationFiltering` in which the importance depends only
    on the predicted class:

    * :math:`I(tn) = I(fn) = \frac{ \tau_-' }{ \tau_- }`
    * :math:`I(fp) = I(tp) = \frac{ \tau_+' }{ \tau_+ }`

    In terms of a random experiment, each outcome is thus either kept or followed by a
    restart, with a probability that depends only on the predicted class.

    **Performances with other prediction rates.** By default, the operation can be applied
    only to the performances with the prediction rates :math:`(\tau_-,\tau_+)`. With
    `strict=False`, it can be applied to any performance. The probabilities are multiplied
    by the same ratios, and then divided by their sum, as it is not equal to 1 anymore. If
    the prediction rate for the positive class is :math:`t` for :math:`P`, then it becomes

    .. math::
        \frac{
            t \frac{ \tau_+' }{ \tau_+ }
        }{
            (1-t) \frac{ \tau_-' }{ \tau_- } + t \frac{ \tau_+' }{ \tau_+ }
        }

    for :math:`P'`, which is different from :math:`\tau_+'` in general. In other words, the
    ratio between the prediction rates of the two classes is multiplied by the same factor
    for all performances.

    **Link with the ranking scores.** The composition of a ranking score :math:`R_I` with
    this operation is a ranking score, :math:`R_I \circ shift_{\tau\rightarrow\tau'} = R_{I'}`,
    for all the performances to which it can be applied. The importance is given by

    * :math:`I'(tn) = I(tn) \frac{ \tau_-' }{ \tau_- }`
    * :math:`I'(fp) = I(fp) \frac{ \tau_+' }{ \tau_+ }`
    * :math:`I'(fn) = I(fn) \frac{ \tau_-' }{ \tau_- }`
    * :math:`I'(tp) = I(tp) \frac{ \tau_+' }{ \tau_+ }`

    The effect of this operation on the Tile can be shown with
    :class:`sorbetto.annotation.AnnotationGridShiftPredictionRates`.
    """

    def __init__(
        self,
        src_rate_pos: float,
        dst_rate_pos: float,
        strict: bool = True,
        name: str | None = None,
    ):
        r"""
        Args:
            src_rate_pos (float): The prediction rate for the positive class before the
                operation, :math:`\tau_+ \in (0,1)`. The values 0 and 1 are not allowed,
                because nothing is known about the ground-truth class of the inputs for
                which the predicted class is one that is never predicted.
            dst_rate_pos (float): The prediction rate for the positive class after the
                operation, :math:`\tau_+' \in (0,1)`. The values 0 and 1 are not allowed,
                because one of the two classes would not be predicted anymore.
            strict (bool, optional): If True, the operation can be applied only to the
                performances whose prediction rate for the positive class is
                `src_rate_pos`. If False, it can be applied to any performance, but the
                prediction rate for the positive class in the result is then, in general,
                different from `dst_rate_pos`. Defaults to True.
            name (str | None, optional): The name of this operation. Defaults to None.

        Raises:
            TypeError: if one of the rates is not a float, or if `strict` is not a bool.
            ValueError: if one of the rates is out of the allowed range.
        """
        for argument, value in (
            ("src_rate_pos", src_rate_pos),
            ("dst_rate_pos", dst_rate_pos),
        ):
            if not isinstance(value, float):
                raise TypeError(f"{argument} must be a float, got {type(value)}")
        if not isinstance(strict, bool):
            raise TypeError(f"strict must be a bool, got {type(strict)}")
        # These conditions also reject NaN.
        if not (0.0 < src_rate_pos < 1.0):
            raise ValueError(f"src_rate_pos must be in (0,1), got {src_rate_pos}")
        if not (0.0 < dst_rate_pos < 1.0):
            raise ValueError(f"dst_rate_pos must be in (0,1), got {dst_rate_pos}")

        self._src_rate_pos = src_rate_pos
        self._dst_rate_pos = dst_rate_pos
        self._strict = strict
        self._constraint = ConstraintFixedPredictionRates(src_rate_pos)

        # Imported here to avoid a cycle, as in `OperationFiltering`.
        from sorbetto.importance import Importance

        ratio_neg = (1.0 - dst_rate_pos) / (1.0 - src_rate_pos)
        ratio_pos = dst_rate_pos / src_rate_pos
        importance = Importance(
            itn=ratio_neg, ifp=ratio_pos, ifn=ratio_neg, itp=ratio_pos
        )
        OperationFiltering.__init__(self, importance, name)
        self._default_name = "prediction rates shift"

    @property
    def src_rate_pos(self) -> float:
        r"""
        The prediction rate for the positive class before the operation, :math:`\tau_+`.
        """
        return self._src_rate_pos

    @property
    def dst_rate_pos(self) -> float:
        r"""
        The prediction rate for the positive class after the operation, :math:`\tau_+'`.
        """
        return self._dst_rate_pos

    @property
    def strict(self) -> bool:
        """
        Whether the operation can be applied only to the performances whose prediction
        rate for the positive class is `src_rate_pos`.
        """
        return self._strict

    def __call__(self, performance: PerformanceOrFiniteSet) -> PerformanceOrFiniteSet:
        r"""
        Applies the prediction rates shift to a performance, or to all the performances of a
        finite set.

        Args:
            performance (TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances):
                The performance, :math:`P`, or the finite set of performances.
                If the operation is strict, the prediction rates of all performances must be
                the ones given to the constructor, :math:`(\tau_-,\tau_+)`.

        Raises:
            TypeError: if `performance` is neither a TwoClassClassificationPerformance nor
                a FiniteSetOfTwoClassClassificationPerformances.
            ValueError: if the operation is strict and the performance, or at least one
                performance of the set, does not have the expected prediction rates.

        Returns:
            TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances:
                The new performance, :math:`P'`, or the finite set of the new
                performances, in the same order.
        """
        if isinstance(performance, FiniteSetOfTwoClassClassificationPerformances):
            return self._applyToFiniteSet(performance, "shifted")
        if not isinstance(performance, TwoClassClassificationPerformance):
            raise TypeError(
                "performance must be an instance of TwoClassClassificationPerformance or "
                "FiniteSetOfTwoClassClassificationPerformances, "
                f"got {type(performance)}"
            )

        # The constraint has an absolute tolerance. So, we also have to check that both
        # classes are predicted, for the case in which `src_rate_pos` is very close to 0
        # or 1.
        if self._strict and (
            not self._constraint(performance)
            or performance._rate_neg() == 0.0
            or performance._rate_pos() == 0.0
        ):
            # The values are not rounded, because the difference can be small.
            raise ValueError(
                "This prediction rates shift is for performances with a prediction rate for "
                f"the positive class equal to {self._src_rate_pos}, but the performance "
                f"'{performance.name}' has a prediction rate for the positive class equal "
                f"to {performance._rate_pos()}. Build the operation with strict=False to "
                "apply it anyway. In this case, the prediction rate for the positive class "
                "in the result will, in general, be different from "
                f"{self._dst_rate_pos}."
            )

        # When the operation is strict, the expected importance is 1 in theory. In practice,
        # the ratios amplify the small difference that is tolerated between the prediction
        # rates of the performance and `src_rate_pos`. The filtering takes care of that, as
        # it normalizes the result.
        result = OperationFiltering.__call__(self, performance)
        result.name = f"{performance.name} (shifted)"
        return result

    def getInverse(self) -> "OperationPredictionRatesShift":
        r"""
        Returns the inverse operation. It is the shift from :math:`(\tau_-',\tau_+')` to
        :math:`(\tau_-,\tau_+)`. It is strict if and only if this operation is strict.

        Returns:
            OperationPredictionRatesShift: The inverse operation,
                :math:`shift_{\tau'\rightarrow\tau}`.
        """
        return OperationPredictionRatesShift(
            src_rate_pos=self._dst_rate_pos,
            dst_rate_pos=self._src_rate_pos,
            strict=self._strict,
        )

    def __str__(self) -> str:
        return (
            f"OperationPredictionRatesShift(name={self.name}, "
            f"src_rate_pos={self._src_rate_pos}, "
            f"dst_rate_pos={self._dst_rate_pos}, strict={self._strict})"
        )
