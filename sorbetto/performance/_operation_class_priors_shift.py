# Copyright (c) 2026-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

from ._abstract_operation_on_two_class_classification_performances import (
    PerformanceOrFiniteSet,
)
from ._constraint_fixed_class_priors import ConstraintFixedClassPriors
from ._finite_set_of_two_class_classification_performances import (
    FiniteSetOfTwoClassClassificationPerformances,
)
from ._operation_filtering import OperationFiltering
from ._two_class_classification_performance import TwoClassClassificationPerformance


class OperationClassPriorsShift(OperationFiltering):
    r"""
    The *class priors shift* operation, also called *target shift* or *prior shift*,
    :math:`shift_{\pi\rightarrow\pi'}`, transforms a performance :math:`P` with the class
    priors :math:`(\pi_-,\pi_+)` into another performance :math:`P'` with the class priors
    :math:`(\pi_-',\pi_+')`.

    The probability of each element of the sample space is multiplied by the ratio
    between the new and the old priors of the corresponding ground-truth class:

    * :math:`P'(\{tn\}) = P(\{tn\}) \frac{ \pi_-' }{ \pi_- }`
    * :math:`P'(\{fp\}) = P(\{fp\}) \frac{ \pi_-' }{ \pi_- }`
    * :math:`P'(\{fn\}) = P(\{fn\}) \frac{ \pi_+' }{ \pi_+ }`
    * :math:`P'(\{tp\}) = P(\{tp\}) \frac{ \pi_+' }{ \pi_+ }`

    **Interpretation.** This gives the performance that the same classifier would have if
    only the proportions of the two classes were different, the distribution of the
    inputs within each class being unchanged. The rates :math:`TNR`, :math:`FPR`,
    :math:`FNR`, and :math:`TPR` are thus not affected, as long as they are defined, while
    the prediction rates, :math:`NPV`, and :math:`PPV` are affected in general.

    **This is a filtering.** This operation is the particular case of
    :class:`sorbetto.performance.OperationFiltering` in which the importance depends only
    on the ground-truth class:

    * :math:`I(tn) = I(fp) = \frac{ \pi_-' }{ \pi_- }`
    * :math:`I(fn) = I(tp) = \frac{ \pi_+' }{ \pi_+ }`

    In terms of a random experiment, each outcome is thus either kept or followed by a
    restart, with a probability that depends only on the ground-truth class.

    **Performances with other class priors.** By default, the operation can be applied only
    to the performances with the class priors :math:`(\pi_-,\pi_+)`. With `strict=False`, it
    can be applied to any performance. The probabilities are multiplied by the same ratios,
    and then divided by their sum, as it is not equal to 1 anymore. If the prior of the
    positive class is :math:`p` for :math:`P`, then it becomes

    .. math::
        \frac{
            p \frac{ \pi_+' }{ \pi_+ }
        }{
            (1-p) \frac{ \pi_-' }{ \pi_- } + p \frac{ \pi_+' }{ \pi_+ }
        }

    for :math:`P'`, which is different from :math:`\pi_+'` in general. In other words, the
    ratio between the priors of the two classes is multiplied by the same factor for all
    performances.

    **Link with the ranking scores.** The composition of a ranking score :math:`R_I` with
    this operation is a ranking score, :math:`R_I \circ shift_{\pi\rightarrow\pi'} = R_{I'}`,
    for all the performances to which it can be applied. The importance is given by

    * :math:`I'(tn) = I(tn) \frac{ \pi_-' }{ \pi_- }`
    * :math:`I'(fp) = I(fp) \frac{ \pi_-' }{ \pi_- }`
    * :math:`I'(fn) = I(fn) \frac{ \pi_+' }{ \pi_+ }`
    * :math:`I'(tp) = I(tp) \frac{ \pi_+' }{ \pi_+ }`

    The effect of this operation on the Tile can be shown with
    :class:`sorbetto.annotation.AnnotationGridShiftClassPriors`.

    See :cite:t:`Sipka2022TheHitchhikerGuide`, and :cite:t:`Pierard2024TheTile-arxiv`,
    Section 3.2 (Property 1) and Section A.2.1 (Lemma 5).
    """

    def __init__(
        self,
        src_prior_pos: float,
        dst_prior_pos: float,
        strict: bool = True,
        name: str | None = None,
    ):
        r"""
        Args:
            src_prior_pos (float): The prior of the positive class before the operation,
                :math:`\pi_+ \in (0,1)`. The values 0 and 1 are not allowed, because
                nothing is known about the behavior of the classifier for a class that
                never occurs.
            dst_prior_pos (float): The prior of the positive class after the operation,
                :math:`\pi_+' \in (0,1)`. The values 0 and 1 are not allowed, because one
                of the two classes would disappear.
            strict (bool, optional): If True, the operation can be applied only to the
                performances whose prior of the positive class is `src_prior_pos`. If
                False, it can be applied to any performance, but the prior of the positive
                class in the result is then, in general, different from `dst_prior_pos`.
                Defaults to True.
            name (str | None, optional): The name of this operation. Defaults to None.

        Raises:
            TypeError: if one of the priors is not a float, or if `strict` is not a bool.
            ValueError: if one of the priors is out of the allowed range.
        """
        for argument, value in (
            ("src_prior_pos", src_prior_pos),
            ("dst_prior_pos", dst_prior_pos),
        ):
            if not isinstance(value, float):
                raise TypeError(f"{argument} must be a float, got {type(value)}")
        if not isinstance(strict, bool):
            raise TypeError(f"strict must be a bool, got {type(strict)}")
        # These conditions also reject NaN.
        if not (0.0 < src_prior_pos < 1.0):
            raise ValueError(f"src_prior_pos must be in (0,1), got {src_prior_pos}")
        if not (0.0 < dst_prior_pos < 1.0):
            raise ValueError(f"dst_prior_pos must be in (0,1), got {dst_prior_pos}")

        self._src_prior_pos = src_prior_pos
        self._dst_prior_pos = dst_prior_pos
        self._strict = strict
        self._constraint = ConstraintFixedClassPriors(src_prior_pos)

        # Imported here to avoid a cycle, as in `OperationFiltering`.
        from sorbetto.importance import Importance

        ratio_neg = (1.0 - dst_prior_pos) / (1.0 - src_prior_pos)
        ratio_pos = dst_prior_pos / src_prior_pos
        importance = Importance(
            itn=ratio_neg, ifp=ratio_neg, ifn=ratio_pos, itp=ratio_pos
        )
        OperationFiltering.__init__(self, importance, name)
        self._default_name = "class priors shift"

    @property
    def src_prior_pos(self) -> float:
        r"""
        The prior of the positive class before the operation, :math:`\pi_+`.
        """
        return self._src_prior_pos

    @property
    def dst_prior_pos(self) -> float:
        r"""
        The prior of the positive class after the operation, :math:`\pi_+'`.
        """
        return self._dst_prior_pos

    @property
    def strict(self) -> bool:
        """
        Whether the operation can be applied only to the performances whose prior of the
        positive class is `src_prior_pos`.
        """
        return self._strict

    def __call__(self, performance: PerformanceOrFiniteSet) -> PerformanceOrFiniteSet:
        r"""
        Applies the class priors shift to a performance, or to all the performances of a
        finite set.

        Args:
            performance (TwoClassClassificationPerformance | FiniteSetOfTwoClassClassificationPerformances):
                The performance, :math:`P`, or the finite set of performances.
                If the operation is strict, the class priors of all performances must be
                the ones given to the constructor, :math:`(\pi_-,\pi_+)`.

        Raises:
            TypeError: if `performance` is neither a TwoClassClassificationPerformance nor
                a FiniteSetOfTwoClassClassificationPerformances.
            ValueError: if the operation is strict and the performance, or at least one
                performance of the set, does not have the expected class priors.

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
        # classes occur, for the case in which `src_prior_pos` is very close to 0 or 1.
        if self._strict and (
            not self._constraint(performance)
            or performance._prior_neg() == 0.0
            or performance._prior_pos() == 0.0
        ):
            # The values are not rounded, because the difference can be small.
            raise ValueError(
                "This class priors shift is for performances with a prior of the positive "
                f"class equal to {self._src_prior_pos}, but the performance "
                f"'{performance.name}' has a prior of the positive class equal to "
                f"{performance._prior_pos()}. Build the operation with strict=False to "
                "apply it anyway. In this case, the prior of the positive class in the "
                f"result will, in general, be different from {self._dst_prior_pos}."
            )

        # When the operation is strict, the expected importance is 1 in theory. In practice,
        # the ratios amplify the small difference that is tolerated between the priors of
        # the performance and `src_prior_pos`. The filtering takes care of that, as it
        # normalizes the result.
        result = OperationFiltering.__call__(self, performance)
        result.name = f"{performance.name} (shifted)"
        return result

    def getInverse(self) -> "OperationClassPriorsShift":
        r"""
        Returns the inverse operation. It is the shift from :math:`(\pi_-',\pi_+')` to
        :math:`(\pi_-,\pi_+)`. It is strict if and only if this operation is strict.

        Returns:
            OperationClassPriorsShift: The inverse operation,
                :math:`shift_{\pi'\rightarrow\pi}`.
        """
        return OperationClassPriorsShift(
            src_prior_pos=self._dst_prior_pos,
            dst_prior_pos=self._src_prior_pos,
            strict=self._strict,
        )

    def __str__(self) -> str:
        return (
            f"OperationClassPriorsShift(name={self.name}, "
            f"src_prior_pos={self._src_prior_pos}, "
            f"dst_prior_pos={self._dst_prior_pos}, strict={self._strict})"
        )
