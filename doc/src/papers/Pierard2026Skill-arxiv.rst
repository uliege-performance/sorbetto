Skill Scores Tailored to Application-Specific Preferences
=========================================================

This page is about :cite:t:`Pierard2026Skill-arxiv`
(`read on arXiv <https://arxiv.org/pdf/2612.00085>`__).
The numbers of the sections, figures, theorems, and definitions are those of the version of
December 29, 2026. The sections whose number starts with "A" are in its supplementary
material.

The value of a score does not tell if a classifier is better than what is trivially
achievable. The paper shows that Cohen's correction for chance changes the application-specific
preferences, and introduces a family of *skill scores* that preserve them: there is one skill
score for each performance ordering induced by a ranking score. In two-class classification,
all these skill scores can be shown on a *skill tile*.

The ranking scores come from :cite:t:`Pierard2025Foundations`, and the Tile from
:cite:t:`Pierard2024TheTile-arxiv`. See the pages about
:doc:`the former <Pierard2025Foundations>` and :doc:`the latter <Pierard2024TheTile-arxiv>`.
The paper covers any task, but Sorbetto is limited to two-class crisp classification.


At a glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the paper
     - In Sorbetto
   * - Ranking score :math:`R_I`
     - :class:`~sorbetto.ranking.RankingScore`
   * - Skill score :math:`Skill_I`
     - :class:`~sorbetto.ranking.SkillScore`
   * - Skill scores :math:`\alpha`, :math:`\beta`, :math:`\varkappa`, and :math:`\varphi`
     - :meth:`~sorbetto.ranking.SkillScore.getAlpha`,
       :meth:`~sorbetto.ranking.SkillScore.getBeta`,
       :meth:`~sorbetto.ranking.SkillScore.getVarkappa`, and
       :meth:`~sorbetto.ranking.SkillScore.getPhi`
   * - Cohen's :math:`\kappa`
     - :meth:`TransformedRankingScore.getCohenKappa <sorbetto.ranking.TransformedRankingScore.getCohenKappa>`
   * - Skill tile
     - :class:`~sorbetto.tile.SkillTile`, with :class:`~sorbetto.flavor.SkillFlavor`
   * - Baseline value tile
     - :class:`~sorbetto.tile.BestValueTile`, applied to the two trivial classifiers
   * - Value tile
     - :class:`~sorbetto.tile.ValueTile`
   * - Entity tile
     - :class:`~sorbetto.tile.EntityTile`

.. code-block:: python

   import matplotlib.pyplot as plt

   from sorbetto.annotation import AnnotationCurveFixedClassPriors
   from sorbetto.flavor import SkillFlavor
   from sorbetto.importance import Importance
   from sorbetto.parameterization import ParameterizationDefault
   from sorbetto.performance import (
       ConstraintFixedClassPriors,
       TwoClassClassificationPerformance,
   )
   from sorbetto.ranking import SkillScore
   from sorbetto.tile import SkillTile

   # The classifier of Figure 2: P({tn}), P({fp}), P({fn}), and P({tp})
   performance = TwoClassClassificationPerformance(0.62, 0.06, 0.22, 0.10)
   prior_pos = performance.pfn + performance.ptp

   # The four skill scores that have their own symbol
   print(SkillScore.getAlpha(prior_pos)(performance))
   print(SkillScore.getBeta(prior_pos)(performance))
   print(SkillScore.getVarkappa(prior_pos)(performance))
   print(SkillScore.getPhi(prior_pos)(performance))  # negative

   # The skill score for your own preferences: I(tn), I(fp), I(fn), and I(tp)
   preferences = Importance(1.0, 1.0, 2.0, 2.0)
   score = SkillScore(preferences, ConstraintFixedClassPriors(prior_pos))
   print(score(performance))

   # The skill for all preferences
   tile = SkillTile(ParameterizationDefault(), SkillFlavor(performance))
   tile.appendAnnotation(AnnotationCurveFixedClassPriors(prior_pos))
   tile.draw()
   print(tile.getMaximumSkill())
   print(tile.getExplanation())

   plt.show()


Figures of the paper
--------------------

.. list-table::
   :header-rows: 1
   :widths: 65 35

   * - Content
     - Notebook
   * - Figure 2: toy example for the skill tile
     - :doc:`Notebook </src/examples/Pierard2026Skill-arxiv/Pierard2026Skill_Figure2_toyExample>`
   * - Figure 6: four skill scores in ROC
     - :doc:`Notebook </src/examples/Pierard2026Skill-arxiv/Pierard2026Skill_Figure6_skillScoresInROC>`
   * - Figure 11: maximal skill in ROC
     - :doc:`Notebook </src/examples/Pierard2026Skill-arxiv/Pierard2026Skill_Figure11_maximalSkill>`

There is no notebook for the other figures.


Framework (Section 3)
---------------------

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Ranking score :math:`R_I`, Equation (5)
     - :class:`~sorbetto.ranking.RankingScore`
     - Only for two classes. The satisfaction is 1 for the true negatives and true
       positives, and 0 for the others.
   * - Axes :math:`a(I)` and :math:`b(I)`, Equation (6)
     - :class:`~sorbetto.parameterization.ParameterizationDefault`
     -
   * - Non-informative performance (Definition 2)
     - :meth:`~sorbetto.performance.TwoClassClassificationPerformance.isNonInformative`,
       :meth:`~sorbetto.performance.TwoClassClassificationPerformance.getNonInformative`
     - The second one builds the performance from the class priors and the prediction rates.
       With a rate of 0 or 1, it is the one of a classifier that always predicts the same
       class.
   * - Fixed class priors
     - :class:`~sorbetto.performance.ConstraintFixedClassPriors`
     -
   * - Ranking scores adapted to the class priors (Figure 2, second row)
     - :class:`~sorbetto.importance.ConstraintImportanceAdaptedToClassPriors`
     - To show their values, give this constraint, as ``base_constraint_on_importances``, to
       :class:`~sorbetto.tile.ValueTile` or :class:`~sorbetto.tile.BestValueTile`.
   * - Curve on which the non-informative performances are on an equal footing (Corollary 1)
     - :class:`~sorbetto.annotation.AnnotationCurveFixedClassPriors`
     - As a geometric object:
       :meth:`~sorbetto.parameterization.AbstractParameterization.locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors`.
   * - Point of this curve with :math:`I(fp)=I(fn)` (Corollary 2)
     - :meth:`PerformanceOrderingsInducedByRankingScores.getCohenKappa <sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getCohenKappa>`
     - It is the ordering induced by :math:`\kappa` and :math:`\varkappa`.


Cohen's kappa (Section 4)
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Operation Cohen-no-skill
     - :class:`~sorbetto.performance_operation.OperationNoSkillCohen`
     -
   * - Cohen's :math:`\kappa` (Theorem 3)
     - :meth:`TransformedRankingScore.getCohenKappa <sorbetto.ranking.TransformedRankingScore.getCohenKappa>`
     - For fixed class priors, or for fixed prediction rates.
   * - Cohen's correction :math:`\kappa_I` of any ranking score, Equation (7)
     - :meth:`TransformedRankingScore.getCohenCorrected <sorbetto.ranking.TransformedRankingScore.getCohenCorrected>`
     - Only when the result induces the ordering of a ranking score, that is in the two cases
       of Section A.2.3.
   * - Ordering induced by :math:`\kappa_I` (Theorem 5)
     - :meth:`PerformanceOrderingsInducedByRankingScores.getCohenCorrected <sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getCohenCorrected>`
     -
   * - Weighted kappas (Theorem 6, Corollary 3)
     - Not implemented
     - The orderings that they induce are those of the curve of Corollary 1.

Some scores mentioned in the related work (Section 2) are also available:
:meth:`~sorbetto.ranking.TransformedRankingScore.getBennettS`,
:meth:`~sorbetto.ranking.TransformedRankingScore.getClaytonSkillScore`,
:meth:`~sorbetto.ranking.TransformedRankingScore.getGilbertSkillScore`,
:meth:`~sorbetto.ranking.TransformedRankingScore.getHeidkeSkillScore` (a synonym of
:math:`\kappa`), and
:meth:`~sorbetto.ranking.TransformedRankingScore.getPeirceSkillScore`. Although their names
contain "skill score", they are not instances of :class:`~sorbetto.ranking.SkillScore`.


The skill scores (Section 5)
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Skill score :math:`Skill_I`, Equation (14)
     - :class:`~sorbetto.ranking.SkillScore`
     - It is a :class:`~sorbetto.ranking.TransformedRankingScore`. The general form of
       Equation (12), for any satisfaction, is not implemented.
   * - Reference value :math:`v`, Equation (13)
     - :attr:`SkillScore.referenceValue <sorbetto.ranking.SkillScore.referenceValue>`
     - Denoted by :math:`r` in the documentation of Sorbetto.
   * - Trivially achievable performances :math:`\Pi_{trivial}`
     - Argument ``reference`` of :class:`~sorbetto.ranking.SkillScore` and
       :class:`~sorbetto.flavor.SkillFlavor`
     - From Section 5.3 on, the paper takes the non-informative performances with given
       class priors. For this, use
       :class:`~sorbetto.performance.ConstraintFixedClassPriors`.
   * - Same ordering as :math:`R_I` (Theorem 7)
     - :meth:`~sorbetto.ranking.TransformedRankingScore.inducesSamePerformanceOrdering`
     - False when the reference value is 0 or 1.
   * - :math:`\alpha` (Definition 4)
     - :meth:`SkillScore.getAlpha <sorbetto.ranking.SkillScore.getAlpha>`
     - Orders like the accuracy.
   * - :math:`\beta` (Definition 5)
     - :meth:`SkillScore.getBeta <sorbetto.ranking.SkillScore.getBeta>`
     - Orders like the balanced accuracy. It is equal to
       :meth:`Youden's J <sorbetto.ranking.TransformedRankingScore.getYoudenJ>`.
   * - :math:`\varkappa` (Definition 6)
     - :meth:`SkillScore.getVarkappa <sorbetto.ranking.SkillScore.getVarkappa>`
     - Orders like :math:`\kappa` (Theorem 11), but has different values, unless the two
       classes have the same prior.
   * - :math:`\varphi` (Definition 7)
     - :meth:`SkillScore.getPhi <sorbetto.ranking.SkillScore.getPhi>`
     - Orders like :math:`F_1` and the IoU.
   * - Skill scores in ROC (Figure 6)
     - :meth:`SkillScore.drawInROC <sorbetto.ranking.TransformedRankingScore.drawInROC>`
     - Inherited from :class:`~sorbetto.ranking.TransformedRankingScore`. So, Cohen's
       :math:`\kappa` can also be drawn.
   * - Standardized predictive values SNPV and SPPV (Theorem 12)
     - :meth:`RankingScore.getStandardizedNegativePredictiveValue <sorbetto.ranking.RankingScore.getStandardizedNegativePredictiveValue>`,
       :meth:`RankingScore.getStandardizedPositivePredictiveValue <sorbetto.ranking.RankingScore.getStandardizedPositivePredictiveValue>`
     - The skill scores are :math:`2SNPV-1` and :math:`2SPPV-1`.

By Theorem 8, the skill score does not depend on which ranking score is corrected, among those
that induce the same ordering. For example, correcting :math:`F_1` or the IoU gives
:math:`\varphi` in both cases:

.. code-block:: python

   from sorbetto.performance import (
       ConstraintFixedClassPriors,
       TwoClassClassificationPerformance,
   )
   from sorbetto.ranking import RankingScore, SkillScore

   performance = TwoClassClassificationPerformance(0.62, 0.06, 0.22, 0.10)
   prior_pos = performance.pfn + performance.ptp
   reference = ConstraintFixedClassPriors(prior_pos)

   for score in (RankingScore.getF(beta=1.0), RankingScore.getJaccard()):
       print(score(performance))  # two different values
       print(SkillScore(score.importance, reference)(performance))  # the same value


The Tiles (Section 6)
---------------------

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Skill tile
     - :class:`~sorbetto.tile.SkillTile`, :class:`~sorbetto.flavor.SkillFlavor`
     - The method :meth:`~sorbetto.tile.SkillTile.getExplanation` describes it with a text.
   * - Maximal skill (Theorem 15)
     - :class:`~sorbetto.performance.MaximumSkillScore`,
       :meth:`SkillTile.getMaximumSkill <sorbetto.tile.SkillTile.getMaximumSkill>`
     - The first one is a score, that can be drawn in ROC (Figure 11) with
       :meth:`~sorbetto.performance.MaximumSkillScore.drawInROC`. The second one works also for fixed prediction rates, but not for a finite set of trivially achievable
       performances.
   * - Baseline value tile
     - :class:`~sorbetto.tile.BestValueTile`, :class:`~sorbetto.flavor.BestValueFlavor`
     - Applied to the two classifiers that always predict the same class.
   * - Value tile
     - :class:`~sorbetto.tile.ValueTile`, :class:`~sorbetto.flavor.ValueFlavor`
     -
   * - State-of-the-art value tile (Figure 3)
     - :class:`~sorbetto.tile.BestValueTile`, :class:`~sorbetto.flavor.BestValueFlavor`
     - Applied to the performances of all methods.
   * - Entity tile
     - :class:`~sorbetto.tile.EntityTile`, :class:`~sorbetto.flavor.EntityFlavor`
     - Include the two trivial classifiers among the entities, as in Figure 2, to see where
       the skill is positive.

.. warning::

   The words "baseline value tile" have another meaning in
   :cite:t:`Halin2024AHitchhikers-arxiv`, where they denote the
   :class:`~sorbetto.tile.WorstValueTile`. What is called "baseline value tile" here is called
   "No-Skill Tile" there.


What is not implemented
-----------------------

* **More than two classes, and other tasks.** This concerns Theorems 1, 2, 4, and 9, the
  multi-class formulas of :math:`\alpha`, :math:`\beta`, and :math:`\varkappa`, the non-binary
  satisfactions, and the experiment of Section A.4.1.
* **The weighted kappas (Section 4.2).**
* **The expected value ratio scores in general (Section A.1.7).**
* **The skill tile for several methods (Figure 3).** :class:`~sorbetto.flavor.SkillFlavor` is
  for one performance. It does not give the largest skill among several ones.
* **The skill scores as weighted harmonic means (Theorem 14).** The skill scores themselves are
  available, but there is no method for this interpolation.
* **The gradients of the skill (Figure 10).**


Differences between the paper and the library
---------------------------------------------

* **More choices for the reference.** Besides the non-informative performances with given class
  priors, :class:`~sorbetto.ranking.SkillScore` accepts a reference value, any finite set of
  performances, or :class:`~sorbetto.performance.ConstraintFixedPredictionRates`.
  :class:`~sorbetto.flavor.SkillFlavor` accepts the same, except a value. By default, it uses
  the class priors of the performance itself.
* **Degenerate cases.** When the reference value is 1, as for TNR and TPR, the skill is
  :math:`-1` for all performances such that :math:`R_I<1`, and undefined (NaN) when
  :math:`R_I=1`. The case of a reference value of 0 is described in the documentation of
  :class:`~sorbetto.ranking.SkillScore`.
* **The words "no-skill".** In the paper, a performance is no-skill when its skill is zero for
  the chosen preferences (Definition 3). This is not a synonym of "non-informative". In
  Sorbetto, "NoSkill" remains in some names, such as
  :class:`~sorbetto.flavor.NoSkillsEquivalenceFlavor` and
  :class:`~sorbetto.performance_operation.OperationNoSkillCohen`, where it means
  "non-informative".
