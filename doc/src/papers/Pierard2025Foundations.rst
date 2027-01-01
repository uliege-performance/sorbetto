Foundations of the Theory of Performance-Based Ranking
======================================================

This page is about :cite:t:`Pierard2025Foundations`, published at CVPR 2025
(`read on CVF <https://openaccess.thecvf.com/content/CVPR2025/html/Pierard_Foundations_of_the_Theory_of_Performance-Based_Ranking_CVPR_2025_paper.html>`__,
`read on arXiv <https://arxiv.org/pdf/2412.04227>`__).
The numbers of the sections, theorems, and properties are those of the paper.
The sections whose number starts with "A" are in its supplementary material.

The paper defines what it means to order performances and to rank entities based
on their performances, by means of three axioms. It then introduces the *ranking
scores*, an infinite family of scores that satisfy these axioms and that are
parameterized by application-specific preferences, called *importance*.

**The paper is more general than Sorbetto.** The theory applies to any task,
while Sorbetto only implements the particular case of two-class crisp
classification, studied in Section 5. The other tasks discussed in Section A.2
(multi-class classification, regression, information retrieval, detection,
etc.) are not implemented.


At a glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the paper
     - In Sorbetto
   * - Performance :math:`P`
     - :class:`~sorbetto.performance.TwoClassClassificationPerformance`
   * - Entity :math:`\epsilon`
     - :class:`~sorbetto.ranking.Entity`
   * - Importance :math:`I`
     - :class:`~sorbetto.importance.Importance`
   * - Score :math:`X`
     - :class:`~sorbetto.performance.AbstractScore`
   * - Ranking score :math:`R_I`
     - :class:`~sorbetto.ranking.RankingScore`
   * - Performance ordering :math:`\lesssim_X` induced by a score
     - :class:`~sorbetto.performance.PerformanceOrderingInducedByScores`
   * - Ranking of entities :math:`rank_\mathbb{E}`
     - :class:`~sorbetto.ranking.RankingInducedByScore`

These classes are all you need to rank entities:

.. code-block:: python

   from sorbetto.importance import Importance
   from sorbetto.performance import TwoClassClassificationPerformance
   from sorbetto.ranking import Entity, RankingInducedByScore, RankingScore

   # P({tn}), P({fp}), P({fn}), and P({tp})
   entity_1 = Entity(TwoClassClassificationPerformance(0.4, 0.1, 0.2, 0.3), "A")
   entity_2 = Entity(TwoClassClassificationPerformance(0.3, 0.2, 0.1, 0.4), "B")

   # A false negative is three times more important than a false positive.
   importance = Importance(itn=1.0, ifp=1.0, ifn=3.0, itp=1.0)
   score = RankingScore(importance)

   ranking = RankingInducedByScore([entity_1, entity_2], score)
   print(ranking.getAllMinRanks())  # [2 1]: the entity "B" is the best

A more detailed example is given in
:doc:`this notebook </src/examples/performance_based_ranking>`.


Mathematical framework (Section 3)
----------------------------------

Performances (Section 3.1)
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Sample space :math:`\Omega` and event space :math:`\Sigma`
     - No class
     - Always :math:`\Omega=\{tn,fp,fn,tp\}` and :math:`\Sigma=2^\Omega`. The
       samples are always given in this order.
   * - Performance :math:`P`
     - :class:`~sorbetto.performance.TwoClassClassificationPerformance`
     - Given by the probabilities of the four samples, that is by the normalized
       confusion matrix.
   * - Set of performances :math:`\Pi`
     - :class:`~sorbetto.performance.FiniteSetOfTwoClassClassificationPerformances`,
       :class:`~sorbetto.performance.ConstraintFixedClassPriors`
     - Either a finite set, or all the performances with given class priors.

Performance orderings (Sections 3.2 and A.3)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All the binary relations between performances derive from the relation "worse or
equivalent", :math:`\lesssim`. In Sorbetto, a performance ordering is an object that
gives all these relations. Each relation can be called with two performances, and
returns ``True`` or ``False``.

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Homogeneous binary relation (Section A.3.1)
     - :class:`~sorbetto.math.AbstractHomogeneousBinaryRelation`
     - Relations can be combined with the operators ``&``, ``|``, and ``~``.
   * - Reflexive, transitive, symmetric, preorder, equivalence, etc.
       (Section A.3.1)
     - Methods of :class:`~sorbetto.math.AbstractHomogeneousBinaryRelation`,
       such as :meth:`~sorbetto.math.AbstractHomogeneousBinaryRelation.isPreorder`
     - What the paper calls an "order" is called a "non-strict order", to
       distinguish it from a strict order.
   * - Performance ordering
     - :class:`~sorbetto.performance.PerformanceOrdering`
     - Built from any preorder :math:`\lesssim`. For the orderings induced by a score, see
       Theorem 1 below.
   * - Worse or equivalent, :math:`\lesssim`
     - :attr:`~sorbetto.performance.PerformanceOrdering.isWorseThanOrEquivalentTo`
     - A preorder.
   * - Better or equivalent, :math:`\gtrsim`
     - :attr:`~sorbetto.performance.PerformanceOrdering.isBetterThanOrEquivalentTo`
     - The converse of :math:`\lesssim`.
   * - Equivalent, :math:`\sim`
     - :attr:`~sorbetto.performance.PerformanceOrdering.areEquivalent`
     -
   * - Better, :math:`>`
     - :attr:`~sorbetto.performance.PerformanceOrdering.isBetterThan`
     -
   * - Worse, :math:`<`
     - :attr:`~sorbetto.performance.PerformanceOrdering.isWorseThan`
     -
   * - Incomparable, :math:`\mathrel{\rlap{\kern.15em\raise.1ex{\big/}}{\lesseqqgtr}}`
     - :attr:`~sorbetto.performance.PerformanceOrdering.areIncomparable`
     -

Task, evaluation, scores, and preferences (Sections 3.3 to 3.6)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Satisfaction :math:`S` (Section 3.3)
     - No class
     - Always :math:`S(tn)=S(tp)=1` and :math:`S(fp)=S(fn)=0`, as in Section 5.1.
   * - Entity :math:`\epsilon` (Section 3.4)
     - :class:`~sorbetto.ranking.Entity`
     -
   * - Evaluation :math:`eval(\epsilon)` (Section 3.4)
     - :attr:`Entity.performance <sorbetto.ranking.Entity.performance>`
     - Sorbetto does not perform the evaluation: you provide its result.
   * - Combinations :math:`\Phi` (Section 3.4)
     - Not implemented
     - The mean of some performances, which is a particular convex combination,
       is given by
       :meth:`~sorbetto.performance.FiniteSetOfTwoClassClassificationPerformances.getMean`.
   * - Score :math:`X` (Section 3.5)
     - :class:`~sorbetto.performance.AbstractScore`
     - Outside its domain :math:`dom(X)`, a score takes the value ``NaN``.
   * - Expected value scores and probabilistic scores (Section 3.5)
     - No class for these families
     - Several members are available as ranking scores: the accuracy (which is the
       expected satisfaction), TNR, TPR, NPV, PPV, etc.
   * - Importance :math:`I` (Section 3.6)
     - :class:`~sorbetto.importance.Importance`
     - Slightly stricter than in the paper, see :ref:`the differences
       <Pierard2025Foundations differences>`.


Performance-based ranking theory (Section 4)
--------------------------------------------

Axioms and theorems (Sections 4.1 and 4.2)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Axiom 1: bounds on the ranks
     - :class:`~sorbetto.ranking.RankingInducedByScore`
     - The two bounds are given by
       :meth:`~sorbetto.ranking.RankingInducedByScore.getMinRank` and
       :meth:`~sorbetto.ranking.RankingInducedByScore.getMaxRank`. They are
       also correct for the entities for which the score is undefined.
   * - Axioms 2 and 3
     - Not checked
     - They are satisfied with all ranking scores (Section A.6.1).
   * - Theorem 1: ordering :math:`\lesssim_X` induced by a score
     - :class:`~sorbetto.performance.PerformanceOrderingInducedByScores`
     - The equality :math:`P_1=P_2` is tested without any tolerance. Sorbetto also
       accepts several scores: the ordering is then the intersection of theirs.
   * - Theorems 2 and 3
     - Not checked
     - They are satisfied with all ranking scores (Section A.6.1).

.. warning::

   :class:`~sorbetto.ranking.RankingInducedByScore` accepts any score, not only the
   ranking scores. With another score, Axiom 1 is satisfied, but it is up to you to
   make sure that Axioms 2 and 3 are satisfied too.

To obtain the rank of an entity for many importances at once, or the entity that is
at a given rank, see :class:`~sorbetto.flavor.RankingFlavor` and
:class:`~sorbetto.flavor.EntityFlavor`. They are used to draw Tiles, which are not
introduced in this paper but in :cite:t:`Pierard2024TheTile-arxiv`.

Ranking scores (Section 4.3)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Ranking score :math:`R_I`
     - :class:`~sorbetto.ranking.RankingScore`
     - The value is ``NaN`` when :math:`E_P[I]=0`.
   * - Property 1: filtering operation :math:`filter_I`
     - :class:`~sorbetto.performance_operation.OperationFilter`
     - The ranking score :math:`R_I` is the accuracy after this operation. An error is
       raised when :math:`E_P[I]=0`.
   * - Property 2: linear transformation of the satisfaction
     - Not applicable
     - The satisfaction is fixed.
   * - Property 3: scale invariance, :math:`R_{kI}=R_I`
     - :meth:`RankingScore.__eq__ <sorbetto.ranking.RankingScore.__eq__>`
     - Two ranking scores are equal when their importances are proportional.
   * - Property 4: insensitivity of the ordering to some scalings of the
       importance
     - :meth:`RankingScore.isCanonical <sorbetto.ranking.RankingScore.isCanonical>`
     - Thanks to this property, a performance ordering can be represented by one
       *canonical* ranking score, such that
       :math:`I(tn)+I(tp)=I(fp)+I(fn)`. This term comes from
       :cite:t:`Pierard2024TheTile-arxiv`.
   * - Properties 5 and 6: averaging of ranking scores with :math:`f`-means
     - :class:`~sorbetto.ranking.PerformanceOrderingsInterpolator`
     - When no constraint is given on the performances. The function :math:`f` is
       given by
       :meth:`~sorbetto.ranking.PerformanceOrderingsInterpolator.getMeanGenerator`.
   * - Property 7: convexity of the sets of worse, equivalent, and better
       performances
     - Not implemented
     -


Two-class classification (Section 5)
------------------------------------

Classical formulation (Sections 5.1 and A.7.1)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sorbetto uses the formulation of the paper. The random variables :math:`Y` (ground
truth) and :math:`\hat{Y}` (prediction) appear only in the documentation, and there
is no function to compute a performance from lists of ground-truth and predicted
classes.

Common scores (Section 5.2, Table 1)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scores that can always be used to rank** (in green in Table 1). These are ranking
scores. Their importances are given in Section A.7.3.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the paper
     - In Sorbetto
   * - Accuracy
     - :meth:`RankingScore.getAccuracy <sorbetto.ranking.RankingScore.getAccuracy>`
   * - F-score :math:`F_\beta`
     - :meth:`RankingScore.getF <sorbetto.ranking.RankingScore.getF>`
   * - Negative Predictive Value (NPV)
     - :meth:`RankingScore.getNegativePredictiveValue <sorbetto.ranking.RankingScore.getNegativePredictiveValue>`
   * - Positive Predictive Value (PPV)
     - :meth:`RankingScore.getPositivePredictiveValue <sorbetto.ranking.RankingScore.getPositivePredictiveValue>`
   * - True Negative Rate (TNR)
     - :meth:`RankingScore.getTrueNegativeRate <sorbetto.ranking.RankingScore.getTrueNegativeRate>`
   * - True Positive Rate (TPR)
     - :meth:`RankingScore.getTruePositiveRate <sorbetto.ranking.RankingScore.getTruePositiveRate>`

**Scores that can be used to rank only when the class priors are fixed** (in orange in
Table 1). Except for the balanced accuracy, these are not ranking scores, but they
induce the same performance ordering as a ranking score, given in Section A.7.4. This is
why Sorbetto provides their *orderings*, in
:class:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores`. All these
methods take the prior of the positive class as argument.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the paper
     - In Sorbetto
   * - Balanced accuracy
     - :meth:`RankingScore.getBalancedAccuracy <sorbetto.ranking.RankingScore.getBalancedAccuracy>`,
       :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getBalancedAccuracy`
   * - Cohen's :math:`\kappa`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getCohenKappa`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getCohenKappa>`
   * - Informedness, Youden's :math:`J_Y`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getInformedness`,
       :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getYoudenJ`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getYoudenJ>`
   * - Positive Likelihood Ratio (PLR)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getPositiveLikelihoodRatio`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getPositiveLikelihoodRatio>`
   * - Probability of True Negative (PTN)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getProbabilityTrueNegative`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getProbabilityTrueNegative>`
   * - Probability of True Positive (PTP)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getProbabilityTruePositive`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getProbabilityTruePositive>`

.. warning::

   Do not use these orderings to compute the *values* of the scores. For Cohen's
   :math:`\kappa`, for example, the score stored in the ordering is a ranking score that
   only induces the same ordering as :math:`\kappa`.

   These values are given by the methods of :class:`~sorbetto.ranking.TransformedRankingScore`, for
   the scores that are linear, or linear fractional, transformations of ranking scores.

**Other scores** (in black in Table 1). They are unsuitable to rank, even when the class
priors are fixed, and most of them are not available in Sorbetto. However:

* The error rate, FDR, FNR, FOR, and FPR are the complements of the accuracy, PPV, TPR,
  NPV, and TNR, respectively. Use these instead to rank. The values of the complements
  are available in :class:`~sorbetto.ranking.TransformedRankingScore`.
* The Negative Likelihood Ratio (NLR) is better when it is lower. The method
  :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getNegativeLikelihoodRatioComplement`
  gives the reversed ordering, for fixed class priors. The values are given by
  :meth:`~sorbetto.ranking.TransformedRankingScore.getNegativeLikelihoodRatio`.
* The markedness is available in
  :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getMarkedness`, but
  for fixed *prediction rates*. This case is not considered in the paper.

Rank correlations (Sections 5.2, A.4.2, and A.7.2)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Kendall's :math:`\tau` between a score and the ranking scores
     - :class:`~sorbetto.flavor.CorrelationFlavor` with ``"kendall_tau"``
     - Computed with SciPy, as in the paper. Spearman's :math:`\rho` and Pearson's
       :math:`r` are also available.
   * - Performances regularly placed, for all performances
     - :meth:`UniformDistributionOfTwoClassClassificationPerformances.sampleOnRegularGrid <sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances.sampleOnRegularGrid>`
     - With ``grid_size=32``, one gets 6,545 performances. The paper uses about 6,550.
   * - Performances regularly placed, for fixed class priors
     - :meth:`UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors.sampleOnRegularGrid <sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors.sampleOnRegularGrid>`
     - With ``gridSize=81``, one gets 6,561 performances.
   * - Optimization to find :math:`\tau_{min}` and :math:`\tau_{max}` (Section A.7.2)
     - :meth:`CorrelationTile.minimize <sorbetto.tile.CorrelationTile.minimize>`,
       :meth:`CorrelationTile.maximize <sorbetto.tile.CorrelationTile.maximize>`
     - The variables :math:`a` and :math:`b` of the paper are the two parameters of
       :class:`~sorbetto.parameterization.ParameterizationDefault`.
   * - Importance with the best consistency with a score (Section A.4.2)
     - :meth:`CorrelationTile.maximize <sorbetto.tile.CorrelationTile.maximize>`
     - It gives the position, on the Tile, of the importance for which the correlation
       is the highest.

See :doc:`this notebook </src/examples/correlation_tile>` for an example.


.. _Pierard2025Foundations differences:

Differences between the paper and the library
---------------------------------------------

* **The importance is stricter.** The paper only requires that :math:`I` is non-negative
  and not zero everywhere. Sorbetto also requires that :math:`I(tn)+I(tp)>0` and
  :math:`I(fp)+I(fn)>0`. Otherwise, the ranking score would take the same value wherever
  it is defined, which is useless to establish a ranking.
* **Only one satisfaction is available**, the binary one of Section 5.1.
* **Prediction rates.** The paper considers fixed class priors. Sorbetto also considers
  fixed prediction rates, for example with
  :class:`~sorbetto.performance.ConstraintFixedPredictionRates`.
