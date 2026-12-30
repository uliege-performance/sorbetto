The Tile: A 2D Map of Ranking Scores for Two-Class Classification
=================================================================

This page is about :cite:t:`Pierard2024TheTile-arxiv`
(`read on arXiv <https://arxiv.org/pdf/2412.04309>`__).
The numbers of the sections, figures, properties, and lemmas are those of the most
recent version of the paper. The sections whose number starts with "A" are in its
supplementary material.

The paper introduces the *Tile*, a 2D map that organizes an infinity of ranking scores
for two-class classification. Each point :math:`(a,b)` corresponds to some
application-specific preferences: :math:`a` is the trade-off between the true positives
and the true negatives, and :math:`b` is the trade-off between the false negatives and
the false positives. The Tile can be used to compare scores, to rank classifiers, and to
study the properties of rankings.

The ranking scores themselves come from :cite:t:`Pierard2025Foundations`. See
:doc:`the page about that paper <Pierard2025Foundations>` for the performances, the
importances, the orderings, and the rankings.


At a glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the paper
     - In Sorbetto
   * - Tile
     - :class:`~sorbetto.tile.Tile`
   * - Position :math:`(a,b)` on the Tile
     - :class:`~sorbetto.parameterization.ParameterizationDefault`
   * - Canonical ranking score :math:`R_{I_{a,b}}`
     - :meth:`ParameterizationDefault.getCanonicalRankingScore <sorbetto.parameterization.AbstractParameterization.getCanonicalRankingScore>`
   * - Performance orderings placed on the Tile
     - :class:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores`
   * - Tile showing the rank correlations with a score
     - :class:`~sorbetto.tile.CorrelationTile`
   * - Tile showing which classifier is the best
     - :class:`~sorbetto.tile.EntityTile`
   * - Volume Under Tile (VUT)
     - :meth:`ValueTile.getVUT <sorbetto.tile.ValueTile.getVUT>`

In Sorbetto, a Tile is the combination of a *parameterization* (what is the meaning of
the two axes), an optional *flavor* (what the colors show), and some *annotations* (what
is drawn on top). In the paper, there is only one parameterization, and the words
"flavor" and "annotation" are not used.

.. code-block:: python

   import matplotlib.pyplot as plt

   from sorbetto.annotation import AnnotationText
   from sorbetto.flavor import EntityFlavor
   from sorbetto.parameterization import ParameterizationDefault
   from sorbetto.performance import TwoClassClassificationPerformance
   from sorbetto.ranking import Entity, RankingScore
   from sorbetto.tile import EntityTile

   # P({tn}), P({fp}), P({fn}), and P({tp})
   entity_1 = Entity(TwoClassClassificationPerformance(0.35, 0.15, 0.15, 0.35), "A")
   entity_2 = Entity(TwoClassClassificationPerformance(0.25, 0.25, 0.10, 0.40), "B")

   # Where is the score F1 on the Tile?
   parameterization = ParameterizationDefault()
   point = parameterization.locateRankingScore(RankingScore.getF(beta=1.0))
   print(point.x, point.y)  # 1.0 0.5

   # Which entity is the best, depending on the application-specific preferences?
   flavor = EntityFlavor(rank=1, entity_list=[entity_1, entity_2])
   tile = EntityTile(parameterization, flavor)
   tile.appendAnnotation(AnnotationText(RankingScore.getF(beta=1.0)))
   tile.draw()
   plt.show()

For a progressive introduction, see
:doc:`this notebook </src/examples/tile_introduction>`.


Figures of the paper
--------------------

These notebooks reproduce the figures with Sorbetto.

.. list-table::
   :header-rows: 1
   :widths: 65 35

   * - Figure
     - Notebook
   * - Figure 1: the Tile and the iso-performance lines in ROC
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure1_graphicalAbstract>`
   * - Figure 2: the geometry of the ranking scores in ROC
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure2_geometry_in_ROC>`
   * - Figure 3: placement of the canonical ranking scores and of some orderings
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure3_tile>`
   * - Figure 4: rank correlations with the nine probabilistic ranking scores
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure4_correlationTiles>`
   * - Figure 5: the best of four performances
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure5_entityTiles>`
   * - Figure 6: the curves :math:`\gamma_\pi` and :math:`\gamma_\tau`
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure6_noSkillsEquivalenceFlavor>`
   * - Figure 7: rank correlations with the balanced accuracy and Cohen's
       :math:`\kappa`
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure7_behaviorOfOtherScores>`
   * - Figure 8: the effect of a target/prior shift
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure8_grid>`
   * - Figure 9: values achievable by the no-skill classifiers
     - :doc:`open </src/examples/Pierard2024TheTile/Pierard2024TheTile_Figure9_noSkillPerformances>`


Ranking scores for two-class classification (Section 3)
-------------------------------------------------------

Definition and properties (Sections 3.1 and 3.2)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Ranking score :math:`R_I`, Equation (3)
     - :class:`~sorbetto.ranking.RankingScore`
     - With the same conditions on the importance: :math:`I(tn)+I(tp)\ne0` and
       :math:`I(fp)+I(fn)\ne0`.
   * - Property 1: composition with a target/prior shift
     - :meth:`RankingScore.composeWithOperation <sorbetto.ranking.RankingScore.composeWithOperation>`,
       :class:`~sorbetto.performance_operation.OperationClassPriorsShift`
     - The first gives the ranking score :math:`R_{I'}`, the second applies the shift to a
       performance.
   * - Property 2: insensitivity of the ordering to some scalings of the importance
     - :meth:`AbstractParameterization.locateRankingScore <sorbetto.parameterization.AbstractParameterization.locateRankingScore>`
     - All the ranking scores that induce the same ordering are placed at the same
       point.
   * - Definition 1: canonical ranking score :math:`R_{I_{a,b}}`
     - :meth:`ParameterizationDefault.getCanonicalRankingScore <sorbetto.parameterization.AbstractParameterization.getCanonicalRankingScore>`,
       :meth:`RankingScore.isCanonical <sorbetto.ranking.RankingScore.isCanonical>`
     - The importance :math:`I_{a,b}` alone is given by
       :meth:`ParameterizationDefault.getImportance <sorbetto.parameterization.AbstractParameterization.getImportance>`,
       with :class:`~sorbetto.importance.ConstraintCanonical`.
   * - Averaging the importances rather than the scores
     - :class:`~sorbetto.ranking.PerformanceOrderingsInterpolator`
     - For two performance orderings. They must be on the same horizontal or vertical
       line of the Tile, unless the class priors or the prediction rates are fixed.

Correspondences with the ROC space (Section 3.3)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These correspondences are valid only for fixed class priors, so you have to give the prior
of the positive class.

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Ranking score as a function of :math:`FPR` and :math:`TPR`
     - :meth:`RankingScore.toROC <sorbetto.ranking.RankingScore.toROC>`
     -
   * - Pencil of iso-performance lines (Figure 2a)
     - :meth:`RankingScore.getPencilInROC <sorbetto.ranking.RankingScore.getPencilInROC>`,
       :meth:`PencilOfLines.getVertex <sorbetto.geometry.PencilOfLines.getVertex>`
     - The second gives the vertex :math:`(fpr_v,tpr_v)` of the pencil.
   * - Pencil of lines for the parameter :math:`a` (Figure 2b)
     - :meth:`~sorbetto.parameterization.ParameterizationDefault.getPencilParameter1ForValueZeroInROC`
     - The iso-performance line for the value :math:`0` belongs to it.
   * - Pencil of lines for the parameter :math:`b` (Figure 2c)
     - :meth:`~sorbetto.parameterization.ParameterizationDefault.getPencilParameter2ForValueOneInROC`
     - The iso-performance line for the value :math:`1` belongs to it.
   * - Contour plot of a ranking score
     - :meth:`RankingScore.drawInROC <sorbetto.ranking.RankingScore.drawInROC>`
     - See :doc:`this notebook </src/examples/show_ranking_scores_in_ROC>`.


The Tile (Section 4)
--------------------

Canonical ranking scores on the Tile (Sections 4.1 and A.2)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Placement of a score on the Tile
     - :meth:`~sorbetto.parameterization.AbstractParameterization.locateRankingScore`,
       :class:`~sorbetto.annotation.AnnotationText`
     - The first gives the position, the second draws it.
   * - Horizontal and vertical interpolations with :math:`f`-means
     - :class:`~sorbetto.ranking.PerformanceOrderingsInterpolator`,
       :meth:`~sorbetto.ranking.PerformanceOrderingsInterpolator.getMeanGenerator`
     - Without constraint on the performances, the two orderings must be on the same
       horizontal or vertical line, as in the paper. The method gives the
       function :math:`f`.
   * - Indistinguishable samples: median horizontal, where :math:`I(fp)=I(fn)`
     - :meth:`~sorbetto.parameterization.AbstractParameterization.locateRelativeImportanceUnsatisfying`
     - With the arguments ``0.5, 0.5``.
   * - Indistinguishable samples: median vertical, where :math:`I(tn)=I(tp)`
     - :meth:`~sorbetto.parameterization.AbstractParameterization.locateRelativeImportanceSatisfying`
     - With the arguments ``0.5, 0.5``.
   * - Changing the predicted class (Lemma 1)
     - :class:`~sorbetto.performance_operation.OperationPredictedClassChange`,
       :meth:`~sorbetto.parameterization.AbstractParameterization.locateOrderingsInvertedWithOpChangePredictedClass`
     - The first is the operation, the second gives the axis of the flip, that is the
       rising diagonal.
   * - Changing the ground-truth class (Lemma 2)
     - :class:`~sorbetto.performance_operation.OperationGroundtruthClassChange`,
       :meth:`~sorbetto.parameterization.AbstractParameterization.locateOrderingsInvertedWithOpChangeGroundtruthClass`
     - The first is the operation, the second gives the axis of the flip, that is the
       falling diagonal.
   * - Swapping the predicted and ground-truth classes (Lemma 3)
     - :class:`~sorbetto.performance_operation.OperationGroundtruthAndPredictedClassesSwap`
     -
   * - Swapping the negative and positive classes (Lemma 4)
     - :class:`~sorbetto.performance_operation.OperationClassesSwap`
     -
   * - Target/prior shift (Lemma 5), shown as a grid (Section A.2.2)
     - :class:`~sorbetto.performance_operation.OperationClassPriorsShift`,
       :class:`~sorbetto.annotation.AnnotationGridShiftClassPriors`
     - The first applies the shift to a performance, the second draws the grid. For the
       grid of the paper, the old prior is ``0.5``.

For all these operations, the composition :math:`R_I \circ operation` is given by
:meth:`RankingScore.composeWithOperation <sorbetto.ranking.RankingScore.composeWithOperation>`.
The result is :math:`R_{I'}`, or :math:`1-R_{I'}` when either the predicted class or the
ground-truth class is changed. The position of :math:`R_{I'}` on the Tile is given by
:meth:`~sorbetto.parameterization.AbstractParameterization.locateRankingScore`.

Performance orderings on the Tile (Sections 4.2 and A.3)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The position of an ordering is given by
:meth:`~sorbetto.parameterization.AbstractParameterization.locateOrdering`. In the tables
below, :math:`\pi_-` and :math:`\pi_+` are the class priors.

**With all performances.** Most of these scores are also available, with the same method
name, in :class:`~sorbetto.ranking.RankingScore`.

.. list-table::
   :header-rows: 1
   :widths: 32 44 24

   * - Ordering induced by
     - In Sorbetto
     - Position :math:`(a,b)`
   * - TNR
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getTrueNegativeRate`
     - :math:`(0,0)`
   * - TPR
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getTruePositiveRate`
     - :math:`(1,1)`
   * - NPV
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getNegativePredictiveValue`
     - :math:`(0,1)`
   * - PPV
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getPositivePredictiveValue`
     - :math:`(1,0)`
   * - Accuracy
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getAccuracy`
     - :math:`(\frac12,\frac12)`
   * - Bennett's :math:`S_B`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getBennettS`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getBennettS>`
     - :math:`(\frac12,\frac12)`
   * - Similarity coefficients :math:`S_\theta`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getSimilarityCoefficientsS`
     - :math:`(\frac12,\frac12)`
   * - F-score :math:`F_\beta`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getF`
     - :math:`(1,\frac{\beta^2}{1+\beta^2})`
   * - Jaccard's :math:`J_+`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getJaccard`
     - :math:`(1,\frac12)`
   * - Similarity coefficients :math:`T_\theta`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getSimilarityCoefficientsT`
     - :math:`(1,\frac12)`
   * - Jaccard's :math:`J_-`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getInverseJaccard`
     - :math:`(0,\frac12)`
   * - :math:`X^C_{\{tn,tp\}|\{tn,fn,tp\}}`
     - No specific method. Use a :class:`~sorbetto.ranking.RankingScore` with
       ``Importance(itn=1, ifp=0, ifn=1, itp=1)``.
     - :math:`(\frac12,1)`
   * - :math:`X^C_{\{tn,tp\}|\{tn,fp,tp\}}`
     - No specific method. Use a :class:`~sorbetto.ranking.RankingScore` with
       ``Importance(itn=1, ifp=1, ifn=0, itp=1)``.
     - :math:`(\frac12,0)`

The family of similarity coefficients of :cite:t:`Batyrshin2016Visualization`, which is
on the line segment between the accuracy and :math:`F_1`, is not implemented.

**With fixed class priors.** All these methods take the prior of the positive class as
argument.

.. list-table::
   :header-rows: 1
   :widths: 32 44 24

   * - Ordering induced by
     - In Sorbetto
     - Position :math:`(a,b)`
   * - PTN
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getProbabilityTrueNegative`
     - :math:`(0,0)`
   * - PFP (dual order)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getProbabilityFalsePositiveComplement`
     - :math:`(0,0)`
   * - PTP
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getProbabilityTruePositive`
     - :math:`(1,1)`
   * - PFN (dual order)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getProbabilityFalseNegativeComplement`
     - :math:`(1,1)`
   * - Standardized NPV (SNPV)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getStandardizedNegativePredictiveValue`
     - :math:`(0,1)`
   * - NLR (dual order)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getNegativeLikelihoodRatioComplement`,
       :meth:`values of NLR <sorbetto.ranking.TransformedRankingScore.getNegativeLikelihoodRatio>`
     - :math:`(0,1)`
   * - Standardized PPV (SPPV)
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getStandardizedPositivePredictiveValue`
     - :math:`(1,0)`
   * - PLR
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getPositiveLikelihoodRatio`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getPositiveLikelihoodRatio>`
     - :math:`(1,0)`
   * - Weighted accuracy, with the weights :math:`(\lambda_-,\lambda_+)`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getWeightedAccuracy`
     - :math:`a=b=\frac{\lambda_+\pi_-}{\lambda_+\pi_-+\lambda_-\pi_+}`
   * - Balanced accuracy
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getBalancedAccuracy`
     - :math:`(\pi_-,\pi_-)`
   * - Youden's :math:`J_Y`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getYoudenJ`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getYoudenJ>`
     - :math:`(\pi_-,\pi_-)`
   * - Determinant :math:`|\mathcal{C}|` of the confusion matrix
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getNormalizedConfusionMatrixDeterminant`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getNormalizedConfusionMatrixDeterminant>`
     - :math:`(\pi_-,\pi_-)`
   * - Cohen's :math:`\kappa`
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getCohenKappa`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getCohenKappa>`
     - :math:`(\frac{\pi_-^2}{\pi_-^2+\pi_+^2},\frac12)`

The weighted accuracy, the balanced accuracy, SNPV, and SPPV are ranking scores when the
class priors are fixed. They are thus also available in
:class:`~sorbetto.ranking.RankingScore`. Using them on a performance that has other class
priors raises an error.

.. warning::

   Do not use these orderings to compute the *values* of the other scores. For
   Cohen's :math:`\kappa`, for example, the score stored in the ordering is a ranking
   score that only induces the same ordering as :math:`\kappa`.

   These values are given by the methods of :class:`~sorbetto.ranking.TransformedRankingScore`, for
   the scores that are linear, or linear fractional, transformations of ranking scores.

**Characterizing scores and visualizing the robustness.** The rank correlations between
any score and all the ranking scores are shown by a
:class:`~sorbetto.tile.CorrelationTile`, with a
:class:`~sorbetto.flavor.CorrelationFlavor`. The uniform distribution of performances is
:class:`~sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`.
With fixed class priors, it is
:class:`~sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors`.
See :doc:`this notebook </src/examples/correlation_tile>` for an example.

Rankings on the Tile (Sections 4.3 and A.4)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Which classifier is ranked first, second, third, etc.
     - :class:`~sorbetto.tile.EntityTile`, :class:`~sorbetto.flavor.EntityFlavor`
     - See :doc:`this notebook </src/examples/entity_tile>`. To show the rank of one
       classifier instead, use a :class:`~sorbetto.tile.RankingTile`.
   * - Borders between the regions
     - :meth:`RankingScore.equivalent <sorbetto.ranking.RankingScore.equivalent>`,
       :class:`~sorbetto.annotation.AnnotationFrontiersBetweenRankings`
     - The exact curve on which two performances are equivalent, whatever their class
       priors. The annotation draws the curves for all the pairs of performances.
   * - Exact computation of the regions, as polygons (Section A.4.1)
     - Only an approximation:
       :meth:`~sorbetto.tile.SymbolicTile.getCanonicalImportancesForContours`
     - A method of the Entity Tiles. The precision is limited by the resolution of the
       Tile. The algorithm of the paper is used only internally, by
       :class:`~sorbetto.annotation.AnnotationNegativeSkillZonesFixedClassPriors`.

No-skill performances (Sections 4.4 and A.5)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - No-skill performance
     - :meth:`~sorbetto.performance.TwoClassClassificationPerformance.isNonInformative`,
       :meth:`~sorbetto.performance.TwoClassClassificationPerformance.getNonInformative`
     - Methods of :class:`~sorbetto.performance.TwoClassClassificationPerformance`. The
       first tests a performance, the second creates one.
   * - Curve :math:`\gamma_\pi`, for fixed class priors
     - :class:`~sorbetto.annotation.AnnotationCurveFixedClassPriors`
     - It draws the curve. To get its equation, see below the table.
   * - Curve :math:`\gamma_\tau`, for fixed prediction rates
     - :class:`~sorbetto.annotation.AnnotationCurveFixedPredictionRates`
     - It draws the curve. To get its equation, see below the table.
   * - All the curves :math:`\gamma_\pi`, or all the curves :math:`\gamma_\tau`
       (Figure 6)
     - :class:`~sorbetto.flavor.NoSkillsEquivalenceFlavor`
     - It gives the prior, or the prediction rate, of the curve that passes through each
       point.
   * - Cohen's correction for chance, applied to a ranking score
     - :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getCohenCorrected`,
       :meth:`values <sorbetto.ranking.TransformedRankingScore.getCohenCorrected>`
     - The first gives the induced ordering, for fixed class priors. The second gives the
       values, for fixed class priors or prediction rates. The ranking score must be
       canonical, as in the paper, or put all no-skill performances on an equal footing.
   * - No-skill operation, in the definition of Cohen's :math:`\kappa`
     - :class:`~sorbetto.performance_operation.OperationNoSkillCohen`
     -
   * - Counterpart of Scott and Fleiss for the no-skill operation
     - :class:`~sorbetto.performance_operation.OperationNoSkillScottFleiss`
     -
   * - Scott's :math:`\pi` and Fleiss's :math:`\kappa`
     - Not implemented
     - They do not satisfy the axioms of ranking.
   * - What is achievable by the no-skill classifiers (Section A.5.1)
     - :class:`~sorbetto.tile.BestValueTile`, :class:`~sorbetto.flavor.BestValueFlavor`
     - Applied to the two classifiers that always predict the same class.

The curves :math:`\gamma_\pi` and :math:`\gamma_\tau` are returned, as geometric objects,
by these two methods, respectively:

* :meth:`~sorbetto.parameterization.AbstractParameterization.locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedClassPriors`
* :meth:`~sorbetto.parameterization.AbstractParameterization.locateOrderingsPuttingNoSkillPerformancesOnAnEqualFootingForFixedPredictionRates`


Volume Under Tile (Section A.6)
-------------------------------

The closed-form expression of the VUT is implemented in
:meth:`ValueTile.getVUT <sorbetto.tile.ValueTile.getVUT>`, for the default
parameterization. When a class prior or a prediction rate is zero, the convention
:math:`0\ln0=0` is used.

.. warning::

   Do not use the VUT to rank. The ordering that it induces does not satisfy the third
   axiom of :cite:t:`Pierard2025Foundations`.


Other concepts that are not implemented
---------------------------------------

* **Some scores of Section 2.2.** The Bias Index, the G-measure (the geometric mean of TNR
  and TPR), ACP, and :math:`P_4` are not available. The last two induce orderings that are
  incompatible with the axioms of ranking (Section 3.2).
* **The probabilistic scores in general (Section 2.2).** There is no class for the
  unconditional scores :math:`X^U_E` and the conditional scores :math:`X^C_{E_1|E_2}`,
  parameterized by any events. Many of them have their own method, but the class priors and
  the prediction rates are not available as scores.


Differences between the paper and the library
---------------------------------------------

* **Several parameterizations.** The paper only uses the one of
  :class:`~sorbetto.parameterization.ParameterizationDefault`. Sorbetto also provides
  :class:`~sorbetto.parameterization.ParameterizationFocused`, which magnifies the
  surroundings of a given importance, and its variants adapted to some class priors
  or to some prediction rates.
* **More flavors.** Besides those used in the paper, Sorbetto provides, for example,
  :class:`~sorbetto.flavor.ValueFlavor` and :class:`~sorbetto.flavor.RankingFlavor`. Various
  flavors are described in :cite:t:`Halin2024AHitchhikers-arxiv` and
  :cite:t:`Pierard2025AMethodology`.
* **Prediction rates.** The paper places orderings on the Tile for fixed class priors.
  Sorbetto also does it for fixed prediction rates, for example with
  :meth:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores.getMarkedness`.
  Likewise, the counterpart of the target/prior shift is
  :class:`~sorbetto.performance_operation.OperationPredictionRatesShift`.
* **Likelihood ratios.** The orderings induced by NLR and PLR are correct only when the
  class priors are fixed, but Sorbetto does not check it when they are used.
