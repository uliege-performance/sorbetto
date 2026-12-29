A Hitchhiker's Guide to Understanding Performances of Two-Class Classifiers
===========================================================================

This page is about :cite:t:`Halin2024AHitchhikers-arxiv`
(`read on arXiv <https://arxiv.org/pdf/2412.04377>`__).
The numbers of the sections, figures, and definitions are those of the third version of
the paper on arXiv. The sections whose number starts with "A" are in its supplementary
material.

The paper is a practical guide to the *Tile*. It shows how to use it to analyze, compare,
and rank two-class classifiers, in four scenarios: a theoretical analyst, a method
designer, a benchmarker, and an application developer. Each scenario comes with its own
*flavors*, that is with its own values to display on the Tile. They are illustrated with 74
semantic segmentation models.

The Tile itself comes from :cite:t:`Pierard2024TheTile-arxiv`, and the ranking scores from
:cite:t:`Pierard2025Foundations`. See the pages about
:doc:`the former <Pierard2024TheTile-arxiv>` and :doc:`the latter <Pierard2025Foundations>`.


At a glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - In the paper
     - In Sorbetto
   * - Tile (Definition 1)
     - :class:`~sorbetto.tile.Tile`, with
       :class:`~sorbetto.parameterization.ParameterizationDefault`
   * - Correlation Tile (Definition 2)
     - :class:`~sorbetto.tile.CorrelationTile`
   * - Value Tile (Definition 3)
     - :class:`~sorbetto.tile.ValueTile`
   * - Baseline Value Tile (Definition 4)
     - :class:`~sorbetto.tile.WorstValueTile`
   * - State-of-the-Art Value Tile (Definition 5)
     - :class:`~sorbetto.tile.BestValueTile`
   * - Ranking Tile (Definition 6)
     - :class:`~sorbetto.tile.RankingTile`
   * - Entity Tile (Definition 7)
     - :class:`~sorbetto.tile.EntityTile`
   * - No-Skill Tile (Definition 8)
     - :class:`~sorbetto.tile.BestValueTile`, applied to two particular performances
   * - Relative-Skill Tile (Definition 9)
     - Not implemented

Each of these Tiles is built from a parameterization and from the flavor that has the same
name, for example :class:`~sorbetto.flavor.RankingFlavor` for the Ranking Tile.

.. code-block:: python

   import matplotlib.pyplot as plt

   from sorbetto.flavor import EntityFlavor, RankingFlavor, ValueFlavor
   from sorbetto.parameterization import ParameterizationDefault
   from sorbetto.performance import TwoClassClassificationPerformance
   from sorbetto.ranking import Entity
   from sorbetto.tile import EntityTile, RankingTile, ValueTile

   # P({tn}), P({fp}), P({fn}), and P({tp})
   entities = [
       Entity(TwoClassClassificationPerformance(0.60, 0.10, 0.05, 0.25), "A"),
       Entity(TwoClassClassificationPerformance(0.65, 0.05, 0.10, 0.20), "B"),
       Entity(TwoClassClassificationPerformance(0.50, 0.20, 0.02, 0.28), "C"),
   ]
   parameterization = ParameterizationDefault()

   # The method designer: what are the values of the scores for the entity "A"?
   ValueTile(parameterization, ValueFlavor(entities[0].performance)).draw()

   # The benchmarker: what is the rank of the entity "A"?
   RankingTile(parameterization, RankingFlavor(entities[0], entities)).draw()

   # The application developer: which entity is the best?
   EntityTile(parameterization, EntityFlavor(1, entities)).draw()

   plt.show()


Recommended basic theoretical knowledge (Section 3.1)
-----------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Entity :math:`\epsilon` and its performance :math:`P_\epsilon`
     - :class:`~sorbetto.ranking.Entity`
     - Its color, used in the Entity Tiles, is random by default.
   * - Ranking score :math:`R_I`, Equation (3)
     - :class:`~sorbetto.ranking.RankingScore`
     - The scores of Equations (4) to (9) have their own method, for example
       :meth:`~sorbetto.ranking.RankingScore.getAccuracy`.
   * - Axes :math:`a` and :math:`b`, Equations (1) and (2)
     - :class:`~sorbetto.parameterization.ParameterizationDefault`
     - The names of the scores are drawn with
       :class:`~sorbetto.annotation.AnnotationText`.
   * - Performances in ROC (Figure 2)
     - :meth:`TwoClassClassificationPerformance.drawInROC <sorbetto.performance.TwoClassClassificationPerformance.drawInROC>`
     - The dashed lines of the figure are not drawn.


The four scenarios (Section 3.2)
--------------------------------

Scenario 1: the theoretical analyst
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Correlation Tile
     - :class:`~sorbetto.tile.CorrelationTile`,
       :class:`~sorbetto.flavor.CorrelationFlavor`
     - See :doc:`this notebook </src/examples/correlation_tile>`.
   * - Correlation coefficient :math:`f`
     - ``"pearson_r"`` or ``"spearman_rho"``
     - Kendall's :math:`\tau` is also available, with ``"kendall_tau"``.
   * - Macro-averaged IoU (mIoU)
     - No specific method
     - :class:`~sorbetto.flavor.CorrelationFlavor` accepts any function of a performance.
       The mIoU is the mean of :meth:`~sorbetto.ranking.RankingScore.getJaccard` and
       :meth:`~sorbetto.ranking.RankingScore.getInverseJaccard`.
   * - Uniform distributions of performances (Section A.6)
     - :class:`~sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`,
       :class:`~sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors`
     - These are the first two sets of performances in Figure 11.

Scenario 2: the method designer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Value Tile
     - :class:`~sorbetto.tile.ValueTile`, :class:`~sorbetto.flavor.ValueFlavor`
     - See :doc:`this notebook </src/examples/value_tile>`.
   * - Iso-value lines (in blue)
     - :class:`~sorbetto.annotation.AnnotationIsovalueCurves`,
       :meth:`ValueTile.getLineForValue <sorbetto.tile.ValueTile.getLineForValue>`
     - The first draws several lines, the second gives the line for one value.
   * - Interpretation of the gradients
     - :meth:`ValueTile.getExplanation <sorbetto.tile.ValueTile.getExplanation>`
     - The values increase towards the right when :math:`P(\{tp\})>P(\{tn\})`, and towards
       the top when :math:`P(\{fp\})>P(\{fn\})`.
   * - Baseline Value Tile
     - :class:`~sorbetto.tile.WorstValueTile`, :class:`~sorbetto.flavor.WorstValueFlavor`
     - For a given set of performances.
   * - State-of-the-Art Value Tile
     - :class:`~sorbetto.tile.BestValueTile`, :class:`~sorbetto.flavor.BestValueFlavor`
     - For a given set of performances.
   * - Boundaries between the entities (in white)
     - :class:`~sorbetto.annotation.AnnotationContour`
     - It draws, on any Tile, the contours found in another one. Give it the Entity Tile for
       the first rank, or for the last one.

Scenario 3: the benchmarker
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Ranking Tile
     - :class:`~sorbetto.tile.RankingTile`, :class:`~sorbetto.flavor.RankingFlavor`
     - See :doc:`this notebook </src/examples/ranking_tile>`. Entities that are equivalent
       get different ranks, in an arbitrary order.
   * - Range of the ranks of an entity
     - :attr:`~sorbetto.tile.NumericTile.min`, :attr:`~sorbetto.tile.NumericTile.max`
     - Properties of the Ranking Tile. The precision is limited by its resolution.

Scenario 4: the application developer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Entity Tile, for the rank :math:`r`
     - :class:`~sorbetto.tile.EntityTile`, :class:`~sorbetto.flavor.EntityFlavor`
     - See :doc:`this notebook </src/examples/entity_tile>`.
   * - Selection when the importance is known
     - :class:`~sorbetto.ranking.RankingInducedByScore`
     - No Tile is needed. See
       :doc:`this notebook </src/examples/performance_based_ranking>`.
   * - Selection when the importance is given by the practices of a community
     - :meth:`CorrelationTile.maximize <sorbetto.tile.CorrelationTile.maximize>`
     - It gives the point of the Tile at which the correlation with the score used by the
       community is the highest.
   * - Selection when the importance is unknown
     - No specific method
     - See the code below.

When nothing is known about the importance, the paper proposes to minimize the maximum rank
and, in case of a tie, the average rank. With the variables of the previous example:

.. code-block:: python

   def getMaxAndMeanRanks(entity):
       tile = RankingTile(parameterization, RankingFlavor(entity, entities))
       return tile.max, tile.mat_value.mean()


   print(min(entities, key=getMaxAndMeanRanks).name)  # A


Regions where the no-skill performances are better
--------------------------------------------------

In the paper, the hatched areas show where an entity, or a set of entities, is surpassed by
a no-skill performance. They are drawn by
:class:`~sorbetto.annotation.AnnotationNegativeSkillZonesFixedClassPriors`, when all the
performances have the same class priors. This annotation can be put on all the Tiles of
the paper, except the Correlation Tiles. On an Entity Tile, it draws something only for the
first and the last ranks.

As in the paper, these areas are computed without discretizing the Tile.


Supplementary material
----------------------

.. list-table::
   :header-rows: 1
   :widths: 27 38 35

   * - In the paper
     - In Sorbetto
     - Remarks
   * - Value Tile by direct computation (Section A.2.1)
     - :class:`~sorbetto.flavor.ValueFlavor`
     - This is the method that is used by the Value Tile.
   * - Value Tile by interpolation (Section A.2.1)
     - :class:`~sorbetto.ranking.PerformanceOrderingsInterpolator`,
       :meth:`~sorbetto.ranking.PerformanceOrderingsInterpolator.getMeanGenerator`
     - The method gives the function :math:`f` of the :math:`f`-mean:
       :math:`x\mapsto x^{-1}` vertically and :math:`x\mapsto(1-x)^{-1}` horizontally.
   * - Value Tile by equation system resolution (Section A.2.1)
     - Not implemented
     - There is no way to build a performance from the values of some scores.
   * - No-skill performances :math:`\mathbb{P}_{(\Omega,\Sigma)}^{Y\perp\hat{Y}}`
       (Section A.3)
     - :meth:`~sorbetto.performance.TwoClassClassificationPerformance.isNonInformative`,
       :meth:`~sorbetto.performance.TwoClassClassificationPerformance.getNonInformative`
     - The first tests a performance, the second creates one.
   * - Performances with a given prior (Section A.3)
     - :class:`~sorbetto.performance.ConstraintFixedClassPriors`
     -
   * - No-Skill Tile (Section A.3)
     - :class:`~sorbetto.tile.BestValueTile`
     - See the code below.

For fixed class priors, one of the two classifiers that always predict the same class is
always the best no-skill classifier. The No-Skill Tile is thus obtained as follows:

.. code-block:: python

   from sorbetto.flavor import BestValueFlavor
   from sorbetto.performance import FiniteSetOfTwoClassClassificationPerformances
   from sorbetto.tile import BestValueTile

   prior_pos = 0.3
   always_neg = TwoClassClassificationPerformance(1 - prior_pos, 0.0, prior_pos, 0.0)
   always_pos = TwoClassClassificationPerformance(0.0, 1 - prior_pos, 0.0, prior_pos)
   performances = FiniteSetOfTwoClassClassificationPerformances([always_neg, always_pos])
   BestValueTile(parameterization, BestValueFlavor(performances)).draw()

The value is undefined at the corners :math:`NPV` and :math:`PPV`, because one of these two
classifiers never predicts the corresponding class.


What is not implemented
-----------------------

* **The Relative-Skill Tile (Section A.3).** Its values can be computed from the ones of the
  State-of-the-Art Value Tile and of the No-Skill Tile, that are given by
  :attr:`~sorbetto.tile.Tile.mat_value`. They are negative where the no-skill performances
  surpass the state of the art.
* **The report (Sections A.2 and A.7).** The notebook that generates it is provided with the
  paper, not with Sorbetto.
* **The data of the illustration (Section A.4).** The performances of the 74 models are not
  included in Sorbetto. They are listed in Section A.7 of the paper.
* **The multi-class classification (Section 4).** Sorbetto is only for two classes.


Differences between the paper and the library
---------------------------------------------

* **Names of two Tiles.** The Baseline Value Tile and the State-of-the-Art Value Tile are
  called :class:`~sorbetto.tile.WorstValueTile` and :class:`~sorbetto.tile.BestValueTile`,
  because they can be used with any set of performances, as for the No-Skill Tile.
* **Several parameterizations.** The paper only uses the one of
  :class:`~sorbetto.parameterization.ParameterizationDefault`. The flavors can be used with
  all the parameterizations of Sorbetto, but some annotations, such as the hatched areas,
  only work with the default one.
* **One more flavor.** :class:`~sorbetto.flavor.NoSkillsEquivalenceFlavor` comes from
  :cite:t:`Pierard2024TheTile-arxiv`.
