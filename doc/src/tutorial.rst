.. _Getting started:

Getting started
===============

Welcome to the beginner's guide to Sorbetto! 

As you go through this collection of tutorials, it will first get you up and
running with the library in no time, then teach you the fundamental concepts
behind Sorbetto, and finally provide in-depth explanations of more advanced
concepts.

The tutorials are top-down: they start from complete Tiles. If you prefer to learn
bottom-up, from the elementary building blocks to the Tiles, go to
:ref:`Sorbetto from the bottom up`.

.. toctree::
    :maxdepth: 2
    :glob:
    :numbered: 2

    tutorials/01_hello_sorbetto


.. TODO write the tutorials
.. 0. Hello Sorbetto!
..     Intro au tutoriel: ça marche en 5 lignes !
.. 1. Get familiar with the performance-based ranking
..     (link to the demo of the class RankingInducedByScore by François)
.. 2. Get familiar with the application-specific preferences and the Tile
..     (link to the demo corresponding to Figure 1 or 3 of Paper 2)
.. 3. Parametrisations
.. 4. Get familiar with the Value Flavor
.. 5. Get familiar with the Ranking Flavor
.. 6. Get familiar with the Entity Flavor
.. 7. Get familiar with Correlation Flavors
.. 8. The duality between Performances and Ranking Scores
.. 9. Use-case: Sorbetto for the theoretical analyst
.. 10. Use-case: Sorbetto for the method designer
.. 11. Use-case: Sorbetto for the benchmarker
.. 12. Use-case: Sorbetto for the app developer


.. _Sorbetto from the bottom up:

Sorbetto from the bottom up
---------------------------

Sorbetto is made of twelve subpackages, organized in layers: each one uses only those
presented before it. This section presents them in a nutshell, from the lowest level to
the highest one. Only the main classes are mentioned; follow the link at the beginning
of each subsection for the complete list.

The code blocks form a single program: run them in order, as each one can use the
variables defined in the previous ones.


core: what is shared by all
^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.core` contains the few things that are needed everywhere. The one to know
is :class:`~sorbetto.core.Named`, the base class of most classes in Sorbetto. It provides
the property :attr:`~sorbetto.core.Named.name`, with a default value. The names are used in the titles, the
legends, and the messages.

.. code-block:: python

   from sorbetto.core import Named

   thing = Named("unnamed thing")
   print(thing.name)  # unnamed thing
   thing.name = "my thing"
   print(thing.name)  # my thing


math: functions and relations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.math` contains mathematical tools that know nothing about classification.

- :class:`~sorbetto.math.LinearTransformation` and
  :class:`~sorbetto.math.LinearFractionalTransformation` are functions of one variable.
  Many scores are related to each other by such functions.
- :class:`~sorbetto.math.AbstractHomogeneousBinaryRelation` is the base class for the
  relations, such as "is better than" or "is equivalent to".

For example, the Jaccard index is a function of the :math:`F_1` score,
:math:`J = F_1 / (2 - F_1)`. As it is strictly increasing, these two scores always rank
in the same way.

.. code-block:: python

   from sorbetto.math import LinearFractionalTransformation

   # x -> (a x + b) / (c x + d)
   jaccard_from_f1 = LinearFractionalTransformation(a=1.0, b=0.0, c=-1.0, d=2.0)
   print(round(jaccard_from_f1(0.8), 3))  # 0.667
   print(jaccard_from_f1.isStrictlyIncreasing(0.0, 1.0))  # True


geometry: points, lines, and curves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.geometry` contains the geometric objects of the plane that are useful to
study and to draw Tiles: :class:`~sorbetto.geometry.Point`,
:class:`~sorbetto.geometry.Line`, :class:`~sorbetto.geometry.PencilOfLines` (all the
lines passing through a given point), :class:`~sorbetto.geometry.Conic`,
:class:`~sorbetto.geometry.BilinearCurve`, etc. For example, the places of a Tile where
the scores take a given value form a line, and all these lines belong to a pencil.

.. code-block:: python

   from sorbetto.geometry import Line

   # a x + b y + c = 0
   diagonal = Line(1.0, -1.0, 0.0)
   antidiagonal = Line(1.0, 1.0, -1.0)
   point = diagonal.getIntersectionWithLine(antidiagonal)
   print(point.x, point.y)  # 0.5 0.5

The coefficients must be of type ``float``: write ``1.0``, not ``1``.


performance: how good is a classifier?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.performance` contains the central object of the library,
:class:`~sorbetto.performance.TwoClassClassificationPerformance`. It is a normalized
confusion matrix: the probabilities of a true negative, a false positive, a false
negative, and a true positive, whose sum is 1. **The order is the same everywhere in
Sorbetto: tn, fp, fn, tp.**

- :class:`~sorbetto.performance.FiniteSetOfTwoClassClassificationPerformances` groups
  several performances, to process them together efficiently.
- :class:`~sorbetto.performance.AbstractScore` is the base class of all scores, that is,
  of the functions that give a value to a performance.
- :class:`~sorbetto.performance.ConstraintFixedClassPriors` and
  :class:`~sorbetto.performance.ConstraintFixedPredictionRates` describe the performances
  that share the same class priors or the same prediction rates.

.. code-block:: python

   from sorbetto.performance import TwoClassClassificationPerformance

   performance = TwoClassClassificationPerformance(ptn=0.5, pfp=0.2, pfn=0.1, ptp=0.2)
   prior_pos = performance.pfn + performance.ptp  # the prior of the positive class
   print(round(prior_pos, 3))  # 0.3
   # Is it better than guessing without looking at the input?
   print(performance.isAboveNonInformatives())  # True


performance_distribution: random performances
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.performance_distribution` contains probability distributions of
performances. They are useful to simulate competitors, or to study the scores without any
real classifier. All of them can draw performances at random, sample them on a regular
grid, and compute the probability of a linear inequality.

- :class:`~sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformances`
  covers all performances, and
  :class:`~sorbetto.performance_distribution.DirichletDistributionOfTwoClassClassificationPerformances`
  generalizes it.
- :class:`~sorbetto.performance_distribution.UniformDistributionOfTwoClassClassificationPerformancesForFixedClassPriors`
  is limited to the performances with given class priors.

.. code-block:: python

   from sorbetto.performance_distribution import (
       UniformDistributionOfTwoClassClassificationPerformances,
   )

   distribution = UniformDistributionOfTwoClassClassificationPerformances()
   competitors = distribution.drawAtRandom(100)
   # The probability that the accuracy is at most 0.7: ptn + ptp - 0.7 <= 0
   probability = distribution.getProbabilityBelowHyperplane(1.0, 0.0, 0.0, 1.0, -0.7)
   print(round(probability, 3))  # 0.784


importance: what matters for the application?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.importance` is the counterpart of the performances:
:class:`~sorbetto.importance.Importance` encodes the preferences of an application, with
one non-negative number for each of tn, fp, fn, and tp. Only their proportions matter.

- An importance is *canonical* when the correct outcomes (tn and tp) receive, in total,
  as much importance as the incorrect ones (fp and fn). See
  :class:`~sorbetto.importance.ConstraintCanonical`.
- :class:`~sorbetto.importance.LinearInterpolationOfImportances` goes progressively from
  some preferences to other ones.

.. code-block:: python

   from sorbetto.importance import Importance

   # Missing a positive is four times worse than raising a false alarm.
   importance = Importance(itn=5, ifp=2, ifn=8, itp=5)
   print(importance.isCanonical())  # True


performance_operation: transforming performances
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.performance_operation` contains functions that turn a performance, or a
finite set of performances, into another one.

- :class:`~sorbetto.performance_operation.OperationClassPriorsShift` and
  :class:`~sorbetto.performance_operation.OperationPredictionRatesShift` change the class
  priors or the prediction rates.
- :class:`~sorbetto.performance_operation.OperationPredictedClassChange` and
  :class:`~sorbetto.performance_operation.OperationClassesSwap` are examples of
  operations that rearrange the confusion matrix.
- :class:`~sorbetto.performance_operation.OperationNoSkillCohen` gives the performance
  that would be obtained by chance, with the same class priors and prediction rates.

For example, what would the performance be if the two classes were equally likely?

.. code-block:: python

   from sorbetto.performance_operation import OperationClassPriorsShift

   shift = OperationClassPriorsShift(src_prior_pos=prior_pos, dst_prior_pos=0.5)
   shifted = shift(performance)
   print(round(shifted.pfn + shifted.ptp, 3))  # 0.5


ranking: scores and rankings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.ranking` is where performances meet preferences.
:class:`~sorbetto.ranking.RankingScore` gives a value to a performance, according to an
importance :math:`I`:

.. math::

   R_I = \frac{I(tn) P(tn) + I(tp) P(tp)}
   {I(tn) P(tn) + I(fp) P(fp) + I(fn) P(fn) + I(tp) P(tp)}

The accuracy, the precision, the recall, the :math:`F_\beta`, etc. are particular cases.

- :class:`~sorbetto.ranking.TransformedRankingScore` and
  :class:`~sorbetto.ranking.SkillScore` cover other scores, such as Cohen's kappa.
- :class:`~sorbetto.ranking.Entity` is something to rank: a performance with a name and a
  color. :class:`~sorbetto.ranking.RankingInducedByScore` ranks entities.

.. code-block:: python

   from sorbetto.ranking import Entity, RankingInducedByScore, RankingScore

   always_negative = TwoClassClassificationPerformance(0.7, 0.0, 0.3, 0.0)
   entities = [Entity(performance, "mine"), Entity(always_negative, "always negative")]
   for score in [RankingScore.getAccuracy(), RankingScore(importance)]:
       ranking = RankingInducedByScore(entities, score)
       print([entity.name for entity in ranking.getEntitiesAtRank(1)])
   # ['mine', 'always negative'] -> a tie with the accuracy
   # ['mine'] -> but not with our preferences


parameterization: preferences on a map
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.parameterization` defines the two axes of the Tiles: each point
corresponds to an importance. With
:class:`~sorbetto.parameterization.ParameterizationDefault`, the horizontal axis :math:`a`
goes from "only the true negatives matter" to "only the true positives matter", and the
vertical axis :math:`b` goes from "only the false positives matter" to "only the false
negatives matter". These two numbers are enough to describe all the rankings that the
ranking scores can produce.

- :class:`~sorbetto.parameterization.ParameterizationFocused` magnifies the surroundings
  of some preferences.
- :class:`~sorbetto.parameterization.ParameterizationAdaptedToClassPriors` and
  :class:`~sorbetto.parameterization.ParameterizationAdaptedToPredictionRates` are
  adapted to given class priors or prediction rates.

.. code-block:: python

   from sorbetto.parameterization import ParameterizationDefault

   parameterization = ParameterizationDefault()
   my_score = RankingScore(importance)
   print(parameterization.getValueParameter1(my_score))  # 0.5
   print(parameterization.getValueParameter2(my_score))  # 0.8


flavor: what the colors show
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.flavor` contains functions of the importance. They determine what a Tile
shows at each point. A flavor is either numeric or symbolic.

- :class:`~sorbetto.flavor.ValueFlavor`: what is the value of the ranking score for a
  given performance?
- :class:`~sorbetto.flavor.WorstValueFlavor` and
  :class:`~sorbetto.flavor.BestValueFlavor`: what is the lowest or the highest value in a
  set of performances?
- :class:`~sorbetto.flavor.RankingFlavor`: what is the rank of a given entity?
- :class:`~sorbetto.flavor.EntityFlavor`: which entity has a given rank? (symbolic)
- :class:`~sorbetto.flavor.CorrelationFlavor`: how much are the ranking score and another
  score correlated?

.. code-block:: python

   from sorbetto.flavor import ValueFlavor

   flavor = ValueFlavor(performance)
   print(round(flavor(importance), 3))  # 0.745
   print(round(my_score(performance), 3))  # 0.745, this is the same thing


annotation: what is drawn on top
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.annotation` contains what can be added on top of the colors.

- :class:`~sorbetto.annotation.AnnotationText` shows where a score is on the Tile.
- :class:`~sorbetto.annotation.AnnotationIsovalueCurves` draws the curves along which the
  value is constant.
- :class:`~sorbetto.annotation.AnnotationGeometric` draws any object of
  :mod:`sorbetto.geometry`.
- :class:`~sorbetto.annotation.AnnotationImportanceCompass` reminds the reader of the
  meaning of the axes.

.. code-block:: python

   from sorbetto.annotation import (
       AnnotationGeometric,
       AnnotationIsovalueCurves,
       AnnotationText,
   )

   annotations = [
       AnnotationIsovalueCurves(),
       AnnotationGeometric(diagonal, color="black"),
       AnnotationText(my_score, color="green"),
   ]


tile: everything together
^^^^^^^^^^^^^^^^^^^^^^^^^

:mod:`sorbetto.tile` is the top of the pile. A :class:`~sorbetto.tile.Tile` combines a
parameterization (the axes), a flavor (the colors), and annotations (drawn in the order in
which they were added). There is one class per type of flavor, for example
:class:`~sorbetto.tile.ValueTile`, :class:`~sorbetto.tile.RankingTile`,
:class:`~sorbetto.tile.EntityTile`, and :class:`~sorbetto.tile.CorrelationTile`. Some of
them have additional methods, such as
:meth:`ValueTile.getVUT <sorbetto.tile.ValueTile.getVUT>`, the average value over the Tile.

.. code-block:: python

   from sorbetto.tile import ValueTile

   tile = ValueTile(parameterization, flavor)
   for annotation in annotations:
       tile.appendAnnotation(annotation)
   fig, ax = tile.draw()
   print(round(tile.getVUT(), 3))  # 0.693

An annotation that is not compatible with the Tile is not added, and a warning is logged:
have a look at the log if something is missing in your figure.

You now know all the layers. To see more Tiles, and to learn how to interpret them, follow
the tutorials at the top of this page, or have a look at the :ref:`Examples`.
