List of scores and performance orderings
========================================

This table lists, in alphabetical order, all the scores and all the performance
orderings that have a name in Sorbetto. The synonyms are listed separately:
for example, the precision and the positive predictive value are the same score.

- *Score* is the method that returns the score, followed by the class to which it belongs.
  Call it on this class, for example ``RankingScore.getAccuracy()``.
- *Ordering* is the method that returns the performance ordering induced by the score. All
  these methods belong to
  :class:`~sorbetto.ranking.PerformanceOrderingsInducedByRankingScores`.
- When one of them is not shown, there is no such method.

Some methods need arguments. In particular, many scores can be used only for fixed class
priors, or for fixed prediction rates. The details are in the documentation of each method.

.. scores-listing::

Be careful, to compute the value of a score, always use the method *Score*. For some
orderings, the score given by
:attr:`PerformanceOrderingInducedByScores.score <sorbetto.performance.PerformanceOrderingInducedByScores.score>`
ranks in the same way as the score after which the ordering is named, but takes other values.

You can also define your own scores:

- a :class:`~sorbetto.ranking.RankingScore` for any
  :class:`~sorbetto.importance.Importance`;
- a :class:`~sorbetto.ranking.TransformedRankingScore`, which is a function of a ranking
  score;
- a :class:`~sorbetto.ranking.SkillScore`, for any ranking score and reference.
