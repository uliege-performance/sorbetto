![sorbetto banner](https://raw.githubusercontent.com/uliege-performance/sorbetto/ff6c10fb1e89097dfb6d75090702023bc5393459/doc/images/sorbetto_banner.svg)

**Disclaimer: Sorbetto is currently in its early development phase, coming
updates might introduce some breaking changes.**

Sorbetto is a Python Library for producing classification tiles with different
flavors.

Check out the [documentation](https://sorbetto.readthedocs.io/en/latest/) for user guides and a detailed API reference!

## Who is it for?

Model A has the best accuracy, model B the best F1, and model C the best recall.
So, which one is the best? **It depends on what matters to you**, and Sorbetto
shows you how. A *Tile* is a single picture covering an infinite family of
scores, from accuracy to precision, recall, and F-scores. Each point corresponds
to some application preferences, and you see at a glance which model wins where.

Sorbetto is for you if you are...

- **A researcher benchmarking methods.** Stop picking one score, or filling
  tables with ten of them. Show for which preferences your method is the best,
  and whether a "state-of-the-art" claim holds everywhere or only for one score.
- **A practitioner choosing a model.** Missing a disease and raising a false
  alarm rarely have the same cost. Start from what matters in your application,
  and find the model that suits it, instead of relying on a score chosen by
  habit.
- **An organizer of challenges or leaderboards.** Your choice of score can
  decide who wins. See how much the ranking depends on it, and choose a score
  that you can justify, backed by an axiomatic
  [theory of performance-based ranking](https://openaccess.thecvf.com/content/CVPR2025/html/Pierard_Foundations_of_the_Theory_of_Performance-Based_Ranking_CVPR_2025_paper.html)
  published at CVPR 2025.
- **A researcher studying performance evaluation.** Explore ranking scores,
  performance orderings, ROC geometry, rank correlations, and the effect of
  class priors, all in one library.
- **A teacher or a student.** Replace a list of formulas to memorize by one map
  on which accuracy, precision, recall, and F-scores all have their place.

All you need are the normalized confusion matrices of your two-class
classifiers.

## Installing

We recommend installing Sorbetto from PyPI:

```bash
pip install sorbetto
```

But you can also clone this repository for a manual installation:

```bash
git clone https://github.com/uliege-performance/sorbetto.git
cd sorbetto
pip install .
```

## Getting started

Check out our tutorials to learn about the core concepts of Sorbetto
[here](https://sorbetto.readthedocs.io/en/stable/src/tutorial.html)!

You can also have a look at our detailed
[example notebooks](https://sorbetto.readthedocs.io/en/stable/src/examples.html)
and [interactive demos](https://sorbetto.readthedocs.io/en/stable/src/demos.html).

## Contributing

If you want to bring your contribution to this library, we will be happy to
welcome it! Please go through our
[contributor guidelines](https://sorbetto.readthedocs.io/en/stable/src/contributing.html)
to get started.

## Citing us

If you use this code in your work, please cite us accordingly as described in
our documentation [here](https://sorbetto.readthedocs.io/en/stable/src/citing.html).

## License

Copyright 2025-2026 Sébastien Piérard, Anaïs Halin, François Marelli, Simon Pernas, Jérôme Pierre

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at <http://www.apache.org/licenses/LICENSE-2.0>

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
