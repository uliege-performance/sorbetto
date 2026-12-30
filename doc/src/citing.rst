How to cite us
==============

If you use Sorbetto in your work, please cite the library, as well as the papers that
introduced what you use.


The library
-----------

Sébastien Piérard, Simon Pernas, François Marelli, Anaïs Halin, and Jérôme Pierre.
"*Sorbetto*." Zenodo, 2025.
(`doi:10.5281/zenodo.17591788 <https://doi.org/10.5281/zenodo.17591788>`__)

.. literalinclude:: ../../CITATION.bib
   :language: bibtex

This DOI is the one of version 0.1.0. To refer to the library in general, and not to a
specific version, use `doi:10.5281/zenodo.17591787 <https://doi.org/10.5281/zenodo.17591787>`__,
which always leads to the latest version on Zenodo.


The papers implemented in the library
-------------------------------------

For some of these papers, the section :ref:`From papers to code` tells you where their
concepts are in the library.

**The ranking scores, and the theory behind them**
   Sébastien Piérard, Anaïs Halin, Anthony Cioppa, Adrien Deliège, and Marc Van Droogenbroeck.
   "*Foundations of the Theory of Performance-Based Ranking*." In IEEE/CVF Conference on
   Computer Vision and Pattern Recognition (CVPR), Nashville, Tennessee, USA, June 2025.
   (`read on CVF <https://openaccess.thecvf.com/content/CVPR2025/html/Pierard_Foundations_of_the_Theory_of_Performance-Based_Ranking_CVPR_2025_paper.html>`__,
   `read on arXiv <https://arxiv.org/pdf/2412.04227>`__,
   :doc:`from paper to code <papers/Pierard2025Foundations>`)

**The Tile**
   Sébastien Piérard, Anaïs Halin, Anthony Cioppa, Adrien Deliège, and Marc Van Droogenbroeck.
   "*The Tile: A 2D Map of Ranking Scores for Two-Class Classification*." arXiv,
   abs/2412.04309, 2024.
   (`read on arXiv <https://arxiv.org/pdf/2412.04309>`__,
   :doc:`from paper to code <papers/Pierard2024TheTile-arxiv>`)

**The flavors of Tiles, and how to interpret them**
   Anaïs Halin, Sébastien Piérard, Anthony Cioppa, and Marc Van Droogenbroeck.
   "*A Hitchhiker's Guide to Understanding Performances of Two-Class Classifiers*." arXiv,
   abs/2412.04377, 2024.
   (`read on arXiv <https://arxiv.org/pdf/2412.04377>`__,
   :doc:`from paper to code <papers/Halin2024AHitchhikers-arxiv>`)

**The skill scores and the skill Tile**
   Sébastien Piérard, Adrien Deliège, Anaïs Halin, Anthony Cioppa, and Marc Van Droogenbroeck.
   "*Skill Scores Tailored to Application-Specific Preferences*." arXiv, abs/2612.00085, 2026.
   (`read on arXiv <https://arxiv.org/pdf/2612.00085>`__,
   :doc:`from paper to code <papers/Pierard2026Skill-arxiv>`)

**The interpolation between two performance orderings**
   Sébastien Piérard, Adrien Deliège, and Marc Van Droogenbroeck.
   "*What Is the Optimal Ranking Score Between Precision and Recall? We Can Always Find It and
   It Is Rarely* :math:`F_1`." In IEEE/CVF Conference on Computer Vision and Pattern Recognition
   (CVPR), pages 9722-9731, Denver, CO, USA, June 2026.
   (`read on IEEE Xplore <https://doi.org/10.1109/CVPR54509.2026.00910>`__)

   Sébastien Piérard, Adrien Deliège, and Marc Van Droogenbroeck.
   "*The Optimal Ranking Tradeoffs Between Two Ranking Scores in Two-Class Classification*."
   arXiv, abs/2610.23294, 2026.
   (`read on arXiv <https://arxiv.org/pdf/2610.23294>`__)


Examples of usage of Tiles
--------------------------

These papers use Tiles to analyze and compare performances. The hitchhiker's guide, in the
previous section, is also a detailed example: it compares 74 semantic segmentation models.

**Predicting rankings on unseen domains**
   Sébastien Piérard, Adrien Deliège, Anaïs Halin, and Marc Van Droogenbroeck.
   "*A Methodology to Evaluate Strategies Predicting Rankings on Unseen Domains*." In IEEE
   International Conference on Multimedia and Expo Workshops (ICMEW), Workshop on Big
   Surveillance Data Analysis and Processing (BIG-Surv), Nantes, France, June-July 2025.
   (`read on IEEE Xplore <https://doi.org/10.1109/ICMEW68306.2025.11152102>`__,
   `read on arXiv <https://arxiv.org/pdf/2505.15595>`__)

**Analyzing performances over several domains**
   Sébastien Piérard, Adrien Deliège, and Marc Van Droogenbroeck.
   "*Multi-domain performance analysis with scores tailored to user preferences*." arXiv,
   abs/2512.08715, 2025.
   (`read on arXiv <https://arxiv.org/pdf/2512.08715>`__)

**Detecting illegal waste dumping**
   Thierry Bouwmans, Antonio Greco, Sébastien Piérard, Andrea Vincenzo Ricciardi, Carlo Sansone,
   Marc Van Droogenbroeck, and Bruno Vento. "*Illegal Waste Dumping Detection*." In IEEE/CVF
   Winter Conference on Applications of Computer Vision Workshops (WACVW), pages 539-548,
   Tucson, Arizona, USA, March 2026.
   (`read on IEEE Xplore <https://doi.org/10.1109/WACVW68408.2026.00061>`__)

**Detecting events in videos**
   Anastasia Zakharova, Thierry Bouwmans, Anthony Cioppa, Adrien Deliège, Antonio Greco, Anaïs
   Halin, Kamil Jeziorek, Meghna Kapoor, Tomasz Kryjak, Islam Osman, Sébastien Piérard, Carlo
   Sansone, Mohamed S. Shehata, Renaud Vandeghen, Marc Van Droogenbroeck, and Bruno Vento.
   "*Event Detection in Videos: A Framework for the Development of New Methods*." arXiv,
   abs/2607.04372, 2026.
   (`read on arXiv <https://arxiv.org/pdf/2607.04372>`__)
