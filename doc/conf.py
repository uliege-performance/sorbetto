# Copyright (c) 2025-2027, Sébastien Piérard et al.
# SPDX-License-Identifier: Apache-2.0

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import sys
from datetime import date
from pathlib import Path

# The extensions of Sphinx written for this documentation.
sys.path.insert(0, str(Path(__file__).parent / "extensions"))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "Sorbetto"
copyright = f"2025-{date.today().year}, Sébastien Piérard et al."
author = "Sébastien Piérard et al."

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinxcontrib.bibtex",
    "nbsphinx",
    "sphinx_gallery.load_style",
    # TODO uncomment when nbsphinx will support Sphinx 8.2
    # "sphinx.ext.apidoc",
    # TODO remove when nbsphinx will support Sphinx 8.2
    "sphinxcontrib.apidoc",
    "scores_listing",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# TODO uncomment when nbsphinx will support Sphinx 8.2
# apidoc_modules = [
#     {
#         "path": "../sorbetto",
#         "destination": "api",
#         "separate_modules": True,
#         "no_headings": False,
#         "module_first": True,
#         "max_depth": 1,
#         "automodule_options": {
#             "members",
#             "undoc-members",
#             "show-inheritance",
#         },
#     }
# ]

# TODO remove when nbsphinx will support Sphinx 8.2
apidoc_module_dir = "../sorbetto"
apidoc_output_dir = "api"
apidoc_separate_modules = True
apidoc_module_first = True
apidoc_toc_file = False
apidoc_extra_args = ["-d", "1"]
autodoc_default_options = {
    "show-inheritance": True,
    "undoc-members": True,
    "members": True,
    "special-members": "__and__, __call__, __eq__, __getitem__, __init__, __invert__, __iter__, __len__, __ne__, __or__, __str__",
}


bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
# html_static_path = ["_static"]
html_logo = "images/sorbetto_banner.svg"
html_favicon = "images/sorbetto_logo.svg"
html_show_sourcelink = False
