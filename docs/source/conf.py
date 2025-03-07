# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

from datetime import date

project = "pyCBM"
copyright = f"{date.today().year}, Michael Pereira"
author = "Michael Pereira"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    # "sphinx.ext.githubpages",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    # "sphinx.ext.graphviz",
    "autoapi.extension",
    # "nbsphinx",
    "sphinx_copybutton",
    "sphinx_math_dollar",
    "sphinxcontrib.bibtex",
    "sphinxcontrib.mermaid",
    # "notfound.extension",
    "sphinxcontrib.tikz",
    "sphinxcontrib.bayesnet",
]

# notfound_ulrs_prefix = None

mathjax3_config = {
    "tex2jax": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
    }
}

bibtex_bibfiles = ["refs.bib"]

napoleon_numpy_docstring = True

autoapi_dirs = [
    "../../pycbm",
]
# autoapi_options = {
#     "members": True,
#     "undoc-members": True,
#     "show-module-summary": True,
#     "private_members": False,
#     "special-members": True,
# }
autoapi_type = "python"
autoapi_generate_api_docs = True
autoapi_keep_files = True
templates_path = ["_templates"]
exclude_patterns = []

myst_enable_extensions = [
    "dollarmath",
]
myst_fence_as_directive = ["mermaid", "graphviz"]
mermaid_version = "11.4.1"
# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = "alabaster"
html_theme = "sphinx_book_theme"
html_static_path = ["_static"]

html_logo = "pycbm.webp"

# html_theme = "furo"
# html_theme_options = {
#     "sidebar_hide_name": True,
# }
html_theme_options = {
    "repository_url": "https://github.com/michaelfsp/pycbm",
    "use_repository_button": True,
    "use_download_button": False,
}
