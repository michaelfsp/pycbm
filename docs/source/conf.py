# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "pyCBM"
copyright = "2024, Michael Pereira"
author = "Michael Pereira"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    # "sphinx.ext.githubpages",
    # "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "autoapi.extension",
    "notfound.extension",
    # "nbsphinx",
    "sphinx_copybutton",
]

napoleon_numpy_docstring = True

autoapi_dirs = [
    "../../pycbm",
]

templates_path = ["_templates"]
exclude_patterns = []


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
