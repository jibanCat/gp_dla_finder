"""Sphinx configuration for the public Read the Docs and local builds."""

from __future__ import annotations

import subprocess
from pathlib import Path

project = "gp_dla_finder"
author = "Ming-Feng Ho"
copyright = "2026, Ming-Feng Ho"  # noqa: A001

try:
    from importlib.metadata import version as _version

    release = _version("gp_dla_finder")
except Exception:  # pragma: no cover - docs may build from a source tree
    release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_nb",
    "sphinx_copybutton",
]

# Notebooks in the docs are executed at build time, so a published page can never
# show output that the current code would not produce.
nb_execution_mode = "auto"
nb_execution_timeout = 600

# html_image: figures are written as <picture> so the SAME markup renders in
# the hosted Sphinx site and in GitHub's source view. MyST {image} directives
# show up as literal code blocks on GitHub.
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "html_image",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_logo = "_static/logo-light.png"
html_favicon = None
html_theme_options = {
    "logo": {
        "image_light": "_static/logo-light.png",
        "image_dark": "_static/logo-dark.png",
        "alt_text": "GP DLA Finder",
    },
    "github_url": "https://github.com/jibanCat/gp_dla_finder",
    "announcement": "Source revision unavailable",
    "show_prev_next": True,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
}

# A source archive can sit inside an unrelated checkout. Only link our own HEAD.
_root = Path(__file__).resolve().parents[1]
if (_root / ".git").exists():
    try:
        _commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass  # Git metadata is optional for offline documentation builds.
    else:
        html_theme_options["announcement"] = (
            f'Documentation built from <a href="{html_theme_options["github_url"]}'
            f'/tree/{_commit}">{_commit[:12]}</a>'
        )

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}

autodoc_member_order = "bysource"
autodoc_typehints = "description"
