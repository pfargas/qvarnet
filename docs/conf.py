"""Sphinx configuration. Build: ``uv run sphinx-build -W -b html docs docs/_build/html``."""

import re
from importlib.metadata import version as _dist_version
from pathlib import Path

import qvarnet

project = "qvarnet"
author = "Pau Fargas"
copyright = "2025–2026, Pau Fargas"
release = _dist_version("qvarnet")
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]

# notes/ is unpublished working material; README.md is the GitHub-side index.
exclude_patterns = ["_build", "notes", "README.md", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# A package's __init__ re-exports its modules' names; document each object once, in
# the module that defines it. The public namespace gets its own table (api/public.md).
autodoc_default_options = {"members": True, "show-inheritance": True, "ignore-module-all": True}
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
}

html_theme = "furo"
html_title = f"qvarnet {release}"

# --------------------------------------------------------------------------- #
# The top-level namespace, generated from qvarnet.__all__ so it cannot go stale.
# --------------------------------------------------------------------------- #
_HERE = Path(__file__).parent
_LAYERS = ["core", "physics", "ansatz", "sampling", "optim", "analysis", "callbacks", "vmc"]


def _write_public_api():
    by_layer = {layer: [] for layer in _LAYERS}
    for name in qvarnet.__all__:
        obj = getattr(qvarnet, name)
        module = obj.__module__
        layer = module.split(".")[1]
        by_layer.setdefault(layer, []).append(f"{module}.{obj.__name__}")
    lines = [
        "# `qvarnet` — the top-level namespace",
        "",
        "Everything below is importable as `qv.<name>` after `import qvarnet as qv`;",
        "each entry links to the module that defines it.",
        "",
    ]
    for layer, paths in by_layer.items():
        if not paths:
            continue
        lines += [f"## {layer}", "", "```{eval-rst}", ".. autosummary::", ""]
        lines += [f"   {p}" for p in paths] + ["```", ""]
    out = _HERE / "api" / "public.md"
    text = "\n".join(lines)
    if not out.exists() or out.read_text() != text:
        out.write_text(text)


_write_public_api()

# --------------------------------------------------------------------------- #
# README and CONTRIBUTING are included from the repo root, where they link to
# notebooks/ and examples/. Those are not part of the site: send them to GitHub.
# --------------------------------------------------------------------------- #
_GITHUB = "https://github.com/pfargas/qvarnet/blob/main/"


_ON_SITE = {
    "](docs/)": "](https://github.com/pfargas/qvarnet/tree/main/docs)",
    "](docs/adr/)": "](adr/0001-correlated-error-estimates.md)",
    "](CONTRIBUTING.md)": "](contributing.md)",
}


def _link_out(app, path, docname, content):
    for old, new in _ON_SITE.items():
        content[0] = content[0].replace(old, new)
    content[0] = re.sub(
        r"\]\((notebooks/|examples/|LICENSE|\.\)|tests/|scripts/|src/)",
        lambda m: "](" + _GITHUB + (m.group(1) if m.group(1) != ".)" else ")"),
        content[0],
    )


# --------------------------------------------------------------------------- #
# Docstrings write maths as plain text (|ψ|², |z| < 3). In reST a pair of bars is a
# substitution reference, so escape every bar outside ``literals``.
# --------------------------------------------------------------------------- #
_LITERAL = re.compile(r"(``.*?``)")


def _escape_bars(app, what, name, obj, options, lines):
    for i, line in enumerate(lines):
        if line.lstrip().startswith(">>>") or "|" not in line:
            continue
        parts = _LITERAL.split(line)
        lines[i] = "".join(p if p.startswith("``") else p.replace("|", r"\|") for p in parts)


def setup(app):
    app.connect("include-read", _link_out)
    app.connect("autodoc-process-docstring", _escape_bars)
