"""Build the reference from the installed SpinForge package."""
import sys
from pathlib import Path

import spinforge
from docutils import nodes
from docutils.utils.math.latex2mathml import tex2mathml


sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_examples import prepare

prepare()


def render_math(translator, node):
    """Convert the equation during the build for offline reading."""
    inline = isinstance(node, nodes.math)
    math = tex2mathml(node.astext(), inline=inline)
    translator.body.append(math if inline else '<div class="math">' + math + '</div>')
    raise nodes.SkipNode


def setup(app):
    """Use browser-native mathematics for inline and display equations."""
    app.add_html_math_renderer("native", (render_math, None), (render_math, None))


html_math_renderer = "native"

project = "SpinForge"
release = spinforge.__version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.doctest",
              "sphinx.ext.githubpages", "public_api"]
napoleon_google_docstring = False
autodoc_typehints = "none"
autodoc_member_order = "bysource"
html_theme = "basic"
templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["site.css"]
html_js_files = ["site.js"]
html_title = "SpinForge"
html_favicon = "_static/spinforge.webp"
html_copy_source = False
html_show_sourcelink = False
exclude_patterns = ["_build", "README.rst"]
pygments_style = "friendly"
html_context = {"sections": [
    ("Getting started", "start"), ("Concept", "concept"), ("Tutorials", "tutorials"),
    ("API reference", "api")
]}
