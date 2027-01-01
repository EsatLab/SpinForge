"""Document each SpinForge export once at its public module path."""
from importlib import import_module
from inspect import isclass, ismodule, isroutine
from pathlib import Path
from pkgutil import walk_packages

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

import spinforge


def public_owners():
    """Prefer the defining name over aliases, then a stable public fallback."""
    modules = [spinforge]
    for info in walk_packages(spinforge.__path__, spinforge.__name__ + "."):
        if not info.name.rsplit(".", 1)[-1].startswith("_"):
            modules.append(import_module(info.name))

    candidates = {}
    for module in modules:
        for name in module.__all__:
            obj = getattr(module, name)
            if name.startswith("_") or not (isclass(obj) or isroutine(obj)):
                continue
            rank = (module.__name__ != obj.__module__, name != obj.__name__,
                    module.__name__, name)
            candidates.setdefault(id(obj), []).append(rank)
    return {key: min(paths)[2:] for key, paths in candidates.items()}


class PublicAPI(SphinxDirective):
    """Apply the export policy and delegate signatures and NumPy sections to autodoc."""

    required_arguments = 1
    option_spec = {"exports-only": directives.flag}

    def run(self):
        module = import_module(self.arguments[0])
        owners = self.env.app.spinforge_owners
        self.env.note_dependency(str(Path(__file__).resolve()))
        self.env.note_dependency(module.__file__)
        excluded = []
        for name in module.__all__:
            obj = getattr(module, name)
            # The defining module can start or stop exporting a shared object.
            origin = getattr(obj, "__module__", None)
            if origin and origin != module.__name__ and origin.startswith("spinforge."):
                self.env.note_dependency(import_module(origin).__file__)
            owner = owners.get(id(obj), (module.__name__, name))
            if name.startswith("_") or ismodule(obj) or owner != (module.__name__, name):
                excluded.append(name)
                continue
            # A mixin's source can change without touching the public subclass.
            if isclass(obj):
                for base in obj.__mro__:
                    if base.__module__.startswith("spinforge."):
                        self.env.note_dependency(import_module(base.__module__).__file__)

        if "exports-only" in self.options and len(excluded) == len(module.__all__):
            return []
        lines = [f".. automodule:: {module.__name__}", "   :members:", "   :inherited-members:"]
        if excluded:
            lines.append("   :exclude-members: " + ", ".join(excluded))
        container = nodes.container()
        source = self.env.doc2path(self.env.docname)
        self.state.nested_parse(StringList(lines + [""], source=source), self.content_offset, container)
        return container.children


def discover(app):
    """Collect aliases once per build, independently of page read order."""
    app.spinforge_owners = public_owners()


def setup(app):
    """Enable module-level discovery on the API reference pages."""
    app.connect("builder-inited", discover)
    app.add_directive("public-api", PublicAPI)
    return {"parallel_read_safe": True, "parallel_write_safe": True}

