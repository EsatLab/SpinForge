"""Run the tutorial notebooks and render the same cells as Sphinx pages."""

import base64
import os
import sys
import re
import textwrap
from pathlib import Path

from nbclient import NotebookClient
import nbformat
import numpy as np
import json
from plotly.offline import get_plotlyjs
import spinforge as sf

docs = Path(__file__).resolve().parent
learn = docs / "learn"


def field_plot():
    """Calculate the levels and thermal spectra of one spin at each field."""
    atom = sf.QuantumSystem()
    site = atom.add("Atom", S=0.5, g=2)
    fields = np.linspace(0, 8, 33)
    bias = np.linspace(-1.3, 1.3, 521)
    levels, spectra = [], []
    for field in fields:
        atom.field = (0, 0, field)
        atom.diagonalize()
        levels.append(atom.energies("meV").tolist())
        junction = sf.TunnelJunction(atom, probe=site, G_st=10e-9, G_ss=40e-9,
                                     temperature=0.35, u=0.5)
        result = junction.spectrum(bias, unit="mV", populations="thermal")
        spectra.append((result.dIdV * 1e9).round(6).tolist())
    data = dict(fields=fields.tolist(), bias=bias.round(4).tolist(),
                levels=levels, spectra=spectra)
    return '<script>\n(() => {\nconst data = ' + json.dumps(data) + ';\n' + (
        docs / "_static/field.js").read_text(encoding="utf8") + '\n})();\n</script>'


def render(path):
    """Execute one self-contained notebook and capture text and figures."""
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    client = NotebookClient(book, kernel_name="python3", timeout=120, record_timing=False)
    # Use the Sphinx interpreter even when Jupyter has a separate default kernel.
    manager = client.create_kernel_manager()
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline")
    client.execute(cwd=str(path.parent), env=env)
    nbformat.validate(book)
    nbformat.write(book, learn / path.name)
    parts = []
    for number, cell in enumerate(book.cells):
        if cell.cell_type == "markdown":
            if cell.source.startswith("# "):
                title = cell.source[2:]
                parts.extend([title + "\n" + "=" * len(title),
                              f":download:`Download notebook <{path.name}>`"])
            elif cell.source.startswith("## "):
                title = cell.source[3:]
                parts.append(title + "\n" + "-" * len(title))
            elif cell.source.startswith("```python"):
                snippet = "\n".join(cell.source.splitlines()[1:-1])
                parts.append(".. code-block:: python\n\n" + textwrap.indent(snippet, "    "))
            elif cell.source.startswith("$$"):
                equation = cell.source.strip("$").strip()
                parts.append(".. math::\n\n" + textwrap.indent(equation, "    "))
            else:
                parts.append(re.sub(r"\$([^$\n]+)\$", r":math:`\1`", cell.source))
            continue
        parts.append(".. code-block:: python\n\n" + textwrap.indent(cell.source, "    "))
        for index, output in enumerate(cell.outputs):
            if output.output_type == "stream":
                parts.append(".. code-block:: text\n\n" + textwrap.indent(output.text, "    "))
            elif "image/png" in output.get("data", {}):
                filename = f"{path.stem}-{number}-{index}.png"
                (learn / filename).write_bytes(base64.b64decode(output.data["image/png"]))
                parts.append(f".. image:: {filename}\n   :alt: {title}\n   :width: 100%")
    (learn / (path.stem + ".rst")).write_text("\n\n".join(parts)+"\n", encoding="utf8")


def prepare():
    """Build the interactive figure, tutorial pages and executed notebook downloads."""
    learn.mkdir(exist_ok=True)
    (docs / "_static/plotly.min.js").write_text(get_plotlyjs(), encoding="utf8")
    (docs / "_static/field.html").write_text(field_plot(), encoding="utf8")
    for notebook in sorted((docs.parent / "examples").glob("*.ipynb")):
        print(f"Running {notebook.name}", flush=True)
        render(notebook)


if __name__ == "__main__":
    prepare()
