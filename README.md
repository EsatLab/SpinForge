<img src="docs/_static/spinforge.webp" width="104" alt="SpinForge logo">

# SpinForge

**Build spin Hamiltonians the way you write them.**

Model individual atoms and coupled spin systems on surfaces. Explore spin excitations, follow transitions between quantum states and simulate tunneling spectra.

Developed by the [Esat Lab](http://www.esat-lab.com/) at the Peter Grünberg Institute for Quantum Nanoscience (PGI-3), Forschungszentrum Jülich.

![Python 3.10 or later](https://img.shields.io/badge/Python-3.10%2B-0072b2)
[![GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-445566)](LICENSE)

[Documentation](https://esatlab.github.io/SpinForge/) · [Getting started](https://esatlab.github.io/SpinForge/start.html) · [Concept](https://esatlab.github.io/SpinForge/concept.html) · [Tutorials](https://esatlab.github.io/SpinForge/tutorials.html) · [API reference](https://esatlab.github.io/SpinForge/api.html)

**Development status** · SpinForge is under active development. The public API may still change. See the [changelog](CHANGELOG.md) for changes to function names.

![The two energy levels of a spin-½ atom separate as the field increases. At 4 T the conductance steps occur at opposite bias polarities.](docs/_static/zeeman.png)

At 4 T, the two states of a spin-½ atom with *g* = 2 lie 0.463 meV apart. Once tunneling electrons can supply this energy, they can flip the spin. The dotted lines in the spectrum mark the thresholds at ±0.463 mV for an unpolarized tip at 350 mK. [Change the field and watch the steps move](https://esatlab.github.io/SpinForge/).

## What can you model?

SpinForge follows the mathematical language of quantum mechanics. You define a quantum system, construct its Hamiltonian using physical interactions or quantum mechanical operators, and calculate the quantities of interest.

- **Spin systems** — Combine electronic spins, orbital angular momenta and nuclear spins.
- **Hamiltonians** — Include magnetic anisotropy, Zeeman interactions, exchange and dipolar coupling, or write your own terms.
- **Observables** — Calculate magnetization, spin correlations and transition matrix elements.
- **Parameter sweeps** — Follow eigenstates through level crossings and plot how observables change.
- **Tunneling spectroscopy** — Simulate currents and differential conductance spectra, calculate transition rates and determine state populations.
- **Magnetization dynamics** — Calculate mean first-passage times and identify the most probable transition paths.
- **Visualization** — Plot results with Matplotlib or explore them interactively with Plotly.

## A first example

What happens when two spins with $S=1/2$ interact? For isotropic exchange, the Hamiltonian reads

$$
\hat H = J\,\hat{\mathbf S}_1 \cdot \hat{\mathbf S}_2 .
$$

Write the scalar product directly in Python. SpinForge uses eV internally, so we convert the exchange energy when we construct the Hamiltonian.

```python
import spinforge as sf

system = sf.QuantumSystem()
a = system.add("A", S=0.5)
b = system.add("B", S=0.5)

J = sf.Parameter("J", 1.0, "meV")
system.H = J.as_unit("eV") * a.S.dot(b.S)
system.diagonalize()

print(system.energies("meV").round(3))
```

```text
[-0.75  0.25  0.25  0.25]
```

The antiferromagnetic exchange interaction produces a singlet ground state and a threefold-degenerate triplet 1 meV above it. Try changing the sign of `J`. Which state now has the lowest energy?

## Installation

Use Python 3.10 or later. Select **Code → Download ZIP**, extract the archive and open a terminal in the folder containing `pyproject.toml`. Run

```bash
python -m pip install .
```

For an editable installation with Git, use

```bash
git clone https://github.com/EsatLab/SpinForge.git
cd SpinForge
python -m pip install -e .
```

The [installation guide](https://esatlab.github.io/SpinForge/start.html) explains how to verify your installation and open your first notebook.

## Tutorials

Open a notebook below to view the calculations and plots on GitHub, or run it locally to explore your own parameters.

| Notebook | What you will learn |
| --- | --- |
| [01 · Single spin](examples/01_single_spin.ipynb) | Construct a Hamiltonian and explore its eigenstates. |
| [02 · Parameter sweeps](examples/02_sweep.ipynb) | Follow energy levels, track eigenstates and calculate magnetization. |
| [03 · Tunneling spectroscopy](examples/03_tunneling.ipynb) | Simulate differential conductance spectra, populations and transition rates. |
| [04 · Coupled spins](examples/04_coupled_spins.ipynb) | Investigate exchange interactions, spin correlations and local excitations. |

## Build the documentation locally

From the repository root, use Python 3.12 and run

```bash
python -m pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` to explore the site. The build runs the four
notebooks and generates the plots. See the [build and publishing guide](docs/README.rst)
for instructions on previewing the site and publishing it on GitHub Pages.

## How to cite SpinForge

If you use SpinForge in your scientific work, please cite the software together with the relevant [method references](https://esatlab.github.io/SpinForge/#method-references).

```bibtex
@software{SpinForge,
  title  = {{SpinForge}: A Python framework for modeling quantum spin systems on surfaces},
  author = {Esat, Taner},
  year   = {2027},
  url    = {https://github.com/EsatLab/SpinForge}
}
```

## Support and contributions

Questions, suggestions and contributions are welcome. If you encounter a bug or would like to propose a new feature or physical model, please [open an issue](https://github.com/EsatLab/SpinForge/issues) or contact Taner Esat at **t.esat [at] fz-juelich.de**.

When reporting a problem, please include your SpinForge version and a short example that reproduces the issue.

## License

SpinForge is licensed under the [GNU General Public License v3.0](LICENSE) (GPL-3.0-only).
