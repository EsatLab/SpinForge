Getting started
===============

Installation
------------

Use Python 3.10 or later. Choose one of the two installation methods below.
Both give you the source code and all four tutorial notebooks.

Download from GitHub
````````````````````

1. Open the `SpinForge repository <https://github.com/EsatLab/SpinForge>`_
   and select **Code → Download ZIP**.
2. Extract the archive. Open a terminal in the folder that contains ``pyproject.toml``.
3. Run the following command to install SpinForge and its dependencies.

   .. code-block:: bash

      python -m pip install .

Install with Git
````````````````

If you plan to modify SpinForge, clone the repository and install it in
editable mode. Changes to the Python source will take effect the next time
you start Python or restart your notebook kernel.

.. code-block:: bash

   git clone https://github.com/EsatLab/SpinForge.git
   cd SpinForge
   python -m pip install -e .

Check your installation
```````````````````````

Run this code in Python or in a notebook cell. It should print the installed
SpinForge version.

.. code-block:: python

   import spinforge as sf

   print(sf.__version__)

All four tutorials use Matplotlib, which SpinForge installs automatically.
For interactive plots with Plotly, replace ``.`` in either installation
command with ``".[plotly]"``.

Run your first notebook
-----------------------

Start with :doc:`learn/01_single_spin`. Open ``examples/01_single_spin.ipynb`` in Jupyter or VS Code.
Select the Python environment where you installed SpinForge as the notebook
kernel and run the cells in order. Try changing the magnetic field and
rerun the cells to see how the energy levels shift.

Continue with :doc:`learn/02_sweep` to follow level crossings
and :doc:`learn/03_tunneling` to simulate a spectrum. In :doc:`learn/04_coupled_spins`,
compare spectra above two interacting atoms.

You can also browse all four :doc:`tutorials` and their plots online.

See :doc:`concept` for a walkthrough of how to build a model and calculate a spectrum.
