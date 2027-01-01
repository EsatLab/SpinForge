Build and publish the SpinForge documentation
=============================================

Local preview
-------------

Open a terminal in the folder containing ``pyproject.toml``. Use a Python
3.12 environment to match GitHub Actions. Run the first command once per
environment and repeat the second whenever you change the documentation.

.. code-block:: bash

   python -m pip install -e ".[docs]"
   python -m sphinx -b html docs docs/_build/html

Sphinx reads the guides from ``docs/`` and the API reference from the
docstrings in ``src/spinforge/``. It also calculates the interactive
field sweep and runs each tutorial in ``examples/`` in a fresh Python kernel.
The executed downloads and plots go into ``docs/learn/``. The original
notebooks stay unchanged. Save their outputs separately if you want to
update the notebook previews on GitHub.

Open ``docs/_build/html/index.html`` or start a local server.

.. code-block:: bash

   python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html

Visit http://127.0.0.1:8000/ and press Ctrl+C in the terminal to stop the server.

GitHub Pages
------------

1. Place the contents of the SpinForge folder at the repository root,
   including ``.github/workflows/docs.yml`` and ``.gitignore``.
2. Select **Settings → Pages → Build and deployment → Source → GitHub Actions**.
3. Push to ``main``. In **Actions → SpinForge documentation**, open the run
   and download ``spinforge-website`` to review the generated site.
4. To publish, choose **Run workflow**, select ``main``, check
   **Publish to GitHub Pages** and start the workflow.

Pushes to ``main`` and pull requests build the site for review. Only a
manual run on ``main`` with publishing enabled updates the public website.
Keep generated files out of commits. The root ``.gitignore`` covers them.
