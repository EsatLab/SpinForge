SpinForge
=========

.. raw:: html

   <div class="welcome">
     <img src="_static/spinforge.webp" width="118" height="118" alt="">
     <div><h2>Build spin Hamiltonians the way you write them.</h2>
     <p>Model individual atoms and coupled spin systems on surfaces. Explore spin excitations, follow transitions between quantum states and simulate tunneling spectra.</p>
     <p><small>Developed by the <a href="http://www.esat-lab.com/">Esat Lab</a> at the Peter Grünberg Institute for Quantum Nanoscience (PGI-3), Forschungszentrum Jülich.</small></p></div>
   </div>
   <div class="experiment">
     <h2>A spin-½ system in a magnetic field</h2>
     <p>Imagine an atom with spin ½ beneath the tip of a scanning tunneling microscope (STM). How does its differential conductance spectrum evolve as you increase the magnetic field?</p>
     <p><strong>Curious? Try it out!</strong></p>
     <div class="field-control"><label for="field">Magnetic field</label>
       <input id="field" type="range" min="0" max="8" value="4" step="0.25">
       <output for="field" id="reading">4.00 T</output></div>
     <div class="figures">
       <div><h3>Energy levels</h3><div id="levels"></div></div>
       <div><h3>Tunneling spectrum</h3><div id="spectrum"></div></div>
     </div>
     <p id="caption" aria-live="polite"></p>
     <p class="conditions">Spin ½ &nbsp; · &nbsp; g = 2 &nbsp; · &nbsp; 350 mK &nbsp; · &nbsp; Unpolarized tip &nbsp; · &nbsp; Thermal populations</p>
   </div>

.. raw:: html
   :file: _static/field.html

What can you model?
-------------------

SpinForge provides an intuitive Python framework for modeling quantum spin
systems on surfaces. It connects the quantum mechanical description of
individual atoms, molecules and interacting spins to experimentally
accessible quantities in scanning probe microscopy and spectroscopy.

Start with a single spin or construct a system of interacting spins.
Define the Hamiltonian using magnetic fields, magnetic anisotropy and
spin–spin interactions, or write your own Hamiltonian directly using
quantum mechanical operators.

Calculate eigenenergies and eigenstates, explore observables such as
magnetization and spin correlations, and investigate how tunneling electrons
drive transitions between spin states. Simulate tunneling currents and
differential conductance spectra, determine state populations and transition
rates, and study magnetization dynamics.

.. raw:: html

   <div class="tiles">
     <a href="start.html">Get started →<span>Install SpinForge and run your first calculation.</span></a>
     <a href="tutorials.html">Explore the tutorials →<span>Learn how to model spin systems, explore their properties and simulate tunneling spectra.</span></a>
     <a href="concept.html">Concept →<span>Discover how SpinForge translates the mathematical language of quantum mechanics into Python.</span></a>
   </div>

See the :doc:`api` for individual functions, their arguments and units.

Method references
-----------------

* J. Fernández-Rossier, `Theory of Single-Spin Inelastic Tunneling Spectroscopy
  <https://doi.org/10.1103/PhysRevLett.102.256802>`_, Physical Review Letters **102**, 256802 (2009).
* S. Loth et al., `Controlling the state of quantum spins with electric currents
  <https://doi.org/10.1038/nphys1616>`_, Nature Physics **6**, 340–344 (2010).
* F. Delgado and J. Fernández-Rossier, `Spin dynamics of current-driven single
  magnetic adatoms and molecules <https://doi.org/10.1103/PhysRevB.82.134414>`_,
  Physical Review B **82**, 134414 (2010).
* M. Ternes, `Spin excitations and correlations in scanning tunneling spectroscopy
  <https://doi.org/10.1088/1367-2630/17/6/063016>`_, New Journal of Physics **17**, 063016 (2015).

How to cite SpinForge
---------------------

If you use SpinForge in your scientific work, please cite the software
together with the relevant method references listed above.

**Suggested citation**

.. code-block:: bibtex

   @software{SpinForge,
     title  = {{SpinForge}: A Python framework for modeling
               quantum spin systems on surfaces},
     author = {Esat, Taner},
     year   = {2027},
     url    = {https://github.com/EsatLab/SpinForge}
   }

Support and contributions
-------------------------

Questions, suggestions and contributions are welcome. If you encounter a bug
or would like to propose a new feature or physical model, please
`open an issue <https://github.com/EsatLab/SpinForge/issues>`_ or contact Taner Esat
at **t.esat [at] fz-juelich.de**.

When reporting a problem, please include your SpinForge version and a short
example that reproduces the issue.

License
-------

SpinForge is licensed under the GNU General Public License v3.0
(GPL-3.0-only). :download:`Read the full license <../LICENSE>` or
visit the `GitHub repository <https://github.com/EsatLab/SpinForge>`_.

.. toctree::
   :hidden:
   :maxdepth: 2

   start
   concept
   tutorials
   api
