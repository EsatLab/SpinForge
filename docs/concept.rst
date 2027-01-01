Concept
=======

SpinForge follows the mathematical language of quantum mechanics. You define
a quantum system, construct its Hamiltonian using physical interactions or
quantum mechanical operators, and calculate the quantities of interest.
Whether you investigate a single magnetic atom or a system of interacting
spins, the workflow remains the same.

Suppose you place an STM tip above one of two Fe atoms on a surface.
Which excitations of the pair can you detect through that atom?

In SpinForge, you describe the pair with a ``QuantumSystem`` and the
measurement with a ``TunnelJunction``. You can move the tip from one atom
to the other or change the tunneling conductance while keeping the same
spin Hamiltonian. Run the snippets below in order to try it yourself.

.. raw:: html

   <ol class="workflow" aria-label="Modeling workflow">
     <li><a href="#sites">Define the spins</a></li>
     <li><a href="#hamiltonian">Build the Hamiltonian</a></li>
     <li><a href="#observables">Find the eigenstates</a></li>
     <li><a href="#junction">Calculate a spectrum</a></li>
   </ol>

.. _sites:

Quantum systems and sites
-------------------------

Create a system and add two sites, each with spin 2. Use ``S`` for
electronic spin, ``L`` for orbital angular momentum and ``I`` for nuclear
spin. Specify only the degrees of freedom you want to include.

.. code-block:: python

   import numpy as np
   import spinforge as sf

   system = sf.QuantumSystem()
   fe1 = system.add("Fe1", S=2, g=2)
   fe2 = system.add("Fe2", S=2, g=2)

Each call to ``add()`` returns the site you just added. When you change
a property of ``fe1``, you change it in ``system``. SpinForge combines
the five spin projections of each atom into a basis of 25 states.

Operators and states
--------------------

Use ``fe1.local.S.z`` to inspect the spin operator of the isolated atom.
Use ``fe1.S.z`` when you work with the pair. It acts on the first spin
and leaves the second unchanged. SpinForge supplies the identity on the
other site automatically.

.. code-block:: python

   print(fe1.local.S.z.matrix.shape)  # (5, 5)
   print(fe1.S.z.matrix.shape)        # (25, 25)

Read the expressions below from left to right to translate an equation
into Python. The last two rows use eigenstates, which become available
after diagonalization.

.. list-table::
   :header-rows: 1

   * - On paper
     - In SpinForge
   * - :math:`S_{1z}`
     - ``fe1.S.z``
   * - :math:`S_{1+}`
     - ``fe1.S.p``
   * - :math:`S_{1z}^2`
     - ``fe1.S.z**2``
   * - :math:`\mathbf S_1\cdot\mathbf S_2`
     - ``fe1.S.dot(fe2.S)``
   * - :math:`|i\rangle`
     - ``system.state(i)``
   * - :math:`\langle f|`
     - ``system.state(f).bra()``

Parameters and units
--------------------

Give the exchange coupling J and the axial anisotropy D a name, a value
and a unit. A ``Parameter`` lets you change a quantity later without
rebuilding the model. For example, assign the same D to both atoms to
vary their anisotropy together.

.. code-block:: python

   J = sf.Parameter("J", -2.0, "meV")
   D = sf.Parameter("D", -1.5, "meV")

SpinForge uses eV internally. Use ``J.as_unit("eV")`` to obtain a numerical
value in eV while keeping J in meV. When you use a bare number, check the
unit of the corresponding argument in the :doc:`API reference <api>`.

.. _hamiltonian:

Constructing the Hamiltonian
-----------------------------

For this pair, include the axial anisotropy of each atom and the exchange
interaction between them.

.. math::

   H = D(S_{1z}^2+S_{2z}^2) + J\,\mathbf S_1\cdot\mathbf S_2 .

**Use the built-in interactions.** Assign the anisotropy to each site and
define the exchange coupling on the pair.

.. code-block:: python

   fe1.anisotropy = sf.Anisotropy(D=D)
   fe2.anisotropy = sf.Anisotropy(D=D)
   system.exchange(fe1, fe2, J)

**Write the operator yourself.** You can also translate the same equation
directly into Python. Assigning ``system.H`` replaces the entire generated
Hamiltonian. Use ``system.add_term()`` instead if you only want to add an
extra interaction.

.. code-block:: python

   system.H = (
       D.as_unit("eV") * (fe1.S.z**2 + fe2.S.z**2)
       + J.as_unit("eV") * fe1.S.dot(fe2.S)
   )
   system.diagonalize()
   explicit_levels = system.energies("meV")
   system.H = None  # Return to the built-in interactions

The explicit expression uses the numerical values of D and J at the time
you write it. Returning to the built-in interactions lets you vary the
parameters in the following calculations.

.. _observables:

Diagonalization and observables
--------------------------------

Call ``diagonalize()`` to assemble the Hamiltonian from the current site
properties and interactions. SpinForge stores the eigenenergies and kets
on the system. Check that the two ways of writing H give the same energies.

.. code-block:: python

   system.diagonalize()
   levels = system.energies("meV")
   print(np.allclose(levels, explicit_levels))  # True

Apply a field along z to lift the ground-state degeneracy. Diagonalize
again and inspect the lowest state, labeled 0. Compare the spin projection
of the first atom with the magnetic moment of the pair.

.. code-block:: python

   system.field = (0, 0, 1.0)  # T
   system.diagonalize()
   ground = system.state(0)
   print(ground.bra() @ fe1.S.z @ ground)  # ⟨0|S₁z|0⟩
   print(system.expectation(fe1.S.z, state=0))  # Same quantity
   print(system.magnetic_moment(state=0))  # in Bohr magnetons

To find excitations accessible through the first atom, use its spin
operator between eigenstates of the pair. Each row gives the final state,
the excitation energy in meV and the summed squared matrix elements of
the three spin components.

.. code-block:: python

   for t in system.transitions(fe1.S, i=0, unit="meV", threshold=1e-8):
       print(t["f"], t["energy"], t["total"])

Exploring parameter dependence
-------------------------------

How does the ground state change as you vary the exchange coupling?
Sweep J from −5 to +5 meV and calculate the spin correlation at each
point. SpinForge restores the original value of J after the sweep.

.. code-block:: python

   values = np.linspace(-5, 5, 101)
   sweep = system.sweep(J, values)
   correlation = sweep.correlation(fe1, fe2, state=0)

.. _junction:

Connecting a tunnel junction
-----------------------------

Place the tip over Fe1 with ``probe=fe1``. The tip probes one atom,
but both atoms contribute to the eigenstates of the pair. Set the
temperature in kelvin and the conductances in siemens.

.. code-block:: python

   junction = sf.TunnelJunction(
       system, probe=fe1, G_st=10e-9, G_ss=40e-9, temperature=1.5
   )
   bias = np.linspace(-10, 10, 401)
   result = junction.spectrum(
       bias, unit="mV", populations="steady_state", store_rates=True
   )

At each bias, SpinForge calculates the transition rates and balances
excitation and relaxation to obtain stationary populations. It uses
these populations to calculate the current and differentiates the
current numerically to obtain :math:`dI/dV`.

Working with results
--------------------

Read the current, differential conductance and populations directly
as arrays. Use the rates to calculate state lifetimes or investigate
switching between two magnetic states.

.. code-block:: python

   current_pA = result.current * 1e12
   conductance_nS = result.dIdV * 1e9
   populations = result.populations
   zero = np.argmin(np.abs(bias))
   lifetimes = sf.dynamics.state_lifetimes(result.rates()[zero])

Here ``zero`` selects the point closest to zero bias. Plot the spectrum
with Matplotlib, or pass ``backend="plotly"`` to ``sf.plotting.lines``
for an interactive figure.

.. code-block:: python

   import matplotlib.pyplot as plt

   sf.plotting.lines(bias, conductance_nS,
                     xlabel="Sample bias (mV)", ylabel="dI/dV (nS)")
   plt.show()

Look for the conductance steps near ±4.62 mV. They match the first
transition with appreciable spin weight on Fe1, from state 0 to state 2.
The other transition from the ground state, at 12.62 meV, lies outside
this bias range. Extend the range to ±15 mV to include it.

Explore the :doc:`tutorials` for complete notebooks or open the
:doc:`api` for additional operators, observables and plotting options.
