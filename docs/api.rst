API reference
=============

Import SpinForge as ``sf``. Start with ``sf.QuantumSystem``, add sites with
``system.add()`` and connect the system to ``sf.TunnelJunction`` for spectra.
The system reference includes inherited observables. The methods on
``sf.SweepResult`` evaluate them across a sweep.

.. toctree::
   :maxdepth: 1

   reference/system
   reference/site
   reference/anisotropy
   reference/stevens
   reference/operators
   reference/basis
   reference/spaces
   reference/solution
   reference/sweep
   reference/junction
   reference/dynamics
   reference/plotting
   reference/helpers
   reference/units
   reference/constants

.. public-api:: spinforge
   :exports-only:

.. public-api:: spinforge.core
   :exports-only:
