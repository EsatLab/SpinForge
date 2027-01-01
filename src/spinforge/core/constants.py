"""Use physical constants in the internal energy and field conventions.

Attributes
----------
MU_B : float
    Bohr magneton in eV/T.
MU_N : float
    Nuclear magneton in eV/T.
K_B : float
    Boltzmann constant in eV/K.
E_CHARGE : float
    Positive elementary charge in C, also the conversion factor from eV to J.
H : float
    Planck constant in eV s.
HBAR : float
    Reduced Planck constant in eV s.
G0 : float
    Conductance quantum 2e²/h in S.
MU_0_OVER_4PI : float
    Vacuum permeability divided by 4π in T m/A for the dipolar interaction.
"""

import math

__all__ = ["MU_B", "MU_N", "K_B", "E_CHARGE", "H", "HBAR", "G0", "MU_0_OVER_4PI"]

MU_B = 5.7883818060e-5  # eV/T
MU_N = 3.1524512550e-8  # eV/T
K_B = 8.617333262e-5  # eV/K
E_CHARGE = 1.602176634e-19  # C and J/eV
H = 6.62607015e-34 / E_CHARGE  # Planck constant, eV s
HBAR = H / (2 * math.pi)
G0 = 2 * E_CHARGE / H  # 2e^2/h in siemens; H is expressed in eV s
MU_0_OVER_4PI = 1e-7  # SI dipolar prefactor used in SpinForgeQ
