"""Immutable records for parameter sweeps and the current Hamiltonian."""

from dataclasses import dataclass
import numpy as np
from .observables import Observables

__all__ = ["Solution"]


@dataclass(frozen=True)
class Solution(Observables):
    """Record a single diagonalization at fixed parameters.

    Parameters
    ----------
    values : ndarray
        Ordered eigenenergies in eV.
    vectors : ndarray
        Eigenvectors as columns in the product basis.
    basis : Basis
        Ordered basis for the matrix or state coefficients.
    magnetic_terms : tuple
        Site names, angular momenta and signed Zeeman tensors in eV/T.
    """

    values: np.ndarray
    vectors: np.ndarray
    basis: object
    magnetic_terms: tuple

    def _solution(self):
        """Return this recorded point directly."""
        return self
