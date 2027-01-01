"""Labelled local, product and eigenstate bases."""

from dataclasses import dataclass
from typing import Any

__all__ = ["Basis", "LocalBasis", "ProductBasis", "EigenBasis"]


@dataclass(frozen=True)
class Basis:
    """Label the ordered basis vectors of a finite Hilbert space.

    Parameters
    ----------
    labels : tuple
        One label per basis vector in matrix order.
    name : str, optional
        Display name for this basis.
    """

    labels: tuple[Any, ...]
    name: str = "basis"

    @property
    def dim(self) -> int:
        """Count the basis vectors.

        Returns
        -------
        int
            Hilbert-space dimension.
        """
        return len(self.labels)

    def label(self, index: int):
        """Retrieve the label of a basis vector.

        Parameters
        ----------
        index : int
            Zero-based basis index.

        Returns
        -------
        object
            Projection label or tuple of site labels.
        """
        return self.labels[index]

    def format_index(self, index: int) -> str:
        """Format a basis state in ket notation.

        Parameters
        ----------
        index : int
            Zero-based basis index.

        Returns
        -------
        str
            Ket label with the site names and projections where available.
        """
        return self.format_label(self.labels[index])

    def format_label(self, label) -> str:
        """Format a basis state in ket notation.

        Parameters
        ----------
        label : object
            Projection or compound basis label.

        Returns
        -------
        str
            Ket label with the site names and projections where available.
        """
        if isinstance(label, tuple):
            parts = []
            for item in label:
                if isinstance(item, tuple) and len(item) == 2:
                    name, value = item
                    parts.append(f"{name}:{self._format_value(value)}")
                else:
                    parts.append(str(item))
            return "|" + ", ".join(parts) + "⟩"

        return f"|{self._format_value(label)}⟩"

    @staticmethod
    def _format_value(value) -> str:
        """Format one basis entry."""
        if isinstance(value, float):
            return f"{value:g}"
        return str(value)


@dataclass(frozen=True)
class LocalBasis(Basis):
    """Label the ordered basis vectors of a finite Hilbert space.

    Parameters
    ----------
    object_name : str, optional
        Site that carries this local basis.
    """

    object_name: str = ""


@dataclass(frozen=True)
class ProductBasis(Basis):
    """Label the ordered basis vectors of a finite Hilbert space.

    Parameters
    ----------
    object_names : tuple of str, optional
        Site names in tensor-product order. The last site varies fastest.
    """

    object_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class EigenBasis(Basis):
    """Label the ordered basis vectors of a finite Hilbert space.

    Parameters
    ----------
    source : str, optional
        Identifier for the Hamiltonian solution that defines the
        eigenvectors.
    """

    source: str = "Hamiltonian"
