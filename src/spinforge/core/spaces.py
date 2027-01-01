"""Local Hilbert spaces and construction of angular-momentum operators."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .basis import Basis
from .operators import Operator

__all__ = [
    "HilbertSpace",
    "angular_momentum_matrices",
    "Spin",
    "Orbital",
    "TotalAngularMomentum",
    "SpinOrbital",
    "SpinNuclear",
    "SpinOrbitalNuclear",
    "PauliMatrices",
]


class HilbertSpace:
    """Define a finite local Hilbert space.
    """

    @property
    def dim(self):
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        raise NotImplementedError

    @property
    def basis(self):
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Projection labels in descending order within each factor. The last
            factor varies fastest.
        """
        raise NotImplementedError

    def operator(self, name: str):
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Operator name recognized by this space.

        Returns
        -------
        Operator
            Matrix in the local basis in units of ħ.
        """
        raise NotImplementedError


def angular_momentum_matrices(j: float):
    """Construct angular momentum matrices in descending order of m.

    Parameters
    ----------
    j : float
        Nonnegative integer or half-integer angular momentum.

    Returns
    -------
    tuple
        Five square matrices Jx, Jy, Jz, J₊ and J₋ in units of ħ, followed
        by the vector of projections m from j to −j.
    """
    if not np.isfinite(j) or j < 0 or not float(2 * j).is_integer():
        raise ValueError(f"Invalid angular momentum quantum number: {j}")
    # In descending m order, J+ moves column k to row k-1.
    m_vals = j - np.arange(int(2 * j + 1))
    Jz = np.diag(m_vals)
    m = m_vals[1:]
    raising_amplitude = np.sqrt(j * (j + 1) - m * (m + 1))
    Jp = np.diag(raising_amplitude, k=1).astype(complex)

    Jm = Jp.conj().T
    Jx = 0.5 * (Jp + Jm)
    Jy = -0.5j * (Jp - Jm)
    return Jx, Jy, Jz, Jp, Jm, m_vals


def _dim(j: float) -> int:
    """Return the Hilbert-space dimension for angular momentum j."""
    return int(round(2 * j + 1))


def _am_ops(j: float, prefix: str):
    """Return angular-momentum matrices with a name prefix."""
    mats = angular_momentum_matrices(j)[:5]
    return {f"{prefix}{c}": m for c, m in zip(("x", "y", "z", "p", "m"), mats)}


def _kron_many(*matrices):
    """Return the Kronecker product of all matrices."""
    out = matrices[0]
    for matrix in matrices[1:]:
        out = np.kron(out, matrix)
    return out


def _sum_ops(ops: dict[str, np.ndarray], target: str, parts: tuple[str, ...]):
    """Add derived operators from existing operator families."""
    for c in ("x", "y", "z", "p", "m"):
        ops[f"{target}{c}"] = sum(ops[f"{part}{c}"] for part in parts)


# ============================================================
# Spin
# ============================================================


@dataclass(frozen=True)
class Spin(HilbertSpace):
    """Represent a single electronic spin.

    Parameters
    ----------
    S : float
        Electronic spin quantum number, integer or half-integer.
    basis_name : str, optional
        Display name for the projection basis. Changing this label leaves
        the quantization axis along z.
    """

    S: float
    basis_name: str = "Sz"

    @property
    def dim(self):
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        return _dim(self.S)

    @property
    def basis(self):
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Projection labels in descending order within each factor. The last
            factor varies fastest.
        """
        *_, m_vals = angular_momentum_matrices(self.S)
        return Basis(tuple(m_vals), name=f"Spin(S={self.S}) {self.basis_name}")

    def operator(self, name: str):
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Combine a prefix from S with x, y, z, p (raising) or m (lowering).

        Returns
        -------
        Operator
            Matrix in the local basis in units of ħ.
        """
        operators = _am_ops(self.S, "S")
        if name not in operators:
            raise ValueError(f"Unknown spin operator {name!r}.")
        return Operator(operators[name], self.basis, name=name)


# ============================================================
# Orbital
# ============================================================


@dataclass(frozen=True)
class Orbital(HilbertSpace):
    """Represent one orbital angular momentum.

    Parameters
    ----------
    L : float
        Orbital angular momentum quantum number.
    basis_name : str, optional
        Display name for the projection basis. Changing this label leaves
        the quantization axis along z.
    """

    L: float
    basis_name: str = "Lz"

    @property
    def dim(self):
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        return _dim(self.L)

    @property
    def basis(self):
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Projection labels in descending order within each factor. The last
            factor varies fastest.
        """
        *_, m_vals = angular_momentum_matrices(self.L)
        return Basis(tuple(m_vals), name=f"Orbital(L={self.L}) {self.basis_name}")

    def operator(self, name: str):
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Combine a prefix from L with x, y, z, p (raising) or m (lowering).

        Returns
        -------
        Operator
            Matrix in the local basis in units of ħ.
        """
        operators = _am_ops(self.L, "L")
        if name not in operators:
            raise ValueError(f"Unknown orbital operator {name!r}.")
        return Operator(operators[name], self.basis, name=name)


# ============================================================
# Total angular momentum
# ============================================================


@dataclass(frozen=True)
class TotalAngularMomentum(HilbertSpace):
    """Represent a fixed total angular momentum multiplet.

    Parameters
    ----------
    J : float
        Total electronic angular momentum quantum number.
    basis_name : str, optional
        Display name for the projection basis. Changing this label leaves
        the quantization axis along z.
    """

    J: float
    basis_name: str = "Jz"

    @property
    def dim(self):
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        return _dim(self.J)

    @property
    def basis(self):
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Projection labels in descending order within each factor. The last
            factor varies fastest.
        """
        *_, m_vals = angular_momentum_matrices(self.J)
        return Basis(tuple(m_vals), name=f"J={self.J} {self.basis_name}")

    def operator(self, name: str):
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Combine a prefix from J with x, y, z, p (raising) or m (lowering).

        Returns
        -------
        Operator
            Matrix in the local basis in units of ħ.
        """
        operators = _am_ops(self.J, "J")
        if name not in operators:
            raise ValueError(f"Unknown total-angular-momentum operator {name!r}.")
        return Operator(operators[name], self.basis, name=name)


# ============================================================
# Mixed angular-momentum spaces
# ============================================================


@dataclass(frozen=True)
class SpinOrbital(HilbertSpace):
    """Combine orbital and spin angular momenta with J = L + S.

    Parameters
    ----------
    orbital : float
        Orbital angular momentum quantum number.
    spin : float
        Electronic spin quantum number, integer or half-integer.
    basis_name : str, optional
        Display name for the projection basis. Changing this label leaves
        the quantization axis along z.
    """

    orbital: float
    spin: float
    basis_name: str = "Lz,Sz"

    @property
    def L(self):
        """Read the orbital angular momentum quantum number.

        Returns
        -------
        float
            Orbital angular momentum quantum number.
        """
        return self.orbital

    @property
    def S(self):
        """Read the electronic spin quantum number, integer or half-integer.

        Returns
        -------
        float
            Electronic spin quantum number, integer or half-integer.
        """
        return self.spin

    @property
    def dim(self):
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        return _dim(self.L) * _dim(self.S)

    @property
    def basis(self):
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Projection labels in descending order within each factor. The last
            factor varies fastest.
        """
        *_, mL = angular_momentum_matrices(self.L)
        *_, mS = angular_momentum_matrices(self.S)
        labels = tuple((l, s) for l in mL for s in mS)
        return Basis(
            labels, name=f"SpinOrbital(L={self.L}, S={self.S}) {self.basis_name}"
        )

    def operator(self, name: str):
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Combine a prefix from L, S, J with x, y, z, p (raising) or m
            (lowering).

        Returns
        -------
        Operator
            Matrix in the local basis in units of ħ.
        """
        IL, IS = np.eye(_dim(self.L)), np.eye(_dim(self.S))
        ops = {k: np.kron(v, IS) for k, v in _am_ops(self.L, "L").items()}
        ops |= {k: np.kron(IL, v) for k, v in _am_ops(self.S, "S").items()}
        _sum_ops(ops, "J", ("L", "S"))
        if name not in ops:
            raise ValueError(f"Unknown spin-orbital operator {name!r}.")
        return Operator(ops[name], self.basis, name=name)


@dataclass(frozen=True)
class SpinNuclear(HilbertSpace):
    """Combine electronic and nuclear spins with F = S + I.

    Parameters
    ----------
    spin : float
        Electronic spin quantum number, integer or half-integer.
    nuclear_spin : float
        Nuclear spin quantum number.
    basis_name : str, optional
        Display name for the projection basis. Changing this label leaves
        the quantization axis along z.
    """

    spin: float
    nuclear_spin: float
    basis_name: str = "Sz,Iz"

    @property
    def S(self):
        """Read the electronic spin quantum number, integer or half-integer.

        Returns
        -------
        float
            Electronic spin quantum number, integer or half-integer.
        """
        return self.spin

    @property
    def I(self):
        """Read the nuclear spin quantum number.

        Returns
        -------
        float
            Nuclear spin quantum number.
        """
        return self.nuclear_spin

    @property
    def dim(self):
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        return _dim(self.S) * _dim(self.I)

    @property
    def basis(self):
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Projection labels in descending order within each factor. The last
            factor varies fastest.
        """
        *_, mS = angular_momentum_matrices(self.S)
        *_, mI = angular_momentum_matrices(self.I)
        labels = tuple((s, i) for s in mS for i in mI)
        return Basis(
            labels, name=f"SpinNuclear(S={self.S}, I={self.I}) {self.basis_name}"
        )

    def operator(self, name: str):
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Combine a prefix from S, I, F with x, y, z, p (raising) or m
            (lowering).

        Returns
        -------
        Operator
            Matrix in the local basis in units of ħ.
        """
        IS, II = np.eye(_dim(self.S)), np.eye(_dim(self.I))
        ops = {k: np.kron(v, II) for k, v in _am_ops(self.S, "S").items()}
        ops |= {k: np.kron(IS, v) for k, v in _am_ops(self.I, "I").items()}
        _sum_ops(ops, "F", ("S", "I"))
        if name not in ops:
            raise ValueError(f"Unknown spin-nuclear operator {name!r}.")
        return Operator(ops[name], self.basis, name=name)


@dataclass(frozen=True)
class SpinOrbitalNuclear(HilbertSpace):
    """Combine orbital, electronic and nuclear projections with J = L + S and F = J + I.

    Parameters
    ----------
    orbital : float
        Orbital angular momentum quantum number.
    spin : float
        Electronic spin quantum number, integer or half-integer.
    nuclear_spin : float
        Nuclear spin quantum number.
    basis_name : str, optional
        Display name for the projection basis. Changing this label leaves
        the quantization axis along z.
    """

    orbital: float
    spin: float
    nuclear_spin: float
    basis_name: str = "Lz,Sz,Iz"

    @property
    def L(self):
        """Read the orbital angular momentum quantum number.

        Returns
        -------
        float
            Orbital angular momentum quantum number.
        """
        return self.orbital

    @property
    def S(self):
        """Read the electronic spin quantum number, integer or half-integer.

        Returns
        -------
        float
            Electronic spin quantum number, integer or half-integer.
        """
        return self.spin

    @property
    def I(self):
        """Read the nuclear spin quantum number.

        Returns
        -------
        float
            Nuclear spin quantum number.
        """
        return self.nuclear_spin

    @property
    def dim(self):
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        return _dim(self.L) * _dim(self.S) * _dim(self.I)

    @property
    def basis(self):
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Projection labels in descending order within each factor. The last
            factor varies fastest.
        """
        *_, mL = angular_momentum_matrices(self.L)
        *_, mS = angular_momentum_matrices(self.S)
        *_, mI = angular_momentum_matrices(self.I)
        labels = tuple((l, s, i) for l in mL for s in mS for i in mI)
        return Basis(
            labels,
            name=f"SpinOrbitalNuclear(L={self.L}, S={self.S}, I={self.I}) {self.basis_name}",
        )

    def operator(self, name: str):
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Combine a prefix from L, S, I, J, F with x, y, z, p (raising) or m
            (lowering).

        Returns
        -------
        Operator
            Matrix in the local basis in units of ħ.
        """
        IL, IS, II = np.eye(_dim(self.L)), np.eye(_dim(self.S)), np.eye(_dim(self.I))
        ops = {k: _kron_many(v, IS, II) for k, v in _am_ops(self.L, "L").items()}
        ops |= {k: _kron_many(IL, v, II) for k, v in _am_ops(self.S, "S").items()}
        ops |= {k: _kron_many(IL, IS, v) for k, v in _am_ops(self.I, "I").items()}
        _sum_ops(ops, "J", ("L", "S"))
        _sum_ops(ops, "F", ("J", "I"))
        if name not in ops:
            raise ValueError(f"Unknown spin-orbital-nuclear operator {name!r}.")
        return Operator(ops[name], self.basis, name=name)


# ============================================================
# Pauli matrices
# ============================================================


@dataclass(frozen=True)
class PauliMatrices(HilbertSpace):
    """Represent Pauli matrices for a two-component electron spinor.

    Parameters
    ----------
    labels : tuple, optional
        Two basis labels in spin-up, spin-down order.
    name : str, optional
        Name of the spinor basis.
    """

    labels: tuple = ("↑", "↓")
    name: str = "Pauli matrices"

    @property
    def dim(self) -> int:
        """Count the local basis states.

        Returns
        -------
        int
            Dimension of this Hilbert space.
        """
        return 2

    @property
    def basis(self) -> Basis:
        """Read the ordered local basis.

        Returns
        -------
        Basis
            Ordered pair of spinor labels.
        """
        return Basis(self.labels, name=self.name)

    def operator(self, name: str) -> Operator:
        """Construct a local operator by name.

        Parameters
        ----------
        name : str
            Use x, y, z for Pauli matrices, + or − (ASCII minus) for ladder
            matrices, or id for the identity.

        Returns
        -------
        Operator
            Dimensionless Pauli, ladder or identity matrix. The Cartesian spin
            matrices are half the Pauli matrices.
        """
        sx = np.array([[0, 1], [1, 0]], dtype=complex)
        sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sz = np.array([[1, 0], [0, -1]], dtype=complex)
        sp = np.array([[0, 1], [0, 0]], dtype=complex)
        sm = sp.conj().T
        I = np.eye(2, dtype=complex)

        aliases = {
            "x": "sx",
            "y": "sy",
            "z": "sz",
            "+": "sp",
            "-": "sm",
            "id": "I",
            "identity": "I",
        }

        name = aliases.get(name, name)

        operators = {
            "sx": sx,
            "sy": sy,
            "sz": sz,
            "sp": sp,
            "sm": sm,
            "I": I,
        }

        if name not in operators:
            valid = ", ".join(sorted(operators | aliases))
            raise ValueError(
                f"Unknown PauliMatrices operator {name!r}. "
                f"Valid operators are: {valid}."
            )

        return Operator(operators[name], self.basis, name=name)
