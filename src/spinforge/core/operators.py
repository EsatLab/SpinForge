"""Basis-aware operators, angular-momentum vectors, bras, kets, and density matrices."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .basis import Basis, ProductBasis

__all__ = ["Operator", "Ket", "Bra", "DensityMatrix", "OperatorVector"]


# ============================================================
# Operator
# ============================================================


@dataclass(frozen=True)
class Operator:
    """Represent a linear operator in a specified basis.

    Parameters
    ----------
    matrix : array_like
        Square complex matrix with rows and columns in basis order.
    basis : Basis
        Ordered basis for the matrix or state coefficients.
    name : str, optional
        Label for this operator.

    Notes
    -----
    Use ``A @ B`` for composition, ``A @ ket`` for the action on a state and
    ``A.H`` for the adjoint.
    """

    matrix: np.ndarray
    basis: Basis
    name: str | None = None

    def __post_init__(self):
        """Validate and normalize dataclass fields after initialization."""
        matrix = np.ascontiguousarray(self.matrix, dtype=complex)
        object.__setattr__(
            self,
            "matrix",
            np.frombuffer(matrix.tobytes(), dtype=complex).reshape(matrix.shape),
        )
        if self.matrix.shape != (self.basis.dim, self.basis.dim):
            raise ValueError("Operator shape incompatible with basis.")

    @property
    def shape(self):
        """Read the matrix dimensions.

        Returns
        -------
        tuple of int
            Number of rows and columns.
        """
        return self.matrix.shape

    def partial_trace(self, keep):
        """Trace out the sites outside the chosen subsystem.

        Parameters
        ----------
        keep : str, QuantumObject or sequence
            Site names or handles to retain. The reduced basis follows the
            original site order.

        Returns
        -------
        DensityMatrix
            Reduced matrix in the retained product basis. The trace equals the
            trace of the input.

        Notes
        -----
        Use a projector or density matrix in the product basis. For each
        discarded site, sum over equal bra and ket indices.
        """
        return DensityMatrix(self.matrix, self.basis).partial_trace(keep)

    def plot(self, component="abs2", **options):
        """Plot matrix elements in the current basis.

        Parameters
        ----------
        component : {'abs2', 'real', 'imag'}, optional
            Show squared moduli, real parts or imaginary parts. Columns label
            initial states and rows label final states.
        **options : keyword arguments
            Pass labels, title, destination axes or figure, and style overrides
            to the plotting backend. See ``plotting.configure``.

        Returns
        -------
        matplotlib.axes.Axes or plotly.graph_objects.Figure
            Plot with the requested data. Call the backend’s display or export
            method to show or save it.
        """
        from .. import plotting

        if component == "abs2":
            values = np.abs(self.matrix) ** 2
        elif component == "real":
            values = self.matrix.real
        elif component == "imag":
            values = self.matrix.imag
        else:
            raise ValueError("Choose abs2, real, or imag")
        options.setdefault("xlabel", "Initial basis index")
        options.setdefault("ylabel", "Final basis index")
        options.setdefault(
            "colorbar_label",
            {
                "abs2": "Squared magnitude",
                "real": "Real part",
                "imag": "Imaginary part",
            }[component],
        )
        return plotting.matrix(values, **options)

    def dagger(self):
        """Take the Hermitian adjoint.

        Returns
        -------
        Operator
            Conjugate transpose in the same basis.
        """
        return Operator(self.matrix.conj().T, self.basis, name=f"{self.name or 'O'}†")

    @property
    def H(self):
        """Take the Hermitian adjoint.

        Returns
        -------
        Operator
            Conjugate transpose in the same basis.
        """
        return self.dagger()

    def named(self, name: str):
        """Assign a display label to a copy of the operator.

        Parameters
        ----------
        name : str
            New operator label.

        Returns
        -------
        Operator
            Relabeled operator with the same matrix and basis.
        """
        return Operator(self.matrix, self.basis, name=name)

    def copy(self):
        """Copy the operator.

        Returns
        -------
        Operator
            Independent copy with the same matrix, basis and label.
        """
        return Operator(self.matrix.copy(), self.basis, self.name)

    def trace(self):
        """Sum the diagonal matrix elements.

        Returns
        -------
        complex
            Trace in the current basis.
        """
        return np.trace(self.matrix)

    def is_hermitian(self, tol=1e-10):
        """Compare the operator with its Hermitian adjoint.

        Parameters
        ----------
        tol : float, optional
            Absolute tolerance in the units of the matrix elements.

        Returns
        -------
        bool
            True if all elements agree within the absolute tolerance and NumPy’s
            default relative tolerance.
        """
        return np.allclose(self.matrix, self.matrix.conj().T, atol=tol)

    def commutator(self, other: "Operator"):
        """Calculate the commutator [A, B].

        Parameters
        ----------
        other : Operator
            Second operator in the same basis.

        Returns
        -------
        Operator
            Ordered difference AB − BA with A equal to this operator.
        """
        return self @ other - other @ self

    def anticommutator(self, other: "Operator"):
        """Calculate the anticommutator of A and B.

        Parameters
        ----------
        other : Operator
            Second operator in the same basis.

        Returns
        -------
        Operator
            Ordered sum AB + BA with A equal to this operator.
        """
        return self @ other + other @ self

    def tensor(self, other: "Operator", basis: Basis | None = None):
        """Form the tensor product A ⊗ B.

        Parameters
        ----------
        other : Operator
            Second factor B.
        basis : Basis, optional
            Output basis. Omit to pair the labels of the two factors.

        Returns
        -------
        Operator
            Kronecker product with B acting on the faster-varying factor.
        """
        basis = basis or Basis(
            tuple((a, b) for a in self.basis.labels for b in other.basis.labels),
            name=f"{self.basis.name} ⊗ {other.basis.name}",
        )
        return Operator(np.kron(self.matrix, other.matrix), basis)

    def to_basis(self, new_basis: Basis, U: np.ndarray):
        """Transform the matrix into a new basis.

        Parameters
        ----------
        new_basis : Basis
            Basis in which to express the result.
        U : array_like
            Transformation matrix whose columns give the new basis vectors in
            the original basis.

        Returns
        -------
        Operator
            Transformed matrix U† A U.
        """
        U = np.asarray(U, dtype=complex)
        return Operator(U.conj().T @ self.matrix @ U, new_basis, self.name)

    def _check_basis(self, other):
        """Raise an error if two objects use different bases."""
        if self.basis != other.basis:
            raise ValueError("Basis mismatch.")

    def __matmul__(self, other):
        """Apply matrix multiplication using the @ operator."""
        if isinstance(other, Operator):
            self._check_basis(other)
            return Operator(self.matrix @ other.matrix, self.basis)

        if isinstance(other, Ket):
            if self.basis != other.basis:
                raise ValueError("Basis mismatch.")
            return Ket(self.matrix @ other.vector, self.basis)

        if isinstance(other, Bra):
            raise TypeError("Cannot apply an Operator from the left to a Bra.")

        return self.matrix @ other

    def __add__(self, other):
        """Add another object in the same basis."""
        self._check_basis(other)
        return Operator(self.matrix + other.matrix, self.basis)

    def __sub__(self, other):
        """Subtract another object in the same basis."""
        self._check_basis(other)
        return Operator(self.matrix - other.matrix, self.basis)

    def __neg__(self):
        """Return the additive inverse."""
        return Operator(-self.matrix, self.basis)

    def __mul__(self, scalar):
        """Multiply by a scalar."""
        if isinstance(scalar, Operator):
            raise TypeError("Use @ for operator multiplication.")
        return Operator(self.matrix * scalar, self.basis, self.name)

    def __rmul__(self, scalar):
        """Multiply by a scalar from the left."""
        return Operator(scalar * self.matrix, self.basis, self.name)

    def __pow__(self, n: int):
        """Return an integer operator power."""
        if not isinstance(n, int) or n < 0:
            raise ValueError("Operator powers require non-negative integers.")

        if n == 0:
            return Operator(np.eye(self.basis.dim, dtype=complex), self.basis, name="I")

        result = self.copy()
        for _ in range(n - 1):
            result = result @ self
        return result


# ============================================================
# Ket and Bra
# ============================================================


@dataclass
class Ket:
    """Represent a state vector as a ket.

    Parameters
    ----------
    vector : array_like
        Complex column amplitudes.
    basis : Basis
        Ordered basis for the matrix or state coefficients.
    index : int, optional
        Associated eigenstate index.
    energy : float, optional
        Eigenenergy in eV.
    label : str, optional
        Display label for the state.
    """

    vector: np.ndarray
    basis: Basis
    index: int | None = None
    energy: float | None = None
    label: str | None = None

    def __post_init__(self):
        """Validate and normalize dataclass fields after initialization."""
        self.vector = np.asarray(self.vector, dtype=complex).reshape(-1)
        if self.vector.size != self.basis.dim:
            raise ValueError("Ket length incompatible with basis.")

    def dagger(self):
        """Take the Hermitian adjoint of the state.

        Returns
        -------
        Bra
            Dual state with conjugated coefficients.
        """
        return Bra(self.vector.conj(), self.basis, self.index, self.energy, self.label)

    @property
    def H(self):
        """Take the Hermitian adjoint of the state.

        Returns
        -------
        Bra
            Dual state with conjugated coefficients.
        """
        return self.dagger()

    def ket(self):
        """Express this state as a ket.

        Returns
        -------
        Ket
            State in the same basis with the requested orientation.
        """
        return self

    def bra(self):
        """Express this state as a bra.

        Returns
        -------
        Bra
            State in the same basis with the requested orientation.
        """
        return self.dagger()

    def norm(self):
        """Calculate the magnitude of the ket.

        Returns
        -------
        float
            Euclidean norm √⟨ψ∣ψ⟩.
        """
        return float(np.sqrt(np.vdot(self.vector, self.vector).real))

    def normalized(self):
        """Normalize a nonzero state vector.

        Returns
        -------
        Ket
            Ket with unit norm and the original phase.
        """
        n = self.norm()
        if n == 0:
            raise ValueError("Cannot normalize zero Ket.")
        return Ket(self.vector / n, self.basis, self.index, self.energy, self.label)

    def expectation(self, operator: Operator):
        """Evaluate a pure-state expectation value.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.

        Returns
        -------
        complex
            Matrix element ⟨ψ∣O∣ψ⟩. Supply a normalized ket for a physical
            average.
        """
        return self.dagger() @ operator @ self

    def matrix_element(self, operator: Operator, other: "Ket"):
        """Evaluate an operator between two states.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.
        other : Ket
            Initial state φ in the same basis.

        Returns
        -------
        complex
            Amplitude ⟨ψ∣O∣φ⟩ with this state as the final state.
        """
        return self.dagger() @ operator @ other

    def projector(self):
        """Form the outer product of a ket and its adjoint.

        Returns
        -------
        Operator
            Matrix ∣ψ⟩⟨ψ∣. A normalized ket gives a rank-one projector.
        """
        return self @ self.dagger()

    def overlap(self, other: "Ket"):
        """Calculate the overlap of two states.

        Parameters
        ----------
        other : Ket
            State φ in the same basis.

        Returns
        -------
        complex
            Inner product ⟨ψ∣φ⟩.
        """
        return self.dagger() @ other

    def to_basis(self, new_basis: Basis, U: np.ndarray):
        """Express the ket in a new basis.

        Parameters
        ----------
        new_basis : Basis
            Basis in which to express the result.
        U : array_like
            Transformation matrix whose columns give the new basis vectors in
            the original basis.

        Returns
        -------
        Ket
            Transformed coefficients U† ψ with the original state metadata.
        """
        U = np.asarray(U, dtype=complex)
        return Ket(
            U.conj().T @ self.vector, new_basis, self.index, self.energy, self.label
        )

    def __matmul__(self, other):
        """Apply matrix multiplication using the @ operator."""
        if isinstance(other, Bra):
            if self.basis != other.basis:
                raise ValueError("Basis mismatch.")
            return Operator(np.outer(self.vector, other.vector), self.basis)

        if isinstance(other, Operator):
            raise TypeError(
                "Cannot apply an Operator on the right of a Ket. Use A @ ket."
            )

        raise TypeError("Ket can only be multiplied with a Bra using @.")

    def __add__(self, other):
        """Add another object in the same basis."""
        if self.basis != other.basis:
            raise ValueError("Basis mismatch.")
        return Ket(self.vector + other.vector, self.basis)

    def __sub__(self, other):
        """Subtract another object in the same basis."""
        if self.basis != other.basis:
            raise ValueError("Basis mismatch.")
        return Ket(self.vector - other.vector, self.basis)

    def __mul__(self, scalar):
        """Multiply by a scalar."""
        return Ket(
            self.vector * scalar, self.basis, self.index, self.energy, self.label
        )

    def __rmul__(self, scalar):
        """Multiply by a scalar from the left."""
        return Ket(
            scalar * self.vector, self.basis, self.index, self.energy, self.label
        )


@dataclass
class Bra:
    """Represent a state vector as a bra.

    Parameters
    ----------
    vector : array_like
        Complex row amplitudes, already conjugated relative to the ket.
    basis : Basis
        Ordered basis for the matrix or state coefficients.
    index : int, optional
        Associated eigenstate index.
    energy : float, optional
        Eigenenergy in eV.
    label : str, optional
        Display label for the state.
    """

    vector: np.ndarray
    basis: Basis
    index: int | None = None
    energy: float | None = None
    label: str | None = None

    def __post_init__(self):
        """Validate and normalize dataclass fields after initialization."""
        self.vector = np.asarray(self.vector, dtype=complex).reshape(-1)
        if self.vector.size != self.basis.dim:
            raise ValueError("Bra length incompatible with basis.")

    def dagger(self):
        """Take the Hermitian adjoint of the state.

        Returns
        -------
        Ket
            Dual state with conjugated coefficients.
        """
        return Ket(self.vector.conj(), self.basis, self.index, self.energy, self.label)

    @property
    def H(self):
        """Take the Hermitian adjoint of the state.

        Returns
        -------
        Ket
            Dual state with conjugated coefficients.
        """
        return self.dagger()

    def bra(self):
        """Express this state as a bra.

        Returns
        -------
        Bra
            State in the same basis with the requested orientation.
        """
        return self

    def ket(self):
        """Express this state as a ket.

        Returns
        -------
        Ket
            State in the same basis with the requested orientation.
        """
        return self.dagger()

    def __matmul__(self, other):
        """Apply matrix multiplication using the @ operator."""
        if isinstance(other, Ket):
            if self.basis != other.basis:
                raise ValueError("Basis mismatch.")
            return np.vdot(self.vector.conj(), other.vector)

        if isinstance(other, Operator):
            if self.basis != other.basis:
                raise ValueError("Basis mismatch.")
            return Bra(self.vector @ other.matrix, self.basis)

        if isinstance(other, Bra):
            raise TypeError("Bra @ Bra is not defined.")

        return self.vector @ other


# ============================================================
# Density matrix
# ============================================================


@dataclass
class DensityMatrix:
    """Represent a pure or mixed quantum state.

    Parameters
    ----------
    matrix : array_like
        Square complex matrix with rows and columns in basis order. A
        physical density matrix is positive semidefinite and has unit trace.
    basis : Basis
        Ordered basis for the matrix or state coefficients.
    """

    matrix: np.ndarray
    basis: Basis

    def __post_init__(self):
        """Validate and normalize dataclass fields after initialization."""
        matrix = np.ascontiguousarray(self.matrix, dtype=complex)
        object.__setattr__(
            self,
            "matrix",
            np.frombuffer(matrix.tobytes(), dtype=complex).reshape(matrix.shape),
        )
        if self.matrix.shape != (self.basis.dim, self.basis.dim):
            raise ValueError("Density matrix shape incompatible with basis.")

    @classmethod
    def pure(cls, ket: Ket):
        """Construct a pure-state density matrix.

        Parameters
        ----------
        ket : Ket
            Normalized state vector.

        Returns
        -------
        DensityMatrix
            Outer product of the supplied ket and its adjoint.
        """
        return cls((ket @ ket.dagger()).matrix, ket.basis)

    @classmethod
    def thermal(cls, system, temperature: float):
        """Construct the canonical density matrix.

        Parameters
        ----------
        system : QuantumSystem
            Spin system that supplies the Hamiltonian and site operators.
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.

        Returns
        -------
        DensityMatrix
            Product-basis matrix U diag(p) U† with Boltzmann occupations p.
        """
        populations = system.thermal_populations(temperature)
        U = system.eigenvectors
        return cls((U * populations) @ U.conj().T, system.basis)

    def partial_trace(self, keep):
        """Trace out the sites outside the chosen subsystem.

        Parameters
        ----------
        keep : str, QuantumObject or sequence
            Site names or handles to retain. The reduced basis follows the
            original site order.

        Returns
        -------
        DensityMatrix
            Reduced matrix in the retained product basis. The trace equals the
            trace of the input.

        Notes
        -----
        Use a projector or density matrix in the product basis. For each
        discarded site, sum over equal bra and ket indices.
        """
        if not isinstance(self.basis, ProductBasis):
            raise ValueError("Partial trace requires the product basis")
        if isinstance(keep, str) or hasattr(keep, "name"):
            keep = [keep]
        names = [getattr(site, "name", site) for site in keep]
        sites = self.basis.object_names
        if not names or len(set(names)) != len(names) or not set(names) <= set(sites):
            raise ValueError("Select distinct sites from the product basis")
        retained = [i for i, name in enumerate(sites) if name in names]
        discarded = [i for i in range(len(sites)) if i not in retained]
        labels = self.basis.labels
        dims = [len({row[i] for row in labels}) for i in range(len(sites))]
        axes = retained + discarded
        tensor = self.matrix.reshape(dims + dims)
        tensor = tensor.transpose(axes + [i + len(sites) for i in axes])
        size = int(np.prod([dims[i] for i in retained]))
        rest = self.basis.dim // size
        reduced = tensor.reshape(size, rest, size, rest).trace(axis1=1, axis2=3)
        basis_labels = tuple(dict.fromkeys(tuple(row[i] for i in retained) for row in labels))
        basis = ProductBasis(basis_labels, "Reduced basis", tuple(sites[i] for i in retained))
        return DensityMatrix(reduced, basis)

    def purity(self):
        """Measure the purity of the state.

        Returns
        -------
        float
            Trace of ρ². A pure state gives one and a maximally mixed
            d-dimensional state gives 1/d.
        """
        return np.einsum("ij,ji->", self.matrix, self.matrix).real

    def entropy(self):
        """Calculate the von Neumann entropy.

        Returns
        -------
        float
            Dimensionless entropy −Tr(ρ ln ρ) in nats.

        Notes
        -----
        For a pure bipartite state, the entropy of either reduced density matrix
        measures the entanglement between the two subsystems.
        """
        if not np.allclose(self.matrix, self.matrix.conj().T, atol=1e-12, rtol=0):
            raise ValueError("Expected a Hermitian density matrix")
        p = np.linalg.eigvalsh(self.matrix)
        if p.min() < -1e-12 or not np.isclose(p.sum(), 1, atol=1e-10, rtol=0):
            raise ValueError("Expected a positive semidefinite unit-trace density matrix")
        p = p[p > 0]
        return -p @ np.log(p)

    def trace(self):
        """Sum the diagonal matrix elements.

        Returns
        -------
        complex
            Trace in the current basis.
        """
        return np.trace(self.matrix)

    def expectation(self, operator: Operator):
        """Average an operator over the density matrix.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.

        Returns
        -------
        complex
            Trace of ρ O in the units of the operator.
        """
        if self.basis != operator.basis:
            raise ValueError("Basis mismatch.")
        return np.trace(self.matrix @ operator.matrix)


# ============================================================
# OperatorVector
# ============================================================


@dataclass(frozen=True)
class OperatorVector:
    """Group three Cartesian operators and their optional ladder operators.

    Parameters
    ----------
    x : Operator
        Cartesian x component.
    y : Operator
        Cartesian y component.
    z : Operator
        Cartesian z component.
    p : Operator, optional
        Raising operator.
    m : Operator, optional
        Lowering operator.
    quantum_number : float, optional
        Angular momentum j for a fixed multiplet.
    kind : str, optional
        Operator family, e.g. S, L, I or J.
    """

    x: Operator
    y: Operator
    z: Operator
    p: Operator | None = None
    m: Operator | None = None
    quantum_number: float | None = None
    kind: str = "S"

    def stevens(self, k, q):
        """Construct a Stevens operator from this angular momentum.

        Parameters
        ----------
        k : int
            Rank of the extended Stevens operator.
        q : int
            Tesseral component supported for this rank. See
            ``available_stevens()``.

        Returns
        -------
        Operator
            Dimensionless extended Stevens operator of rank k and component q.
        """
        from .stevens import stevens_operator

        return stevens_operator(k, q, self)

    def dot(self, other: "OperatorVector"):
        """Contract two vectors of operators.

        Parameters
        ----------
        other : OperatorVector
            Right-hand vector B.

        Returns
        -------
        Operator
            Scalar product Σₐ Aₐ Bₐ in the common basis.
        """
        return self.x @ other.x + self.y @ other.y + self.z @ other.z

    def cross(self, other: "OperatorVector"):
        """Form the ordered vector product.

        Parameters
        ----------
        other : OperatorVector
            Right-hand vector B.

        Returns
        -------
        OperatorVector
            Cartesian components of A × B with factors from A on the left.
        """
        return OperatorVector(
            x=self.y @ other.z - self.z @ other.y,
            y=self.z @ other.x - self.x @ other.z,
            z=self.x @ other.y - self.y @ other.x,
            kind=f"{self.kind}x{other.kind}",
        )

    def squared(self):
        """Calculate the squared angular momentum.

        Returns
        -------
        Operator
            Sum of the three squared Cartesian components.
        """
        return self.x**2 + self.y**2 + self.z**2

    def component(self, name: str):
        """Select a Cartesian or ladder component.

        Parameters
        ----------
        name : {'x', 'y', 'z', 'p', 'm'}
            Cartesian axis, raising component p or lowering component m.

        Returns
        -------
        Operator or None
            Requested component, or None for an absent ladder operator.
        """
        if name == "x":
            return self.x
        if name == "y":
            return self.y
        if name == "z":
            return self.z
        if name == "p":
            return self.p
        if name == "m":
            return self.m
        raise ValueError(f"Unknown component {name!r}.")
