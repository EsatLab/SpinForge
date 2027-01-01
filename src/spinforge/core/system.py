"""Assembly and diagonalization of user-defined surface spin Hamiltonians."""

from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
import numpy as np
from . import constants
from .basis import ProductBasis
from .operators import Operator
from .site import QuantumObject, tensor3, vector
from .solution import Solution
from .observables import Observables, readonly
from .units import Parameter, resolve

__all__ = ["Hamiltonian", "Exchange", "QuantumSystem"]


@dataclass(frozen=True)
class Hamiltonian:
    """Store the evaluated Hamiltonian and its individual contributions.

    Parameters
    ----------
    matrix : ndarray
        Hermitian product-space matrix in eV.
    terms : mapping
        Term names and corresponding Operator instances in eV.
    basis : ProductBasis
        Basis shared by all terms.
    """

    matrix: np.ndarray
    terms: object
    basis: ProductBasis

    def summary(self):
        """List the Hamiltonian contributions.

        Returns
        -------
        str
            Dimension, energy unit and term names.
        """
        return f"H ({self.basis.dim} states, eV): " + ", ".join(self.terms)


class Exchange:
    """Represent the bilinear interaction between two electronic spins.

    Parameters
    ----------
    system : QuantumSystem
        Spin system that supplies the Hamiltonian and site operators.
    first : str
        Name of the first spin.
    second : str
        Name of the second spin.
    J : float, array_like or Parameter
        Exchange energy. Supply an isotropic scalar, three diagonal entries
        or a 3 × 3 tensor in eV, or a scalar energy Parameter. Negative
        isotropic J favors parallel alignment.
    """

    def __init__(self, system, first, second, J):
        """Bind site names and an eV tensor or unit-bearing scalar parameter."""
        self.system, self.first, self.second = system, first, second
        self.J = J

    @property
    def J(self):
        """Read or update the exchange coupling.

        Returns
        -------
        float, ndarray or Parameter
            Scalar or tensor in eV, or a bound energy parameter. Assigning a
            number to a bound parameter uses its working unit.
        """
        return self._J

    @J.setter
    def J(self, value):
        """Numeric updates preserve a bound parameter and its working unit."""
        if isinstance(getattr(self, "_J", None), Parameter) and not isinstance(
            value, Parameter
        ):
            self._J.set(value)
        elif isinstance(value, Parameter):
            value.as_unit("eV")
            self._J = value
        else:
            self._J = float(value) if np.isscalar(value) else tensor3(value)
        self.system._dirty = True

    def __call__(self, system):
        """Evaluate the exchange term in the supplied system.

        Parameters
        ----------
        system : QuantumSystem
            Spin system that supplies the Hamiltonian and site operators.

        Returns
        -------
        Operator
            Bilinear exchange energy in eV.
        """
        spin1, spin2 = system[self.first].S, system[self.second].S
        j = resolve(self.J, "eV")
        if np.ndim(j) == 0:
            return float(j) * spin1.dot(spin2)
        exchange_tensor = tensor3(j)
        h = system.zero_operator()
        for a, b in np.ndindex(3, 3):
            h += exchange_tensor[a, b] * (
                spin1.component("xyz"[a]) @ spin2.component("xyz"[b])
            )
        return h


class QuantumSystem(Observables):
    """Build and diagonalize a spin Hamiltonian in the tensor product of its sites.

    Notes
    -----
    Add sites in the desired basis order. The last site index varies fastest.
    Use ``system["Fe"]`` to retrieve a site. Changing its magnetic parameters
    invalidates the solution. Accessing an observable solves the system on demand.

    Examples
    --------
    >>> import spinforge as sf
    >>> system = sf.QuantumSystem()
    >>> fe = system.add("Fe", S=2, anisotropy=sf.Anisotropy(D=-1, unit="meV"))
    >>> system.field = (0, 0, 2)
    >>> system.diagonalize()
    >>> system.energies("meV").shape
    (5,)
    """

    def __init__(self):
        """Create an empty physical system with zero uniform field."""
        self._sites, self._terms = {}, {}
        self._custom = None
        self._sol = self._ham = self._basis = None
        self.field = (0, 0, 0)

    @property
    def field(self):
        """Set or read the uniform magnetic field in the laboratory frame.

        Returns
        -------
        tuple
            Cartesian components (Bx, By, Bz) in T or bound field parameters.
            Each site adds its local field.
        """
        return self._field

    @field.setter
    def field(self, values):
        """Set the uniform field, retaining live scalar parameter bindings."""
        self._field = vector(values, "T")
        self._dirty = True

    @property
    def objects(self):
        """Look up the sites in product-basis order.

        Returns
        -------
        mapping
            Read-only mapping from site names to live QuantumObject instances.
        """
        return MappingProxyType(self._sites)

    def __getitem__(self, name):
        """Retrieve a site by name.

        Parameters
        ----------
        name : str
            Unique site name in the product basis.

        Returns
        -------
        QuantumObject
            Live site in this system.
        """
        return self._sites[name]

    def add(self, name, **properties):
        """Add a spin or a composite quantum object to the system.

        Parameters
        ----------
        name : str or QuantumObject
            Unique site name or an unattached site with its own name.
        **properties : keyword arguments
            For a new name, pass the site definition to QuantumObject, e.g. S,
            g, anisotropy, position and local_field. Configure an existing
            object before insertion.

        Returns
        -------
        QuantumObject
            Live site handle. Assigning its anisotropy, g tensor or local field
            updates the system.
        """
        if isinstance(name, QuantumObject) and properties:
            raise ValueError("Configure the existing site before insertion")
        obj = (
            name
            if isinstance(name, QuantumObject)
            else QuantumObject(name, **properties)
        )
        if (
            not isinstance(obj.name, str)
            or not obj.name
            or obj.name in self._sites
            or obj._system is not None
        ):
            raise ValueError("Expected a unique named, unattached site")
        self._sites[obj.name] = obj
        obj._system = self
        self._basis = None
        for site in self._sites.values():
            site._operators.clear()
        self._dirty = True
        return obj

    def replace(self, name, **properties):
        """Replace a site while preserving its name, position in the basis and named interactions.

        Parameters
        ----------
        name : str
            Unique site name in the product basis.
        **properties : keyword arguments
            Complete new QuantumObject definition. Omitted properties take their
            constructor defaults.

        Returns
        -------
        QuantumObject
            New site handle. The previous handle no longer belongs to the
            system.

        Notes
        -----
        Rebuild fixed operators if the local Hilbert space changes.
        """
        old = self[name]
        new = QuantumObject(name, **properties)
        self._sites[name] = new
        old._system = None
        old._operators.clear()
        new._system = self
        self._basis = None
        for site in self._sites.values():
            site._operators.clear()
        self._dirty = True
        return new

    @property
    def basis(self):
        """Identify the product basis used to represent the Hamiltonian.

        Returns
        -------
        ProductBasis
            Ordered local projection labels in site insertion order.
        """
        if self._basis is None:
            names = tuple(self._sites)
            labels = tuple(
                tuple(zip(names, combo))
                for combo in product(
                    *(s.space.basis.labels for s in self._sites.values())
                )
            )
            self._basis = ProductBasis(
                labels,
                " x ".join(s.space.basis.name for s in self._sites.values()),
                names,
            )
        return self._basis

    @property
    def dim(self):
        """Count the states in the full Hilbert space.

        Returns
        -------
        int
            Product of the local Hilbert-space dimensions.
        """
        return self.basis.dim

    def zero_operator(self):
        """Construct the zero operator in the current product basis.

        Returns
        -------
        Operator
            Square matrix of zeros for accumulating Hamiltonian terms.
        """
        return Operator(np.zeros((self.dim, self.dim)), self.basis)

    def _embed(self, site, op):
        """Embed op with identity factors on every other site."""
        matrix = np.ones((1, 1))
        for other in self._sites.values():
            matrix = np.kron(
                matrix, op.matrix if other is site else np.eye(other.space.dim)
            )
        return Operator(matrix, self.basis, f"{site.name}.{op.name}")

    def _pair(self, first, second):
        """Validate two distinct sites of this system and return their names."""
        pair = [self[s] if isinstance(s, str) else s for s in (first, second)]
        if pair[0] is pair[1] or any(s._system is not self for s in pair):
            raise ValueError("Expected two distinct sites of this system")
        return tuple(s.name for s in pair)

    def exchange(self, first, second, J, name=None):
        """Add the bilinear exchange interaction S₁ · J · S₂.

        Parameters
        ----------
        first : str or QuantumObject
            First site of the interacting pair.
        second : str or QuantumObject
            Second site, distinct from the first.
        J : float, array_like or Parameter
            Exchange energy. Supply an isotropic scalar, three diagonal entries
            or a 3 × 3 tensor in eV, or a scalar energy Parameter. Negative
            isotropic J favors parallel alignment.
        name : str, optional
            Label in the Hamiltonian term mapping. By default SpinForge combines
            the two site names and interaction type.

        Returns
        -------
        Exchange
            Interaction handle. Assign its J property to change the exchange
            coupling.
        """
        a, b = self._pair(first, second)
        interaction = Exchange(self, a, b, J)
        self.add_term(name or f"{a}-{b} exchange", interaction)
        return interaction

    def dmi(self, first, second, D, name=None):
        """Add the Dzyaloshinskii–Moriya interaction D · (S₁ × S₂).

        Parameters
        ----------
        first : str or QuantumObject
            First site of the interacting pair.
        second : str or QuantumObject
            Second site, distinct from the first.
        D : sequence of length 3
            Laboratory components of the Dzyaloshinskii–Moriya vector in eV or
            energy parameters.
        name : str, optional
            Label in the Hamiltonian term mapping. By default SpinForge combines
            the two site names and interaction type.

        Returns
        -------
        None

        Notes
        -----
        Interchanging the sites reverses the sign of this term.
        """
        a, b = self._pair(first, second)
        D = vector(D, "eV")

        def build(sys):
            """Evaluate the antisymmetric exchange on the supplied system."""
            cross = sys[a].S.cross(sys[b].S)
            return sum(
                (
                    float(resolve(d, "eV")) * cross.component(k)
                    for d, k in zip(D, "xyz")
                ),
                sys.zero_operator(),
            )

        build.parameters = D
        self.add_term(name or f"{a}-{b} DMI", build)

    def dipolar(self, first, second, name=None):
        """Couple the electronic spin moments through their magnetic dipole interaction.

        Parameters
        ----------
        first : str or QuantumObject
            First site of the interacting pair.
        second : str or QuantumObject
            Second site, distinct from the first.
        name : str, optional
            Label in the Hamiltonian term mapping. By default SpinForge combines
            the two site names and interaction type.

        Returns
        -------
        None

        Notes
        -----
        Set distinct site positions in metres. SpinForge contracts both spin g
        tensors with the dipolar tensor (1 − 3 n nᵀ)/r³, where n points along
        the separation vector.
        """
        a, b = self._pair(first, second)

        def build(sys):
            """Evaluate the SI dipolar energy and convert joules to eV."""
            one, two = sys[a], sys[b]
            if any(s.position is None for s in (one, two)):
                raise ValueError("Dipolar interaction requires both positions")
            r = np.array([resolve(v, "m") for v in two.position]) - np.array(
                [resolve(v, "m") for v in one.position]
            )
            length = np.linalg.norm(r)
            if not length:
                raise ValueError("Coincident dipoles")
            n = r / length
            # H_dd is proportional to [mu1.mu2 - 3(mu1.n)(mu2.n)] / r^3.
            # The tensor below contracts dimensionless spins with the two g tensors.
            tensor = one.spin_g.T @ (np.eye(3) - 3 * np.outer(n, n)) @ two.spin_g
            scale = (
                constants.MU_0_OVER_4PI
                * constants.MU_B**2
                * constants.E_CHARGE
                / length**3
            )
            h = sys.zero_operator()
            for i, j in np.ndindex(3, 3):
                h += (
                    scale
                    * tensor[i, j]
                    * (one.S.component("xyz"[i]) @ two.S.component("xyz"[j]))
                )
            return h

        self.add_term(name or f"{a}-{b} dipolar", build)

    def add_term(self, name, term):
        """Add a named contribution to the generated Hamiltonian.

        Parameters
        ----------
        name : str
            Unique label for the Hamiltonian term.
        term : Operator or callable
            Fixed operator in the product basis, or a function that takes the
            system and returns such an operator in eV.

        Returns
        -------
        None

        Notes
        -----
        SpinForge evaluates callable contributions at each assembly. Call
        diagonalize() again after changing external variables captured by a
        callable.
        """
        if self._custom is not None or name in self._terms:
            raise ValueError(
                "Duplicate term or full custom Hamiltonian already selected"
            )
        if not callable(term) and not isinstance(term, Operator):
            raise TypeError("Expected an Operator or callable")
        self._terms[name] = term
        self._dirty = True

    @property
    def H(self):
        """Inspect the Hamiltonian or assign a complete Hamiltonian in eV.

        Returns
        -------
        Hamiltonian
            Evaluated matrix with its named contributions in the current product
            basis.

        Notes
        -----
        Assign a product-space Operator or a callable taking the system and
        returning an Operator. This overrides all generated terms until you
        assign None.
        """
        self._solution()
        return self._ham

    @H.setter
    def H(self, term):
        """Select a complete fixed operator or builder; None resumes generated terms."""
        if term is not None and not callable(term) and not isinstance(term, Operator):
            raise TypeError("Expected an Operator or callable")
        self._custom = term
        self._dirty = True

    def _assemble(self):
        """Build all active contributions from current site and interaction values."""
        if not self._sites:
            raise ValueError("Add at least one site")
        terms = {}
        if self._custom is None:
            for site in self._sites.values():
                field = site.effective_field
                if np.any(field):
                    h = self.zero_operator()
                    for angular, coupling in site.zeeman_terms():
                        # H_Z = sum_ab B_a coupling_ab S_b.
                        for c, axis in zip(field @ coupling, "xyz"):
                            h += c * angular.component(axis)
                    terms[f"{site.name} Zeeman"] = h
                a = site.anisotropy
                if a is not None:
                    if a.on is None and len(site.families) != 1:
                        raise ValueError("Specify anisotropy on= for a mixed site")
                    angular = getattr(site.local, a.on or site.families[0])
                    terms[f"{site.name} anisotropy"] = self._embed(
                        site, a.operator(angular)
                    )
            definitions = self._terms
        else:
            definitions = {"Custom Hamiltonian": self._custom}
        for name, definition in definitions.items():
            if name in terms:
                raise ValueError(f"Duplicate term {name}")
            op = definition(self) if callable(definition) else definition
            if not isinstance(op, Operator) or op.basis != self.basis:
                raise ValueError(f"Incompatible product basis for {name}")
            terms[name] = op
        total = sum(
            (op.matrix for op in terms.values()),
            np.zeros((self.dim, self.dim), complex),
        )
        if not np.isfinite(total).all() or not np.allclose(
            total, total.conj().T, rtol=1e-12, atol=1e-20
        ):
            raise ValueError("Hamiltonian must be finite and Hermitian")
        snapshots = {
            k: Operator(readonly(v.matrix), self.basis, k) for k, v in terms.items()
        }
        return Hamiltonian(readonly(total), MappingProxyType(snapshots), self.basis)

    def _parameter_values(self):
        """Read bound scalar values to detect shared-parameter updates."""
        inputs = list(self.field)
        for site in self.objects.values():
            inputs.extend(site.local_field)
            inputs.extend(site.position or ())
            a = site.anisotropy
            if a is not None:
                inputs.extend((a.D, a.E, a.offset, *a.stevens.values()))
        for term in self._terms.values():
            if isinstance(term, Exchange):
                inputs.append(term.J)
            inputs.extend(getattr(term, "parameters", ()))
        return tuple(v.value for v in inputs if isinstance(v, Parameter))

    def plot(self, quantity="energies", *, state=None, states=None, unit="meV", **options):
        """Draw energy levels or the product-basis composition of selected eigenstates.

        Parameters
        ----------
        quantity : {'energies', 'composition'}, optional
            Show absolute energies or the probabilities ∣⟨b∣n⟩∣² for product
            states b.
        state : int, optional
            Display one eigenstate. Use states for multiple indices.
        states : sequence of int, optional
            Indices of the eigenstates to display. Omit to include all states.
        unit : str, optional
            Energy unit for the energy-level plot.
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

        if state is not None:
            if states is not None:
                raise ValueError("Choose state or states")
            states = [state]
        ids = plotting._states(states, self.dim)
        if quantity == "composition":
            options.setdefault("x", [f"State {i}" for i in ids])
            options.setdefault(
                "y", [self.basis.format_index(b) for b in range(self.dim)]
            )
            options.setdefault("xlabel", "Eigenstate")
            options.setdefault("ylabel", "Product basis")
            options.setdefault("colorbar_label", "Probability")
            options.setdefault("vmin", 0)
            options.setdefault("vmax", 1)
            return plotting.matrix(abs(self.eigenvectors[:, ids]) ** 2, **options)
        if quantity != "energies":
            raise ValueError("Choose energies or composition")
        # Each level spans a short interval centered on its state index.
        centers = np.asarray(ids)
        x = np.stack((centers - 0.3, centers + 0.3))
        levels = np.tile(self.energies(unit)[ids], (2, 1))
        options.setdefault("keys", ids)
        options.setdefault("xlabel", "State index")
        options.setdefault("ylabel", f"Energy ({unit})")
        return plotting.lines(x, levels, **options)

    def diagonalize(self):
        """Assemble the current Hamiltonian and solve H∣n⟩ = Eₙ∣n⟩.

        Returns
        -------
        None

        Notes
        -----
        SpinForge stores energies in ascending order and eigenvectors as
        columns. Read them with ``energies()`` and ``eigenvectors``. Explicit
        diagonalization always rebuilds the Hamiltonian.
        """
        self._dirty = True
        ham = self._assemble()
        E, U = np.linalg.eigh(ham.matrix)
        magnetic_terms = tuple(
            (site.name, angular, readonly(coupling))
            for site in self._sites.values()
            for angular, coupling in site.zeeman_terms()
        )
        self._sol = Solution(readonly(E), readonly(U), self.basis, magnetic_terms)
        self._ham, self._dirty, self._parameter_state = (
            ham,
            False,
            self._parameter_values(),
        )

    def _solution(self):
        """Evaluate on first access or after a site, term or parameter update."""
        if self._dirty or self._parameter_state != self._parameter_values():
            self.diagonalize()
        return self._sol

    def summary(self, n_states=0, unit="meV"):
        """Summarize the sites, interactions and current solution.

        Parameters
        ----------
        n_states : int, optional
            Number of lowest levels to include. Zero skips the energy
            calculation.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        str
            Model description with the requested energy levels.
        """
        if n_states:
            E = self.energies(unit)
        current = not self._dirty and self._parameter_state == self._parameter_values()
        field = tuple(float(resolve(v, "T")) for v in self.field)
        lines = [
            f"QuantumSystem | {self.dim} states | field={field} T | current solution={current}"
        ]
        lines.extend(s.summary() for s in self._sites.values())
        if self._custom is not None:
            lines.append("Full custom Hamiltonian")
        elif self._terms:
            lines.append("Interactions: " + ", ".join(self._terms))
        if n_states:
            lines.extend(
                f"{i}: E={v:g}, excitation={v-E[0]:g} {unit}"
                for i, v in enumerate(E[:n_states])
            )
        return "\n".join(lines)

    def sweep(self, parameter, values, apply=None):
        """Diagonalize the system along a single parameter axis.

        Parameters
        ----------
        parameter : Parameter
            Scalar parameter that sets the sweep coordinate and its working
            unit.
        values : iterable of float
            Finite sweep coordinates in the working unit of the parameter, in
            evaluation order.
        apply : callable, optional
            Call ``apply(system, value)`` on a working copy after setting the
            parameter at each point. Preserve site order and local spaces.

        Returns
        -------
        SweepResult
            Energies, eigenvectors and magnetic factors at each coordinate. The
            sweep restores the original parameter value.

        Notes
        -----
        The callback operates on a copy. Use the system passed to the callback
        when changing site properties.
        """
        from ..sweep import run

        return run(self, parameter, values, apply)
