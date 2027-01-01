"""Eigenstate and ensemble observables in the recorded product basis."""

import numpy as np
from scipy.special import xlogy
from .basis import EigenBasis
from .operators import Ket, Operator, OperatorVector
from .constants import MU_B, K_B
from .units import convert, resolve

# Observable methods are public through QuantumSystem and Solution.
__all__ = []


def readonly(array):
    """Preserve numerical data at the current parameter values.

    Parameters
    ----------
    array : array_like
        Numerical data to record.

    Returns
    -------
    ndarray
        Immutable copy with the same shape and dtype.
    """
    a = np.ascontiguousarray(array)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class Observables:
    """Evaluate observables in the eigenbasis of a solved spin Hamiltonian.

    Notes
    -----
    State indices start at zero. Within a degenerate subspace, eigenstate
    projections depend on the basis selected by diagonalization.
    """

    def energies(self, unit="eV"):
        """Read the energy levels.

        Parameters
        ----------
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        ndarray
            Eigenenergies in the requested unit, one per state.
        """
        return readonly(convert(self._solution().values, "eV", unit))

    @property
    def eigenvectors(self):
        """Read the eigenvectors in order of increasing energy.

        Returns
        -------
        ndarray
            Read-only matrix U with product states as rows and eigenstates as
            columns.
        """
        return self._solution().vectors

    def state(self, n):
        """Extract one eigenstate as a ket.

        Parameters
        ----------
        n : int
            Zero-based eigenstate index in ascending energy order.

        Returns
        -------
        Ket
            Product-basis amplitudes with the state index and energy in eV.
        """
        sol = self._solution()
        return Ket(sol.vectors[:, n], sol.basis, index=n, energy=sol.values[n])

    def transition_energy(self, i, f, unit="eV"):
        """Calculate the signed energy change.

        Parameters
        ----------
        i : int
            Initial eigenstate index, starting at zero.
        f : int
            Final eigenstate index, starting at zero.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        float
            E_f − E_i in the requested unit. A positive value denotes
            excitation.
        """
        E = self._solution().values
        return float(convert(E[f] - E[i], "eV", unit))

    def transition_amplitude(self, operator, i, f):
        """Calculate the transition matrix element.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.
        i : int
            Initial eigenstate index, starting at zero.
        f : int
            Final eigenstate index, starting at zero.

        Returns
        -------
        complex
            Amplitude ⟨f∣O∣i⟩ in the units of O. Its phase depends on the
            eigenvector phases.
        """
        sol = self._solution()
        if operator.basis != sol.basis:
            raise ValueError("Operator must be in the recorded product basis")
        return np.vdot(sol.vectors[:, f], operator.matrix @ sol.vectors[:, i])

    def transition_probability(self, operator, i, f):
        """Calculate the squared transition matrix element.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.
        i : int
            Initial eigenstate index, starting at zero.
        f : int
            Final eigenstate index, starting at zero.

        Returns
        -------
        float
            Strength ∣⟨f∣O∣i⟩∣² in squared operator units. This strength need
            not sum to one.
        """
        return abs(self.transition_amplitude(operator, i, f)) ** 2

    def expectation(self, operator, state=None, *, temperature=None, populations=None):
        """Evaluate the expectation value of an operator.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.
        state : int, optional
            Zero-based eigenstate index. State 0 is the ground state in energy
            order.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Occupation probabilities in energy order. The last axis spans all
            eigenstates. Each distribution must sum to one.

        Returns
        -------
        scalar or ndarray
            Mean Σₙ pₙ ⟨n∣O∣n⟩ in the units of O. Each input distribution gives
            one value.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        """
        if state is not None and temperature is None and populations is None:
            return np.real_if_close(self.transition_amplitude(operator, state, state)).item()
        weights = self._weights(state, temperature, populations)
        diagonal = self.operator_in_eigenbasis(operator).matrix.diagonal()
        return np.real_if_close(weights @ diagonal)

    def operator_in_eigenbasis(self, operator):
        """Transform an operator to the energy eigenbasis.

        Parameters
        ----------
        operator : Operator
            Operator in the full product basis.

        Returns
        -------
        Operator
            Matrix U† O U with entry [f, i] equal to ⟨f∣O∣i⟩.
        """
        sol = self._solution()
        if operator.basis != sol.basis:
            raise ValueError("Operator must be in the product basis")
        basis = EigenBasis(tuple(range(len(sol.values))), "Eigenbasis", str(id(sol)))
        return operator.to_basis(basis, sol.vectors)



    def _canonical(self, temperature):
        """Return kT, ground-referenced Boltzmann weights and their sum."""
        kT = K_B * float(resolve(temperature, "K"))
        if not np.isfinite(kT) or kT <= 0:
            raise ValueError("Temperature must be finite and positive in K")
        energies = self._solution().values
        weights = np.exp(-(energies - energies[0]) / kT)
        return kT, weights, weights.sum()

    def thermal_populations(self, temperature):
        """Calculate the equilibrium occupations.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.

        Returns
        -------
        ndarray
            Boltzmann probabilities proportional to exp(−Eₙ/kBT), normalized
            over the state axis.
        """
        _, weights, z = self._canonical(temperature)
        return weights / z

    def _weights(self, state=None, temperature=None, populations=None):
        """Resolve exactly one statistical preparation into probabilities."""
        if sum(x is not None for x in (state, temperature, populations)) != 1:
            raise ValueError("Specify exactly one of state, temperature or populations")
        if temperature is not None:
            return self.thermal_populations(temperature)
        dim = len(self._solution().values)
        if state is not None:
            if not isinstance(state, (int, np.integer)) or not 0 <= state < dim:
                raise IndexError("State index outside the spectrum")
            p = np.zeros(dim)
            p[state] = 1
            return p
        p = np.asarray(populations)
        if p.shape[-1:] != (dim,) or np.iscomplexobj(p):
            raise ValueError("Expected real populations[..., state]")
        if (not np.isfinite(p).all() or np.any(p < -1e-12)
                or not np.allclose(p.sum(axis=-1), 1, atol=1e-10, rtol=0)):
            raise ValueError("Populations must be finite, nonnegative and sum to one")
        return p

    def partition_function(self, temperature, *, log=False):
        """Calculate the canonical partition function.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        log : bool, optional
            Return ln Z to avoid overflow at low temperature.

        Returns
        -------
        float
            Dimensionless sum Z of Boltzmann factors or its natural logarithm.
            The energy zero is that of the Hamiltonian.
        """
        kT, _, z = self._canonical(temperature)
        log_z = np.log(z) - self._solution().values[0] / kT
        return log_z if log else np.exp(log_z)

    def internal_energy(self, temperature, unit="eV"):
        """Average the energy over the canonical ensemble.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        float
            Mean energy Σₙ pₙ Eₙ in the requested unit.
        """
        return self.thermal_populations(temperature) @ self.energies(unit)

    def free_energy(self, temperature, unit="eV"):
        """Calculate the Helmholtz free energy.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        float
            Free energy −kBT ln Z in the requested unit, including constant
            energy offsets.
        """
        kT, _, z = self._canonical(temperature)
        return convert(self._solution().values[0] - kT * np.log(z), "eV", unit)

    def entropy(self, temperature):
        """Calculate the thermodynamic entropy.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.

        Returns
        -------
        float
            Entropy −kB Σₙ pₙ ln pₙ in eV/K per system.
        """
        p = self.thermal_populations(temperature)
        return -K_B * xlogy(p, p).sum()

    def heat_capacity(self, temperature):
        """Calculate the heat capacity at fixed magnetic field.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.

        Returns
        -------
        float
            Energy variance divided by kB T² in eV/K per system.
        """
        kT, weights, z = self._canonical(temperature)
        p = weights / z
        energy = self._solution().values
        delta = energy - energy[0]
        return K_B * (p @ ((delta - p @ delta) / kT)**2)

    def _moment_operators(self, site=None):
        """Build the Cartesian components of -dH_Z/dB in Bohr magnetons."""
        sol = self._solution()
        name = getattr(site, "name", site)
        if name is not None and name not in sol.basis.object_names:
            raise KeyError(name)
        moments = np.zeros((3, sol.basis.dim, sol.basis.dim), complex)
        for label, angular, coupling in sol.magnetic_terms:
            if name is None or label == name:
                for column, axis in enumerate("xyz"):
                    moments -= (coupling[:, column, None, None] / MU_B
                                * angular.component(axis).matrix)
        return moments

    def magnetic_moment(self, state=0, site=None):
        """Calculate the magnetic moment of an eigenstate.

        Parameters
        ----------
        state : int, optional
            Zero-based eigenstate index. State 0 is the ground state in energy
            order.
        site : str or QuantumObject, optional
            Site name or handle. Omit to sum the moments of all sites.

        Returns
        -------
        ndarray
            Local or total moment in μB with Cartesian components on the last
            axis.
        """
        return self.magnetization(state=state, site=site)

    def magnetization(self, *, state=None, temperature=None, populations=None, site=None):
        """Average the magnetic moment over the chosen spin populations.

        Parameters
        ----------
        state : int, optional
            Zero-based eigenstate index. State 0 is the ground state in energy
            order.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Occupation probabilities in energy order. The last axis spans all
            eigenstates. Each distribution must sum to one.
        site : str or QuantumObject, optional
            Site name or handle. Omit to sum the moments of all sites.

        Returns
        -------
        ndarray
            Moment in μB per site or system, with x, y and z on the last axis. A
            bias series gives one vector per bias.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        Electronic moments use −g⟨S⟩ in μB. Orbital and total electronic moments
        follow the same sign convention. Nuclear moments use +g⟨I⟩ μN/μB.
        """
        p = self._weights(state, temperature, populations)
        U = self.eigenvectors
        moments = self._moment_operators(site)
        diagonal = np.sum(U.conj() * (moments @ U), axis=1).real
        return p @ diagonal.T

    def susceptibility(self, temperature, step=1e-5):
        """Calculate the equilibrium response to a uniform magnetic field.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        step : float or Parameter, optional
            Half-width of the central field difference in T. Reduce it to check
            convergence.

        Returns
        -------
        ndarray
            Tensor ∂Mₐ/∂Bᵦ in μB/T with the last two axes indexing the moment
            and field components.

        Notes
        -----
        Apply positive and negative Zeeman perturbations along each laboratory
        axis. Recalculate the eigenvectors and thermal populations at fixed
        temperature, holding other couplings fixed.
        """
        kT, _, _ = self._canonical(temperature)
        step = float(resolve(step, "T"))
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Field step must be positive and finite")
        U = self.eigenvectors
        moments = U.conj().T @ self._moment_operators() @ U
        H = np.diag(self._solution().values)
        chi = np.zeros((3, 3))
        for b, moment in enumerate(moments):
            for sign in (-1, 1):
                E, V = np.linalg.eigh(H - sign * MU_B * step * moment)
                weights = np.exp(-(E - E[0]) / kT)
                diagonal = np.sum(V.conj() * (moments @ V), axis=1).real
                chi[:, b] += sign * (diagonal @ (weights / weights.sum()))
        return chi / (2 * step)

    def correlation(self, first, second, state=None, *, component=None,
                    connected=False, temperature=None, populations=None):
        """Calculate the spin correlation between two sites.

        Parameters
        ----------
        first : str or QuantumObject
            First site of the interacting pair.
        second : str or QuantumObject
            Second site, distinct from the first.
        state : int, optional
            Zero-based eigenstate index. State 0 is the ground state in energy
            order.
        component : str, optional
            Cartesian pair such as 'xz' for S₁(x) S₂(z). Omit for the scalar
            product.
        connected : bool, optional
            Subtract the product of the two mean projections for each component.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Occupation probabilities in energy order. The last axis spans all
            eigenstates. Each distribution must sum to one.

        Returns
        -------
        float or ndarray
            Scalar product ⟨S₁ · S₂⟩ or the selected Cartesian correlation in
            units of ħ² for each preparation.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        """
        a, b = (getattr(site, "name", site) for site in (first, second))
        spins = {label: op for label, op, _ in self._solution().magnetic_terms
                 if op.kind == "S"}
        if a == b or a not in spins or b not in spins:
            raise ValueError("Choose two distinct sites with spin S")
        if component is not None and (len(component) != 2 or any(c not in "xyz" for c in component)):
            raise ValueError("Expected two Cartesian axes, e.g. 'zz'")
        p = self._weights(state, temperature, populations)
        result = 0
        for x, y in (("xx", "yy", "zz") if component is None else [component]):
            left, right = spins[a].component(x), spins[b].component(y)
            result += self.expectation(left @ right, populations=p)
            if connected:
                result -= self.expectation(left, populations=p) * self.expectation(right, populations=p)
        return result

    def _spin_squared(self):
        """Construct (sum_i S_i)^2 for electronic spin degrees of freedom."""
        spins = [op for _, op, _ in self._solution().magnetic_terms if op.kind == "S"]
        if not spins:
            raise ValueError("Total spin requires at least one S degree of freedom")
        components = [sum((s.component(axis) for s in spins[1:]), spins[0].component(axis))
                      for axis in "xyz"]
        return OperatorVector(*components).squared()

    def total_spin(self, state=None, *, squared=False, temperature=None, populations=None):
        """Infer the effective total electronic spin from its second moment.

        Parameters
        ----------
        state : int, optional
            Zero-based eigenstate index. State 0 is the ground state in energy
            order.
        squared : bool, optional
            Return ⟨S²⟩ in units of ħ² when true. Otherwise return the effective
            spin quantum number.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Occupation probabilities in energy order. The last axis spans all
            eigenstates. Each distribution must sum to one.

        Returns
        -------
        float or ndarray
            S_eff satisfying S_eff(S_eff + 1) = ⟨(Σᵢ Sᵢ)²⟩, or the second moment
            itself.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        Anisotropy can mix multiplets, so S_eff may lie between allowed spin
        quantum numbers.
        """
        value = self.expectation(self._spin_squared(), state, temperature=temperature,
                                 populations=populations)
        return value if squared else (np.sqrt(1 + 4 * np.maximum(value, 0)) - 1) / 2

    def multiplet_weights(self, state=None, *, temperature=None, populations=None):
        """Project the electronic spins onto total-spin multiplets.

        Parameters
        ----------
        state : int, optional
            Zero-based eigenstate index. State 0 is the ground state in energy
            order.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Occupation probabilities in energy order. The last axis spans all
            eigenstates. Each distribution must sum to one.

        Returns
        -------
        dict of float to scalar or ndarray
            Probability for each total spin S, summed over its magnetic
            projections and all copies of that multiplet.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        """
        p = self._weights(state, temperature, populations)
        values, vectors = np.linalg.eigh(self._spin_squared().matrix)
        twice_spin = np.rint(np.sqrt(1 + 4 * values) - 1).astype(int)
        probabilities = p @ (abs(vectors.conj().T @ self.eigenvectors)**2).T
        return {s / 2: probabilities[..., twice_spin == s].sum(axis=-1)
                for s in np.unique(twice_spin)}

    def composition(self, state, threshold=0):
        """Rank product states by their weight in one eigenstate.

        Parameters
        ----------
        state : int
            Zero-based eigenstate index. State 0 is the ground state in energy
            order.
        threshold : float, optional
            Minimum probability to retain, between zero and one.

        Returns
        -------
        dict of str to float
            Basis labels and probabilities ∣⟨b∣n⟩∣² in descending order.
            Filtering preserves the original probabilities.
        """
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one")
        ket = self.state(state)
        p = abs(ket.vector)**2
        return {ket.basis.format_index(i): p[i] for i in np.argsort(-p)
                if p[i] >= threshold}

    def transition_strength(self, operator, i=None, f=None):
        """Sum the three Cartesian transition strengths.

        Parameters
        ----------
        operator : OperatorVector
            Three Cartesian operators in the system basis, e.g. the spin on one
            site.
        i : int, optional
            Initial state. Supply together with f.
        f : int, optional
            Final state. Supply together with i.

        Returns
        -------
        float or ndarray
            Sum of ∣⟨f∣Oₐ∣i⟩∣² over x, y and z. Omit both indices for the full
            matrix with final and initial states on the last two axes.
        """
        if i is None and f is None:
            return sum(abs(self.operator_in_eigenbasis(operator.component(a)).matrix)**2
                       for a in "xyz")
        if i is None or f is None:
            raise ValueError("Supply both i and f or neither")
        return sum(self.transition_probability(operator.component(a), i, f) for a in "xyz")

    def transitions(self, operator, i=0, threshold=0, unit="meV"):
        """List inelastic transitions out of a chosen eigenstate.

        Parameters
        ----------
        operator : OperatorVector
            Three Cartesian operators in the system basis, e.g. the spin on one
            site.
        i : int, optional
            Initial eigenstate index, starting at zero.
        threshold : float, optional
            Include transitions with summed strength strictly above this
            nonnegative cutoff.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        structured ndarray
            One row per final state in index order. Fields i, f and energy give
            the indices and signed E_f − E_i. Fields x, y and z give squared
            matrix elements and total gives their sum.
        """
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Threshold must be finite and nonnegative")
        energy = self.energies(unit)
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(energy):
            raise IndexError("Initial state outside the spectrum")
        table = np.empty(len(energy), dtype=[("i", int), ("f", int)] +
                         [(k, float) for k in ("energy", "x", "y", "z", "total")])
        table["i"], table["f"] = i, np.arange(len(energy))
        table["energy"] = energy - energy[i]
        for axis in "xyz":
            matrix = self.operator_in_eigenbasis(operator.component(axis)).matrix
            table[axis] = abs(matrix[:, i])**2
        table["total"] = table["x"] + table["y"] + table["z"]
        return table[(table["f"] != i) & (table["total"] > threshold)]
