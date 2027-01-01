"""One-dimensional sweeps with optional eigenstate tracking by squared overlap."""

from copy import deepcopy
import numpy as np
from scipy.optimize import linear_sum_assignment
from .core.observables import readonly
from .core.units import convert

__all__ = ["SweepResult", "run"]


class SweepResult:
    """Store the spectra of a one-dimensional parameter sweep.

    Parameters
    ----------
    parameter : Parameter
        Scalar parameter that sets the sweep coordinate and its working
        unit.
    values : iterable of float
        Finite sweep coordinates in the working unit of the parameter, in
        evaluation order.
    points : sequence of Solution
        One recorded eigensystem per coordinate in a common product basis.

    Notes
    -----
    Index the result as ``sweep[k]`` to evaluate any single-system observable
    at point k in energy order. The first axis of each numerical result indexes the sweep points.
    For multiplet weights, each dictionary value carries this axis.

    Attributes
    ----------
    name : str
        Sweep parameter name.
    unit : str
        Working unit of the coordinate.
    values : ndarray
        Coordinates in evaluation order.
    tracking : ndarray or None
        Energy indices of tracked branches after calling ``track_states()``.
    overlaps : ndarray or None
        Squared overlaps with the preceding point. The first row contains ones.
    """

    def __init__(self, parameter, values, points):
        """Store immutable coordinate and eigensystem snapshots."""
        self.name, self.unit = parameter.name, parameter.unit
        self.values, self._points = readonly(values), tuple(points)
        self.tracking = self.overlaps = None

    def plot(
        self, quantity="energies", *, states=None, order="energy", unit="meV", **options
    ):
        """Plot selected eigenenergies against the sweep parameter.

        Parameters
        ----------
        quantity : {'energies', 'excitation_energies'}, optional
            Choose absolute energies or energies relative to the instantaneous
            ground state.
        states : sequence of int, optional
            Indices of the eigenstates to display. Omit to include all states.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.
        **options : keyword arguments
            Pass labels, title, destination axes or figure, and style overrides
            to the plotting backend. See ``plotting.configure``.

        Returns
        -------
        matplotlib.axes.Axes or plotly.graph_objects.Figure
            Plot with the requested data. Call the backend’s display or export
            method to show or save it.
        """
        from . import plotting

        if quantity not in ("energies", "excitation_energies"):
            raise ValueError("Choose energies or excitation_energies")
        values = getattr(self, quantity)(unit=unit, order=order)
        ids = plotting._states(states, values.shape[1])
        options.setdefault(
            "xlabel", f"{self.name} ({self.unit})" if self.unit else self.name
        )
        name = "Energy" if quantity == "energies" else "Excitation energy"
        options.setdefault("ylabel", f"{name} ({unit})")
        options.setdefault("labels", [f"State {i}" for i in ids])
        options.setdefault("keys", ids)
        return plotting.lines(self.values, values[:, ids], **options)

    def track_states(self):
        """Match adjacent eigenstates by maximizing the sum of squared overlaps.

        Returns
        -------
        ndarray
            Integer array [point, branch] giving the energy index of each
            branch. The first point defines the branch labels.

        Notes
        -----
        Inspect ``overlaps`` for ambiguous assignments. Arbitrary rotations
        within a degenerate subspace can change individual overlaps.
        """
        dim = self._points[0].basis.dim
        mapping = np.zeros((len(self.values), dim), int)
        mapping[0] = np.arange(dim)
        scores = np.ones(mapping.shape)
        for k in range(1, len(self.values)):
            previous = self._points[k - 1].eigenvectors[:, mapping[k - 1]]
            current = self._points[k].eigenvectors
            overlap = abs(previous.conj().T @ current) ** 2
            rows, cols = linear_sum_assignment(overlap, maximize=True)
            mapping[k, rows] = cols
            scores[k, rows] = overlap[rows, cols]
        self.tracking, self.overlaps = readonly(mapping), readonly(scores)
        return self.tracking

    def _indices(self, order):
        """Resolve pointwise raw state indices for the selected order."""
        if order == "tracked":
            if self.tracking is None:
                raise ValueError("Call track_states() before using tracked order")
            return self.tracking
        if order != "energy":
            raise ValueError("order must be energy or tracked")
        return np.broadcast_to(
            np.arange(self._points[0].basis.dim),
            (len(self.values), self._points[0].basis.dim),
        )

    def energies(self, unit="eV", order="energy"):
        """Read the energy levels at each sweep point.

        Parameters
        ----------
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Eigenenergies in the requested unit, one per state. The first axis
            indexes sweep points.
        """
        return readonly(
            convert(
                [p.values[idx] for p, idx in zip(self._points, self._indices(order))],
                "eV",
                unit,
            )
        )

    def excitation_energies(self, unit="eV", order="energy"):
        """Subtract the ground-state energy at each sweep point.

        Parameters
        ----------
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Excitation energies [point, state] in the requested unit.
        """
        e = self.energies(unit, order)
        return e - e.min(axis=1, keepdims=True)

    def transition_energy(self, i, f, unit="eV", order="energy"):
        """Calculate the signed energy change at each sweep point.

        Parameters
        ----------
        i : int
            Initial state or branch index, starting at zero.
        f : int
            Final state or branch index, starting at zero.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            E_f − E_i in the requested unit. A positive value denotes
            excitation. The first axis indexes sweep points.
        """
        e = self.energies(unit, order)
        return e[:, f] - e[:, i]

    def transition_amplitude(self, operator, i, f, order="energy"):
        """Calculate the transition matrix element at each sweep point.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.
        i : int
            Initial state or branch index, starting at zero.
        f : int
            Final state or branch index, starting at zero.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Amplitude ⟨f∣O∣i⟩ in the units of O. Its phase depends on the
            eigenvector phases. The first axis indexes sweep points.
        """
        return np.array(
            [
                p.transition_amplitude(operator, idx[i], idx[f])
                for p, idx in zip(self._points, self._indices(order))
            ]
        )

    def transition_probability(self, operator, i, f, order="energy"):
        """Calculate the squared transition matrix element at each sweep point.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.
        i : int
            Initial state or branch index, starting at zero.
        f : int
            Final state or branch index, starting at zero.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Strength ∣⟨f∣O∣i⟩∣² in squared operator units. This strength need
            not sum to one. The first axis indexes sweep points.
        """
        return abs(self.transition_amplitude(operator, i, f, order)) ** 2

    def __getitem__(self, index):
        """Select one recorded sweep point.

        Parameters
        ----------
        index : int
            Zero-based coordinate index.

        Returns
        -------
        Solution
            Eigensystem in energy order with all single-point observables.
        """
        return self._points[index]

    def _averages(self, method, args, state, order, temperature, populations, **options):
        """Apply one preparation to each point, mapping tracked states to energy order."""
        p = None if populations is None else np.asarray(populations)
        if p is not None and p.ndim > 1 and len(p) != len(self.values):
            raise ValueError("Expected populations[state] or populations[point,...,state]")
        results = []
        for k, (point, idx) in enumerate(zip(self._points, self._indices(order))):
            weights = p[k] if p is not None and p.ndim > 1 else p
            if weights is not None and order == "tracked":
                if weights.shape[-1:] != idx.shape:
                    raise ValueError("Expected one population per state")
                weights = weights[..., np.argsort(idx)]
            evaluate = getattr(point, method)
            results.append(evaluate(*args, state=None if state is None else idx[state],
                                    temperature=temperature, populations=weights, **options))
        return np.asarray(results)

    def expectation(self, operator, state=None, order="energy", *, temperature=None, populations=None):
        """Evaluate the expectation value of an operator at each sweep point.

        Parameters
        ----------
        operator : Operator
            Operator in the same basis as the state.
        state : int, optional
            State or branch index in the selected order, starting at zero.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Normalized occupations [state] shared across the sweep or [point,
            ..., state] in the selected order.

        Returns
        -------
        ndarray
            Mean Σₙ pₙ ⟨n∣O∣n⟩ in the units of O. Each input distribution gives
            one value. The first axis indexes sweep points.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        """
        return self._averages("expectation", (operator,), state, order, temperature, populations)

    def magnetic_moment(self, state=0, site=None, order="energy"):
        """Calculate the magnetic moment of an eigenstate at each sweep point.

        Parameters
        ----------
        state : int, optional
            State or branch index in the selected order, starting at zero.
        site : str or QuantumObject, optional
            Site name or handle. Omit to sum the moments of all sites.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Local or total moment in μB with Cartesian components on the last
            axis. The first axis indexes sweep points.
        """
        return self.magnetization(state=state, site=site, order=order)

    def magnetization(self, *, state=None, temperature=None, populations=None, site=None, order="energy"):
        """Average the magnetic moment over the chosen spin populations at each sweep point.

        Parameters
        ----------
        state : int, optional
            State or branch index in the selected order, starting at zero.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Normalized occupations [state] shared across the sweep or [point,
            ..., state] in the selected order.
        site : str or QuantumObject, optional
            Site name or handle. Omit to sum the moments of all sites.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Moment in μB per site or system, with x, y and z on the last axis. A
            bias series gives one vector per bias. The first axis indexes sweep
            points.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        Electronic moments use −g⟨S⟩ in μB. Orbital and total electronic moments
        follow the same sign convention. Nuclear moments use +g⟨I⟩ μN/μB.
        """
        return self._averages("magnetization", (), state, order, temperature, populations, site=site)

    def correlation(self, first, second, state=None, *, component=None, connected=False,
                    temperature=None, populations=None, order="energy"):
        """Calculate the spin correlation between two sites at each sweep point.

        Parameters
        ----------
        first : str or QuantumObject
            First site of the interacting pair.
        second : str or QuantumObject
            Second site, distinct from the first.
        state : int, optional
            State or branch index in the selected order, starting at zero.
        component : str, optional
            Cartesian pair such as 'xz' for S₁(x) S₂(z). Omit for the scalar
            product.
        connected : bool, optional
            Subtract the product of the two mean projections for each component.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Normalized occupations [state] shared across the sweep or [point,
            ..., state] in the selected order.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Scalar product ⟨S₁ · S₂⟩ or the selected Cartesian correlation in
            units of ħ² for each preparation. The first axis indexes sweep
            points.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        """
        return self._averages("correlation", (first, second), state, order, temperature,
                              populations, component=component, connected=connected)

    def total_spin(self, state=None, *, squared=False, temperature=None, populations=None, order="energy"):
        """Infer the effective total electronic spin from its second moment at each sweep point.

        Parameters
        ----------
        state : int, optional
            State or branch index in the selected order, starting at zero.
        squared : bool, optional
            Return ⟨S²⟩ in units of ħ² when true. Otherwise return the effective
            spin quantum number.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Normalized occupations [state] shared across the sweep or [point,
            ..., state] in the selected order.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            S_eff satisfying S_eff(S_eff + 1) = ⟨(Σᵢ Sᵢ)²⟩, or the second moment
            itself. The first axis indexes sweep points.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        Anisotropy can mix multiplets, so S_eff may lie between allowed spin
        quantum numbers.
        """
        return self._averages("total_spin", (), state, order, temperature, populations, squared=squared)

    def multiplet_weights(self, state=None, *, temperature=None, populations=None, order="energy"):
        """Project the electronic spins onto total-spin multiplets at each sweep point.

        Parameters
        ----------
        state : int, optional
            State or branch index in the selected order, starting at zero.
        temperature : float or Parameter, optional
            Absolute temperature in K. Use a positive value.
        populations : array_like, optional
            Normalized occupations [state] shared across the sweep or [point,
            ..., state] in the selected order.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        dict of float to ndarray
            Probability for each total spin S, summed over its magnetic
            projections and all copies of that multiplet. Each array starts with
            the sweep coordinate axis.

        Notes
        -----
        Choose exactly one of state, temperature or populations. Population
        arrays describe incoherent mixtures diagonal in the energy basis.
        """
        rows = self._averages("multiplet_weights", (), state, order, temperature, populations)
        return {spin: np.array([row[spin] for row in rows]) for spin in rows[0]}

    def transition_strength(self, operator, i=None, f=None, order="energy"):
        """Sum the three Cartesian transition strengths at each sweep point.

        Parameters
        ----------
        operator : OperatorVector
            Three Cartesian operators in the system basis, e.g. the spin on one
            site.
        i : int, optional
            Initial state. Supply together with f.
        f : int, optional
            Final state. Supply together with i.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Sum of ∣⟨f∣Oₐ∣i⟩∣² over x, y and z. Omit both indices for the full
            matrix with final and initial states on the last two axes. The first
            axis indexes sweep points.
        """
        if i is None and f is None:
            return np.array([p.transition_strength(operator)[np.ix_(idx, idx)]
                             for p, idx in zip(self._points, self._indices(order))])
        if i is None or f is None:
            raise ValueError("Supply both i and f or neither")
        return sum(self.transition_probability(operator.component(a), i, f, order)
                   for a in "xyz")

    def thermal_populations(self, temperature, order="energy"):
        """Calculate the equilibrium occupations at each sweep point.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        order : {'energy', 'tracked'}, optional
            Sort by increasing energy at each point or follow branches from the
            first point. Call ``track_states()`` before selecting tracked order.

        Returns
        -------
        ndarray
            Boltzmann probabilities proportional to exp(−Eₙ/kBT), normalized
            over the state axis. The first axis indexes sweep points.
        """
        return np.array([p.thermal_populations(temperature)[idx]
                         for p, idx in zip(self._points, self._indices(order))])

    def partition_function(self, temperature, *, log=False):
        """Calculate the canonical partition function at each sweep point.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        log : bool, optional
            Return ln Z to avoid overflow at low temperature.

        Returns
        -------
        ndarray
            Dimensionless sum Z of Boltzmann factors or its natural logarithm.
            The energy zero is that of the Hamiltonian. The first axis indexes
            sweep points.
        """
        return np.array([p.partition_function(temperature, log=log) for p in self])

    def internal_energy(self, temperature, unit="eV"):
        """Average the energy over the canonical ensemble at each sweep point.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        ndarray
            Mean energy Σₙ pₙ Eₙ in the requested unit. The first axis indexes
            sweep points.
        """
        return np.array([p.internal_energy(temperature, unit) for p in self])

    def free_energy(self, temperature, unit="eV"):
        """Calculate the Helmholtz free energy at each sweep point.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        ndarray
            Free energy −kBT ln Z in the requested unit, including constant
            energy offsets. The first axis indexes sweep points.
        """
        return np.array([p.free_energy(temperature, unit) for p in self])

    def heat_capacity(self, temperature):
        """Calculate the heat capacity at fixed magnetic field at each sweep point.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.

        Returns
        -------
        ndarray
            Energy variance divided by kB T² in eV/K per system. The first axis
            indexes sweep points.
        """
        return np.array([p.heat_capacity(temperature) for p in self])

    def entropy(self, temperature):
        """Calculate the thermodynamic entropy at each sweep point.

        Parameters
        ----------
        temperature : float or Parameter
            Absolute temperature in K. Use a positive value.

        Returns
        -------
        ndarray
            Entropy −kB Σₙ pₙ ln pₙ in eV/K per system. The first axis indexes
            sweep points.
        """
        return np.array([p.entropy(temperature) for p in self])

    def susceptibility(self, temperature, step=1e-5):
        """Calculate the equilibrium response to a uniform magnetic field at each sweep point.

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
            and field components. The first axis indexes sweep points.

        Notes
        -----
        Apply positive and negative Zeeman perturbations along each laboratory
        axis. Recalculate the eigenvectors and thermal populations at fixed
        temperature, holding other couplings fixed.
        """
        return np.array([p.susceptibility(temperature, step) for p in self])

    def summary(self):
        """Describe the sweep coordinate and state tracking.

        Returns
        -------
        str
            Range, unit, point count, Hilbert-space dimension and tracking
            status.
        """
        return (
            f"{self.name}: {self.values[0]:g} to {self.values[-1]:g} {self.unit}, "
            f"{len(self.values)} points, {self._points[0].basis.dim} states, "
            f"tracked={self.tracking is not None}"
        )


def run(system, parameter, values, apply=None):
    """Diagonalize the system along a single parameter axis.

    Parameters
    ----------
    system : QuantumSystem
        Spin system that supplies the Hamiltonian and site operators.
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
    values = np.asarray(list(values), float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite one-dimensional sweep")
    working = system
    if apply is not None:
        memo = {id(parameter): parameter}
        if system._ham is not None:
            memo[id(system._ham)] = None
        working = deepcopy(system, memo)
    original, basis = parameter.value, system.basis
    points = []
    try:
        for v in values:
            parameter.set(v)
            if apply is not None:
                apply(working, v)
            if working.basis != basis:
                raise ValueError("Sweeps require a fixed product basis")
            working.diagonalize()
            points.append(working._sol)
    finally:
        parameter.set(original)
        system._dirty = True
    return SweepResult(parameter, values, points)
