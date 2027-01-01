"""Second-order spin-assisted tunneling. Indices [f,i] denote i -> f.

Ternes, doi:10.1088/1367-2630/17/6/063016: electron spin factors (A.1),
local spin elements (A.2), transition intensities (A.3), rates (28)-(29)
and (35)-(36), populations (39)-(40), and current (41).
Energies are in eV, sample bias in V, conductances in S, rates in 1/s.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from scipy.sparse.csgraph import connected_components

from .core import constants
from .core.spaces import PauliMatrices
from .core.observables import readonly
from .core.units import convert, resolve

__all__ = ["STSSpectrum", "TunnelJunction"]


def _window(x, kT):
    """Integrated Fermi window F(x)=x/[1-exp(-x/kT)] in eV, with F(0)=kT."""
    magnitude = np.abs(x)
    denominator = -np.expm1(-magnitude / kT)
    forward = np.divide(
        magnitude, denominator, where=magnitude > 0, out=np.full_like(x, kT)
    )
    # Detailed balance F(-x) = exp(-x/kT) F(x) avoids overflow for uphill jumps.
    return np.where(x >= 0, forward, forward * np.exp(-magnitude / kT))


def _reservoir_ensemble(polarization, pauli):
    """Return DOS weights and spinors for Ternes (A.1), using per-spin DOS units."""
    p = np.asarray(polarization, float)
    if p.shape != (3,) or not np.isfinite(p).all() or np.linalg.norm(p) > 1 + 1e-14:
        raise ValueError("Polarization must be a finite vector of length at most one")
    sigma_x, sigma_y, sigma_z = pauli
    dos = np.eye(2) + p[0] * sigma_x + p[1] * sigma_y + p[2] * sigma_z
    weights, spinors = np.linalg.eigh(dos)
    return np.maximum(weights, 0), spinors


def _electron_elements(source, destination, pauli):
    """Ternes (A.1): xi_a = sqrt(lambda_out lambda_in) <out|sigma_a|in>.

    Each returned 2x2 matrix has outgoing spin along rows and incoming spin
    along columns. The fourth electron operator is the identity.
    """
    incoming, in_spinors = source
    outgoing, out_spinors = destination
    weight = np.sqrt(outgoing[:, None] * incoming[None, :])
    return tuple(
        weight * (out_spinors.conj().T @ op @ in_spinors) for op in (*pauli, np.eye(2))
    )


def _intensity(Xi, xi, u):
    """Ternes (A.3): sum over independent electron spin pairs after squaring."""
    xi_x, xi_y, xi_z, xi_I = xi
    Sx, Sy, Sz = Xi  # Each element [f,i] comes from (A.2).
    intensity = np.zeros(Sx.shape, dtype=float)
    diagonal = np.diag_indices_from(intensity)
    for out_spin, in_spin in np.ndindex(2, 2):
        pair = (out_spin, in_spin)
        amplitude = (xi_x[pair] * Sx + xi_y[pair] * Sy + xi_z[pair] * Sz) / 2
        amplitude[diagonal] += u * xi_I[pair]
        intensity += np.abs(amplitude) ** 2
    return intensity


def _site_values(system, values):
    """Resolve site handles or names to unique registered names and values."""
    result = {}
    for site, value in values.items():
        name = getattr(site, "name", site)
        if name not in system.objects or (
            not isinstance(site, str) and system[name] is not site
        ):
            raise ValueError(f"Unknown site {name!r}")
        if name in result:
            raise ValueError(f"Duplicate site {name!r}")
        result[name] = value
    return result


def _channel(rates, channel):
    """Select a directed rate matrix or sum the three physical channels."""
    if channel == "total":
        return sum(rates.values())
    if channel not in rates:
        raise ValueError("Choose ts (tip to sample), st, ss, or total")
    return rates[channel]


def _stationary_populations(rates):
    """Solve L p = 0 subject to sum(p) = 1 (Ternes, Eqs. 39-40).

    For f != i, L[f,i] = R[f,i]. The diagonal is minus the total escape
    rate, so each column sums to zero.
    """
    generator = _channel(rates, "total")
    # Stationarity is unique when exactly one communicating class
    # has no outgoing transitions (including zero-temperature underflow).
    n_classes, labels = connected_components(generator.T > 0, connection="strong")
    f, i = np.nonzero(generator)
    open_classes = np.unique(labels[i][labels[i] != labels[f]])
    if n_classes - len(open_classes) != 1:
        raise ValueError("No unique steady state at this bias")
    np.fill_diagonal(generator, 0)
    np.fill_diagonal(generator, -generator.sum(axis=0))
    # Replace one redundant balance equation with sum(p)=1.
    generator[-1] = 1
    rhs = np.zeros(len(generator))
    rhs[-1] = 1
    try:
        p = np.linalg.solve(generator, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("No unique steady state at this bias") from exc
    return p


@dataclass(frozen=True)
class STSSpectrum:
    """Store the results of a tunneling spectrum in sample-bias order.

    Parameters
    ----------
    bias : ndarray
        Sample voltages in the specified unit.
    unit : str
        Sample bias unit, e.g. 'mV' or 'V'.
    current : ndarray
        Net tunneling current in A at each bias.
    dIdV : ndarray
        Numerical derivative of current with respect to voltage in S.
    populations : ndarray
        Occupation probabilities [bias, eigenstate] in energy order.
    _rates : dict or None, optional
        Stored rate arrays by channel in s⁻¹ when requested.
    """

    bias: np.ndarray
    unit: str
    current: np.ndarray
    dIdV: np.ndarray
    populations: np.ndarray
    _rates: dict | None = field(repr=False)

    def plot(
        self,
        quantity="dIdV",
        *,
        states=None,
        transitions=None,
        channel="total",
        **options,
    ):
        """Plot a tunneling observable against the sample bias.

        Parameters
        ----------
        quantity : {'dIdV', 'current', 'populations', 'rates'}, optional
            Plot conductance in S, current in A, occupation probabilities or
            rates in s⁻¹.
        states : sequence of int, optional
            Eigenstates for a population plot. Defaults to all states.
        transitions : sequence of (int, int), optional
            Directed (i, f) pairs required for a rate plot. Store rates when
            calculating the spectrum.
        channel : {'total', 'ts', 'st', 'ss'}, optional
            Choose all channels, tip to sample, sample to tip, or scattering
            within the substrate.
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

        options.setdefault("xlabel", f"Sample bias ({self.unit})")
        if states is not None and quantity != "populations":
            raise ValueError("states selects population curves")
        if transitions is not None and quantity != "rates":
            raise ValueError("transitions selects rate curves")
        if quantity in ("dIdV", "current"):
            data = getattr(self, quantity)
            ylabel = "dI/dV (S)" if quantity == "dIdV" else "Current (A)"
        elif quantity == "populations":
            ids = plotting._states(states, self.populations.shape[1])
            data = self.populations[:, ids]
            options.setdefault("labels", [f"State {i}" for i in ids])
            options.setdefault("keys", ids)
            ylabel = "Population"
        elif quantity == "rates":
            rates = self.rates(channel)
            if transitions is None:
                raise ValueError("Select directed rates with transitions=[(i, f), ...]")
            pairs = [
                tuple(plotting._states(pair, rates.shape[1])) for pair in transitions
            ]
            if not pairs or any(len(pair) != 2 for pair in pairs):
                raise ValueError("Provide at least one (i,f) pair")
            data = np.column_stack([rates[:, f, i] for i, f in pairs])
            options.setdefault("labels", [f"{i} -> {f}" for i, f in pairs])
            options.setdefault("keys", pairs)
            ylabel = f"{channel.upper()} rate (1/s)"
        else:
            raise ValueError("Choose dIdV, current, populations, or rates")
        options.setdefault("ylabel", ylabel)
        return plotting.lines(self.bias, data, **options)

    def rates(self, channel="total"):
        """Read the scattering rates retained by the spectrum calculation.

        Parameters
        ----------
        channel : {'total', 'ts', 'st', 'ss'}, optional
            Choose all channels, tip to sample, sample to tip, or scattering
            within the substrate.

        Returns
        -------
        ndarray
            Rate in s⁻¹ at [bias, f, i] for each transition from i to f.

        Notes
        -----
        Call ``spectrum(..., store_rates=True)`` to retain these data.
        """
        if self._rates is None:
            raise ValueError(
                "Calculate the spectrum with store_rates=True to retain rates"
            )
        return _channel(self._rates, channel)


class TunnelJunction:
    """Calculate second-order spin-assisted tunneling between a tip and a substrate.

    Parameters
    ----------
    system : QuantumSystem
        Spin system that supplies the Hamiltonian and site operators.
    probe : str, QuantumObject or mapping
        Probed site or mapping from sites to nonnegative fractions of the
        tunneling conductance that sum to one.
    G_st : float or Parameter
        Total reference conductance between tip and sample in S, including
        the bypass channel.
    G_ss : float, Parameter or mapping, optional
        Substrate scattering conductance in S for each site. A scalar
        applies to a single probed site. Use a mapping to include relaxation
        at other sites.
    temperature : float or Parameter, optional
        Absolute temperature in K. Use a positive value.
    b0 : float, optional
        Fraction of G_st that bypasses spin scattering, between zero and
        one. It adds the current b0 G_st V.
    u : float or mapping, optional
        Real dimensionless potential scattering amplitude relative to
        exchange. It interferes with elastic spin scattering. Unlisted sites
        use zero.
    p_tip : array_like, optional
        Tip polarization (x, y, z) in laboratory axes, with magnitude at
        most one.
    p_sub : array_like, optional
        Substrate polarization in the same frame and normalization. Zero
        denotes an unpolarized reservoir.

    Notes
    -----
    Positive sample bias favors electron transfer from tip to sample.
    SpinForge adds contributions from different sites as intensities.
    At each probed site it divides the ST and TS intensities by that site's
    elastic ST intensity in state 0. For SS it uses the probe-weighted mean
    of those reference intensities. A vanishing reference prevents calibration.
    For a degenerate ground state this convention depends on the eigenbasis.

    The spin matrix elements follow Ternes, Eqs. (A.1)–(A.3)
    (doi:10.1088/1367-2630/17/6/063016). The conductance prefactors follow
    the supplement to Loth et al. (doi:10.1038/nphys1616).

    Examples
    --------
    >>> import spinforge as sf
    >>> system = sf.QuantumSystem()
    >>> atom = system.add("A", S=0.5)
    >>> system.field = (0, 0, 2)
    >>> junction = sf.TunnelJunction(system, probe=atom, G_st=12e-9, G_ss=40e-9)
    >>> result = junction.spectrum([-1, 0, 1], unit="mV", store_rates=True)
    >>> result.rates("ts").shape
    (3, 2, 2)
    """

    def __init__(
        self,
        system,
        *,
        probe,
        G_st,
        G_ss=0,
        temperature=1.0,
        b0=0.0,
        u=0.0,
        p_tip=(0, 0, 0),
        p_sub=(0, 0, 0),
    ):
        """Bind the junction to a live system. Re-evaluate it at each calculation."""
        self.system = system
        self.probe = _site_values(
            system, probe if isinstance(probe, Mapping) else {probe: 1}
        )
        self.G_st = G_st
        self.G_ss = G_ss
        self.temperature = temperature
        self.b0 = b0
        self.u = u
        self.p_tip = p_tip
        self.p_sub = p_sub

    def _parameters(self):
        """Resolve the current site mappings and convert conductances and temperature to solver units."""
        weights = _site_values(self.system, self.probe)
        if any(not np.isfinite(w) or w < 0 for w in weights.values()) or not np.isclose(
            sum(weights.values()), 1, atol=1e-12, rtol=0
        ):
            raise ValueError("Probe fractions must be nonnegative and sum to one")
        weights = {name: w for name, w in weights.items() if w > 0}
        if isinstance(self.G_ss, Mapping):
            substrate = _site_values(self.system, self.G_ss)
        elif len(weights) == 1:
            substrate = {next(iter(weights)): self.G_ss}
        elif resolve(self.G_ss, "S") == 0:
            substrate = {}
        else:
            raise ValueError("Specify G_ss by site for a multisite probe")

        substrate = {name: float(resolve(g, "S")) for name, g in substrate.items()}
        g = float(resolve(self.G_st, "S"))
        kT = float(resolve(self.temperature, "K")) * constants.K_B
        if not np.isfinite(kT) or kT <= 0 or not 0 <= self.b0 <= 1:
            raise ValueError("Temperature must be positive and b0 must lie in [0,1]")
        if any(not np.isfinite(v) or v < 0 for v in [g, *substrate.values()]):
            raise ValueError("Conductances must be finite and nonnegative")
        potentials = (
            _site_values(self.system, self.u) if isinstance(self.u, Mapping) else None
        )
        return weights, substrate, potentials, g, kT

    def _transition_conductances(self):
        """Return energies, channel conductances C_fi [S], kBT [eV], and bypass [S].

        Conductance convention: Loth et al., doi:10.1038/nphys1616, Supplement.
        For site n, P0_n = W_st[n,0,0]. With w_n the probe fraction,
        C_st = (1-b0) G_st sum_n w_n W_st[n]/P0_n (likewise for TS).
        C_ss = sum_n G_ss[n] W_ss[n] / sum_n w_n P0_n.
        The weighted SS reference is SpinForge's multisite convention.
        """
        weights, substrate, potentials, g, kT = self._parameters()
        pauli = np.stack([PauliMatrices().operator(axis).matrix for axis in "xyz"])
        tip = _reservoir_ensemble(self.p_tip, pauli)
        sample = _reservoir_ensemble(self.p_sub, pauli)

        xi_st = _electron_elements(sample, tip, pauli)
        xi_ts = _electron_elements(tip, sample, pauli)
        xi_ss = _electron_elements(sample, sample, pauli)

        energies = self.system.energies()
        shape = (len(energies), len(energies))
        conductance = {key: np.zeros(shape) for key in ("ts", "st", "ss")}
        reference = 0.0
        G_interacting = (1 - self.b0) * g
        if not G_interacting and not any(substrate.values()):
            return energies, conductance, kT, self.b0 * g
        sites = weights.keys() | {name for name, G_ss in substrate.items() if G_ss}
        for name in sorted(sites):
            u = float(self.u if potentials is None else potentials.get(name, 0))
            if not np.isfinite(u):
                raise ValueError("u must be finite")
            # Ternes (A.2): Xi_a[f,i] = <f|S_a|i> in the system eigenbasis.
            site = self.system[name]
            spin = site.S if "S" in site.families else site.J
            Xi = tuple(
                self.system.operator_in_eigenbasis(spin.component(a)).matrix
                for a in "xyz"
            )
            st = _intensity(Xi, xi_st, u)
            if name in weights:
                elastic = st[0, 0]
                reference += weights[name] * elastic
                if G_interacting:
                    if elastic <= 0:
                        raise ValueError(
                            f"Ground-state elastic reference vanishes at {name}"
                        )
                    scale = G_interacting * weights[name] / elastic
                    conductance["st"] += scale * st
                    conductance["ts"] += scale * _intensity(Xi, xi_ts, u)
            if substrate.get(name, 0):
                conductance["ss"] += substrate[name] * _intensity(Xi, xi_ss, u)
        if any(substrate.values()):
            if reference <= 0:
                raise ValueError(
                    "Substrate calibration needs a nonzero probe reference"
                )
            conductance["ss"] /= reference
        np.fill_diagonal(conductance["ss"], 0)
        return energies, conductance, kT, self.b0 * g

    @staticmethod
    def _rates(volts, delta, conductance, kT):
        """Return R[f,i] in inverse seconds (Ternes, Eqs. 28-29 and 36)."""
        # Ternes (36): R_fi = (C_fi/e) F(x), F(x)=x/[1-exp(-x/kBT)].
        # With energies in eV, the numerical bias energy equals the voltage in V.
        F_ts = _window(+volts - delta, kT)
        F_st = _window(-volts - delta, kT)
        F_ss = _window(-delta, kT)
        e = constants.E_CHARGE
        rates = {
            "ts": conductance["ts"] * F_ts / e,
            "st": conductance["st"] * F_st / e,
            "ss": conductance["ss"] * F_ss / e,
        }
        return rates

    def rates(self, bias, *, unit="mV", channel="total"):
        """Calculate electron scattering rates at one sample bias.

        Parameters
        ----------
        bias : float
            Sample voltage relative to the tip.
        unit : str, optional
            Sample bias unit, e.g. 'mV' or 'V'.
        channel : {'total', 'ts', 'st', 'ss'}, optional
            Choose all channels, tip to sample, sample to tip, or scattering
            within the substrate.

        Returns
        -------
        ndarray
            Rates [f, i] in s⁻¹. TS and ST include elastic events on the
            diagonal. SS contains only state-changing events.

        Notes
        -----
        The available energies for TS, ST and SS are eV − ΔE, −eV − ΔE and −ΔE,
        respectively, with ΔE = E_f − E_i. See Ternes, Eqs. (28), (29) and (36).
        """
        volts = convert(bias, unit, "V")
        if volts.ndim or not np.isfinite(volts):
            raise ValueError("Supply a single finite bias")
        energies, conductance, kT, _ = self._transition_conductances()
        rates = self._rates(
            volts, np.subtract.outer(energies, energies), conductance, kT
        )
        return _channel(rates, channel)

    def spectrum(self, bias, *, unit="mV", populations="thermal", store_rates=False):
        """Calculate the tunneling current, differential conductance and state populations.

        Parameters
        ----------
        bias : float or array_like
            One finite sample voltage or a nonempty one-dimensional voltage
            grid.
        unit : str, optional
            Sample bias unit, e.g. 'mV' or 'V'.
        populations : {'thermal', 'steady_state'}, optional
            Use equilibrium Boltzmann weights or solve the stationary rate
            equation at each voltage. The latter requires a unique stationary
            distribution.
        store_rates : bool, optional
            Retain the TS, ST and SS matrices at every requested voltage for
            later access with rates().

        Returns
        -------
        STSSpectrum
            Current in A, differential conductance in S, occupations and
            optionally rates in the original bias order, including repeated
            voltages.

        Notes
        -----
        At each bias, sum the population-weighted TS minus ST electron flux
        and add the bypass current. SS scattering affects the stationary
        occupations. See Ternes, Eqs. (39)–(41).

        Differentiate the full current numerically on the sorted distinct voltages
        using one-sided differences at the endpoints. For one distinct voltage,
        evaluate two additional currents at a half-step of 0.001 kBT/e or
        16 floating-point spacings, whichever is larger.
        """
        bias = np.atleast_1d(np.asarray(bias, float))
        volts = convert(bias, unit, "V")
        if volts.ndim != 1 or not volts.size or not np.isfinite(volts).all():
            raise ValueError("Bias must be a finite nonempty scalar or vector")
        if populations not in ("thermal", "steady_state"):
            raise ValueError("Choose thermal or steady_state populations")
        energies, conductance, kT, background = self._transition_conductances()
        delta = energies[:, None] - energies[None, :]  # Delta[f,i] = E_f - E_i
        thermal = self.system.thermal_populations(self.temperature)
        grid, output = np.unique(volts, return_inverse=True)
        if len(grid) == 1:
            v = grid[0]
            step = max(0.001 * kT, 16 * abs(np.spacing(v)))
            grid = np.array([v - step, v, v + step])
            output.fill(1)

        occupations = np.empty((len(grid), len(energies)))
        current = np.empty_like(grid)
        saved = {key: [] for key in conductance} if store_rates else None
        for index, v in enumerate(grid):
            rates = self._rates(v, delta, conductance, kT)
            p = thermal if populations == "thermal" else _stationary_populations(rates)
            occupations[index] = p
            # Ternes Eq. (41) with the calibrated parallel background conductance.
            electron_flux = (rates["ts"] - rates["st"]).sum(axis=0)
            current[index] = constants.E_CHARGE * (electron_flux @ p) + background * v
            if saved is not None:
                for key in saved:
                    saved[key].append(rates[key])

        didv = np.gradient(current, grid)  # A/V = S
        if saved is not None:
            saved = {
                key: readonly(np.asarray(values)[output])
                for key, values in saved.items()
            }
        return STSSpectrum(
            readonly(bias),
            unit,
            readonly(current[output]),
            readonly(didv[output]),
            readonly(occupations[output]),
            saved,
        )
