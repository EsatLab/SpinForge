"""Unit conversion and named scalar parameters with persistent working units."""

import numpy as np
from . import constants

__all__ = ["convert", "Parameter", "resolve"]

_UNITS = {}
for group, factors in {
    "energy": {
        "eV": 1,
        "meV": 1e-3,
        "ueV": 1e-6,
        "neV": 1e-9,
        "J": 1 / constants.E_CHARGE,
    },
    "voltage": {"V": 1, "mV": 1e-3, "uV": 1e-6},
    "conductance": {"S": 1, "mS": 1e-3, "uS": 1e-6, "nS": 1e-9, "pS": 1e-12},
    "field": {"T": 1, "mT": 1e-3, "uT": 1e-6},
    "temperature": {"K": 1, "mK": 1e-3},
    "frequency": {"Hz": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9},
    "angle": {"rad": 1, "deg": np.pi / 180},
    "length": {"m": 1, "nm": 1e-9, "Å": 1e-10},
    "dimensionless": {"": 1, "1": 1},
}.items():
    _UNITS.update({unit: (group, scale) for unit, scale in factors.items()})


def convert(value, from_unit, to_unit):
    """Convert physical quantities between units of the same dimension.

    Parameters
    ----------
    value : array_like
        Magnitude or array of magnitudes.
    from_unit : str
        Unit of the input.
    to_unit : str
        Target unit in the same physical dimension.

    Returns
    -------
    float or ndarray
        Converted magnitude with the input shape.

    Notes
    -----
    Supported groups include energy (eV, meV, ueV, neV, J), voltage (V, mV,
    uV), conductance (S, mS, uS, nS, pS), field (T, mT, uT), temperature (K,
    mK), frequency (Hz, kHz, MHz, GHz), angle (deg, rad), length (m, nm) and
    dimensionless quantities.
    """
    units = [
        u.strip().replace("µ", "u").replace("μ", "u") for u in (from_unit, to_unit)
    ]
    try:
        (source, a), (target, b) = [_UNITS[u] for u in units]
    except KeyError as exc:
        raise ValueError(f"Unknown unit {exc.args[0]!r}") from exc
    if source != target:
        raise ValueError(f"Incompatible units: {from_unit!r}, {to_unit!r}")
    return np.asarray(value, dtype=float) * (a / b)


class Parameter:
    """Bind a scalar physical quantity to one or more model terms.

    Parameters
    ----------
    name : str
        Label for summaries and sweep axes.
    value : float
        Initial finite value in the working unit.
    unit : str, optional
        Working unit for assignments and sweeps. The empty string denotes a
        dimensionless parameter.
    bounds : pair of float, optional
        Inclusive lower and upper limits in the working unit.
    """

    def __init__(self, name, value, unit="", bounds=None):
        """Validate the initial value and bounds in the stated working unit."""
        self.name = name
        self._unit = unit
        self.bounds = None if bounds is None else tuple(bounds)
        if self.bounds is not None and (
            len(self.bounds) != 2 or not self.bounds[0] <= self.bounds[1]
        ):
            raise ValueError("Expected ordered lower and upper bounds")
        self.set(value)

    @property
    def unit(self):
        """Read the working unit.

        Returns
        -------
        str
            Unit used for bare assignments and sweep coordinates.
        """
        return self._unit

    @property
    def value(self):
        """Read the current parameter value.

        Returns
        -------
        float
            Magnitude in the working unit.
        """
        return self._value

    def set(self, value, unit=None):
        """Convert and assign a new value within the parameter bounds.

        Parameters
        ----------
        value : float
            New finite magnitude.
        unit : str, optional
            Unit of the supplied value. Omit to use the working unit.

        Returns
        -------
        None
        """
        v = float(convert(value, self.unit if unit is None else unit, self.unit))
        if (
            not np.isfinite(v)
            or self.bounds is not None
            and not self.bounds[0] <= v <= self.bounds[1]
        ):
            raise ValueError(f"Invalid value for {self.name}: {v} {self.unit}")
        self._value = v

    def as_unit(self, unit):
        """Convert the current value without modifying the parameter.

        Parameters
        ----------
        unit : str
            Unit compatible with the working unit.

        Returns
        -------
        float
            Magnitude in the requested unit.
        """
        return float(convert(self.value, self.unit, unit))

    def summary(self):
        """Format the parameter for display.

        Returns
        -------
        str
            Name, current value and working unit.
        """
        return f"{self.name} = {self.value:g} {self.unit}".rstrip()


def resolve(value, unit, default=None):
    """Read a parameter or convert bare values to a common unit.

    Parameters
    ----------
    value : Parameter or array_like
        Bound quantity or bare numerical values.
    unit : str
        Target unit.
    default : str, optional
        Input unit for bare values. Defaults to the target unit.

    Returns
    -------
    float or ndarray
        Magnitude in the target unit.
    """
    if isinstance(value, Parameter):
        return value.as_unit(unit)
    return convert(value, unit if default is None else default, unit)
