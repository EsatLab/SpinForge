"""Named sites and their local and embedded angular-momentum operators."""

from functools import cached_property
import numpy as np
from .constants import MU_B, MU_N
from .anisotropy import Anisotropy
from .basis import LocalBasis
from .operators import Operator, OperatorVector
from .spaces import (
    Spin,
    Orbital,
    TotalAngularMomentum,
    SpinOrbital,
    SpinNuclear,
    SpinOrbitalNuclear,
)
from .units import resolve

__all__ = ["vector", "tensor3", "LocalOperators", "QuantumObject"]


def vector(values, unit):
    """Validate three Cartesian components and preserve parameter bindings.

    Parameters
    ----------
    values : sequence
        Three finite scalar quantities.
    unit : str
        Unit used to check compatibility.

    Returns
    -------
    tuple
        Three input values or Parameter objects.
    """
    values = tuple(values)
    if len(values) != 3 or not all(np.isfinite(resolve(v, unit)) for v in values):
        raise ValueError(f"Expected three finite Cartesian components in {unit}")
    return values


def tensor3(value):
    """Express a scalar or diagonal coupling as a Cartesian tensor.

    Parameters
    ----------
    value : array_like
        Scalar, diagonal triple or full 3 × 3 matrix.

    Returns
    -------
    ndarray
        Read-only real matrix of shape (3, 3).
    """
    a = np.array(value, dtype=float, copy=True)
    if a.ndim == 0:
        a = float(a) * np.eye(3)
    elif a.shape == (3,):
        a = np.diag(a)
    if a.shape != (3, 3) or not np.isfinite(a).all():
        raise ValueError("Expected a finite scalar, triple or 3x3 tensor")
    a.setflags(write=False)
    return a


class LocalOperators:
    """Access the angular momentum matrices of an isolated site.

    Parameters
    ----------
    site : QuantumObject
        Site that defines the local basis.
    """

    def __init__(self, site):
        """Bind the operator lookup to a site."""
        self.site = site

    def __getattr__(self, name):
        """Resolve a local S, L, I, J or F vector."""
        if name not in ("S", "L", "I", "J", "F"):
            raise AttributeError(name)
        return self.site._angular(name, local=True)


class QuantumObject:
    """Define the local angular momenta and magnetic environment of one site.

    Parameters
    ----------
    name : str
        Unique site name in the product basis.
    S : float, optional
        Electronic spin quantum number, integer or half-integer.
    L : float, optional
        Orbital angular momentum quantum number.
    I : float, optional
        Nuclear spin quantum number.
    J : float, optional
        Total electronic angular momentum quantum number.
    space : HilbertSpace, optional
        Explicit local space in place of the quantum numbers.
    g : float or array_like, optional
        Override the g factor of a site with one independent angular
        momentum.
    spin_g : float or array_like, optional
        Electronic spin g factor, default 2.
    orbital_g : float or array_like, optional
        Orbital g factor, default 1.
    nuclear_g : float or array_like, optional
        Nuclear g factor in the nuclear magneton convention, default
        5.5856946893.
    lande_g : float or array_like, optional
        Landé factor for a J multiplet, default 2.
    position : sequence of length 3, optional
        Cartesian position in metres or length parameters for dipolar
        coupling.
    anisotropy : Anisotropy or array_like, optional
        Single-ion anisotropy or a symmetric 3 × 3 energy tensor in eV.
    local_field : sequence of length 3, optional
        Additional laboratory field in T or field parameters. Defaults to
        zero.

    Notes
    -----
    Use one angular momentum S, L or J, or combine L and S, S and I,
    or L, S and I. The Zeeman energy uses +μB BᵀgS for an electronic spin
    and −μN BᵀgI for a nucleus. Each g factor accepts a scalar, a diagonal
    triple or a real 3 × 3 tensor in the laboratory frame.

    For a site in a system, ``site.S.z`` acts on the entire product space.
    Use ``site.local.S.z`` to examine the single-site matrix.
    """

    def __init__(
        self,
        name,
        *,
        S=None,
        L=None,
        I=None,
        J=None,
        space=None,
        g=None,
        spin_g=2.0,
        orbital_g=1.0,
        nuclear_g=5.5856946893,
        lande_g=2.0,
        position=None,
        anisotropy=None,
        local_field=(0, 0, 0),
    ):
        """Create an independent site that can be inserted with system.add(site)."""
        numbers = {k: v for k, v in zip("LSIJ", (L, S, I, J)) if v is not None}
        factories = {
            "S": Spin,
            "L": Orbital,
            "J": TotalAngularMomentum,
            "LS": SpinOrbital,
            "SI": SpinNuclear,
            "LSI": SpinOrbitalNuclear,
        }
        if space is None:
            if "".join(numbers) not in factories or any(
                v < 0 or not float(2 * v).is_integer() for v in numbers.values()
            ):
                raise ValueError("Specify valid quantum numbers S, L, J, LS, SI or LSI")
            space = factories["".join(numbers)](*numbers.values())
        elif numbers:
            raise ValueError("Provide space or quantum numbers")
        self._name, self._space, self._system = name, space, None
        self._operators = {}
        self.spin_g, self.orbital_g = spin_g, orbital_g
        self.nuclear_g, self.lande_g = nuclear_g, lande_g
        if g is not None:
            self.g = g
        self.local_field, self.position, self.anisotropy = (
            local_field,
            position,
            anisotropy,
        )

    def __setattr__(self, name, value):
        """Normalize physical inputs and invalidate an attached system on assignment."""
        if name in ("S", "I", "L", "J", "F", "space", "local", "families"):
            raise AttributeError("Use system.replace() to change a site space")
        if name in ("spin_g", "orbital_g", "nuclear_g", "lande_g"):
            value = tensor3(value)
        elif (
            name == "anisotropy"
            and value is not None
            and not isinstance(value, Anisotropy)
        ):
            value = Anisotropy(tensor=value)
        elif name == "local_field":
            value = vector(value, "T")
        elif name == "position" and value is not None:
            value = vector(value, "m")
        object.__setattr__(self, name, value)
        if (
            name
            in (
                "spin_g",
                "orbital_g",
                "nuclear_g",
                "lande_g",
                "anisotropy",
                "local_field",
                "position",
            )
            and self._system is not None
        ):
            self._system._dirty = True

    @property
    def name(self):
        """Identify the site in the system.

        Returns
        -------
        str
            Unique site name in the product basis.
        """
        return self._name

    @property
    def space(self):
        """Access the local Hilbert space.

        Returns
        -------
        HilbertSpace
            Space that defines the local basis and operators.
        """
        return self._space

    @cached_property
    def families(self):
        """Identify the independent angular momenta that couple to the field.

        Returns
        -------
        tuple of str
            Operator prefixes among L, S, I and J. Derived sums do not
            contribute twice.
        """
        found = []
        for kind in ("L", "S", "I", "J"):
            try:
                self.space.operator(kind + "z")
            except (ValueError, KeyError):
                continue
            if kind != "J" or not found:
                found.append(kind)
        return tuple(found)

    @property
    def g(self):
        """Read or assign the g tensor for a single angular momentum.

        Returns
        -------
        ndarray
            Laboratory tensor of shape (3, 3). For mixed spaces set spin_g,
            orbital_g or nuclear_g separately.
        """
        return getattr(self, self._g_name())

    @g.setter
    def g(self, value):
        """Replace the scalar, diagonal or full magnetic tensor."""
        setattr(self, self._g_name(), value)

    def _g_name(self):
        """Select the unambiguous single-family magnetic factor."""
        if len(self.families) != 1:
            raise ValueError("Specify spin_g, orbital_g, nuclear_g or lande_g")
        return {"S": "spin_g", "J": "lande_g", "L": "orbital_g", "I": "nuclear_g"}[
            self.families[0]
        ]

    @cached_property
    def local(self):
        """Access angular momentum operators before embedding them in the system.

        Returns
        -------
        LocalOperators
            Local operator families, for example ``site.local.S``.
        """
        return LocalOperators(self)

    @property
    def effective_field(self):
        """Add the uniform and local fields.

        Returns
        -------
        ndarray
            Laboratory field (Bx, By, Bz) at the site in T.
        """
        local = np.array([resolve(v, "T") for v in self.local_field])
        if self._system is None:
            return local
        return local + [resolve(v, "T") for v in self._system.field]

    def _angular(self, kind, local=False):
        """Build and cache the five components in the chosen basis."""
        key = (kind, local)
        if key not in self._operators:
            ops = []
            for component in "xyzpm":
                op = self.space.operator(kind + component)
                basis = LocalBasis(op.basis.labels, op.basis.name, self.name)
                op = Operator(op.matrix, basis, kind + component)
                if self._system is not None and not local:
                    op = self._system._embed(self, op)
                ops.append(op)
            self._operators[key] = OperatorVector(
                *ops, getattr(self.space, kind, None), kind
            )
        return self._operators[key]

    def __getattr__(self, name):
        """Resolve embedded S, L, I, J or F through the owning system."""
        if name not in ("S", "L", "I", "J", "F"):
            raise AttributeError(name)
        return self._angular(name)

    def zeeman_terms(self):
        """Resolve the Zeeman coupling for each independent angular momentum.

        Yields
        ------
        tuple of OperatorVector and ndarray
            Angular momentum and signed 3 × 3 coupling tensor in eV/T for each
            family.
        """
        factors = {"S": self.spin_g, "L": self.orbital_g,
                   "J": self.lande_g, "I": self.nuclear_g}
        for kind in self.families:
            magneton = -MU_N if kind == "I" else MU_B
            yield getattr(self, kind), magneton * factors[kind]

    def summary(self):
        """Summarize the local spin model.

        Returns
        -------
        str
            Site, basis, g tensors, position, fields and anisotropy.
        """
        factors = {
            k: getattr(
                self,
                {"S": "spin_g", "L": "orbital_g", "I": "nuclear_g", "J": "lande_g"}[k],
            ).tolist()
            for k in self.families
        }
        position = "" if self.position is None else f"position={self.position} m | "
        local = tuple(float(resolve(v, "T")) for v in self.local_field)
        a = self.anisotropy
        anis = (
            "none"
            if a is None
            else f"K={a.matrix(a.unit)} {a.unit}, Stevens={a.stevens}, offset={a.offset}"
        )
        return (
            f"{self.name} | {self.space.basis.name} | g={factors}\n"
            f"{position}local field={local} T | effective field={self.effective_field} T\n"
            f"anisotropy={anis}"
        )
