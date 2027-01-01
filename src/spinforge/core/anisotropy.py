"""Second-order single-ion tensors and extended Stevens anisotropy."""

from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from .operators import OperatorVector
from .stevens import available_stevens
from .units import convert, resolve

__all__ = ["DE", "Anisotropy"]


@dataclass(frozen=True)
class DE:
    """Express a quadratic anisotropy tensor in its principal frame.

    Parameters
    ----------
    D : float
        Axial coefficient Kz − (Kx + Ky)/2.
    E : float
        Rhombic coefficient (Kx − Ky)/2.
    axes : ndarray
        Right-handed principal axes as columns in the laboratory frame.
    isotropic : float
        Coefficient (Kx + Ky)/2 multiplying J². For fixed j it shifts all
        levels by isotropic × j(j + 1).
    unit : str
        Common energy unit for D, E and isotropic.
    """

    D: float
    E: float
    axes: np.ndarray
    isotropic: float
    unit: str


class Anisotropy:
    """Specify the single-ion anisotropy in a laboratory or principal-axis frame.

    Parameters
    ----------
    tensor : array_like, optional
        Real symmetric 3 × 3 laboratory tensor K for Jᵀ K J. Choose either
        this tensor or D and E.
    D : float or Parameter, optional
        Axial coefficient. Negative D favors the local z axis for E = 0.
    E : float or Parameter, optional
        Rhombic coefficient that distinguishes x and y. Defaults to zero.
    axes : array_like, optional
        Right-handed orthonormal frame with local axes as columns. Rotates
        the D, E and Stevens terms. A supplied laboratory tensor already
        uses laboratory axes.
    unit : str, optional
        Energy unit for bare coefficients, tensor entries and offset.
        Parameters carry their own units.
    stevens : mapping, optional
        Map (k, q) to energy coefficients of extended Stevens operators. Use
        rank two only when tensor, D and E are absent.
    offset : float or Parameter, optional
        Energy multiplying the identity operator.
    on : {'S', 'L', 'I', 'J'}, optional
        Angular momentum on which the anisotropy acts. Specify it for mixed
        sites.

    Notes
    -----
    In the principal frame the quadratic term is D Jz² + E (Jx² − Jy²).
    A tensor already includes any isotropic contribution. The scalar offset
    adds the same energy to every state. Assign a new Anisotropy to change
    its form or vary bound parameters to scan its coefficients.

    Examples
    --------
    >>> import spinforge as sf
    >>> anis = sf.Anisotropy(D=-0.65, E=0.12, unit="meV")
    >>> anis.matrix("meV").diagonal()
    array([ 0.12, -0.12, -0.65])
    """

    def __init__(
        self,
        *,
        tensor=None,
        D=None,
        E=None,
        axes=None,
        unit="eV",
        stevens=None,
        offset=0,
        on=None,
    ):
        """Own copies of tensors and axes while retaining live scalar parameters."""
        if tensor is not None and (D is not None or E is not None):
            raise ValueError("Choose tensor or D,E")
        self.unit, self.on = unit, on
        convert(1, unit, "eV")
        self.D, self.E, self.offset = D, E, offset
        self.axes = np.array(
            np.eye(3) if axes is None else axes, dtype=float, copy=True
        )
        if (
            self.axes.shape != (3, 3)
            or not np.allclose(self.axes.T @ self.axes, np.eye(3))
            or not np.isclose(np.linalg.det(self.axes), 1)
        ):
            raise ValueError("axes must be a right-handed orthonormal frame")
        self.axes.setflags(write=False)
        self.tensor = None
        if tensor is not None:
            self.tensor = np.array(tensor, dtype=float, copy=True)
            if self.tensor.shape != (3, 3) or not np.allclose(
                self.tensor, self.tensor.T, rtol=1e-12, atol=1e-16
            ):
                raise ValueError("Expected a symmetric 3x3 anisotropy tensor")
            self.tensor.setflags(write=False)
        self.stevens = MappingProxyType(dict(stevens or {}))
        for key in self.stevens:
            if key not in available_stevens():
                raise ValueError(f"Unsupported Stevens coefficient {key}")
            if key[0] == 2 and (tensor is not None or D is not None or E is not None):
                raise ValueError("Overlapping rank-two anisotropy definitions")

        self._sealed = True

    def __setattr__(self, name, value):
        """Replace the whole anisotropy to change its definition."""
        if getattr(self, "_sealed", False):
            raise AttributeError("Assign a new Anisotropy to the site")
        object.__setattr__(self, name, value)

    def __deepcopy__(self, memo):
        """Copy bound parameters with the model, preserving shared bindings."""
        from copy import deepcopy

        clone = Anisotropy(
            tensor=self.tensor,
            D=deepcopy(self.D, memo),
            E=deepcopy(self.E, memo),
            stevens=deepcopy(dict(self.stevens), memo),
            unit=self.unit,
            on=self.on,
            axes=self.axes,
            offset=deepcopy(self.offset, memo),
        )
        memo[id(self)] = clone
        return clone

    def matrix(self, unit="eV"):
        """Construct the quadratic anisotropy tensor in laboratory coordinates.

        Parameters
        ----------
        unit : str, optional
            Energy unit for the result, e.g. 'eV', 'meV', 'ueV', 'neV' or 'J'.

        Returns
        -------
        ndarray
            Symmetric 3 × 3 tensor in the requested unit. For principal
            coefficients this is R diag(E, −E, D) Rᵀ. The offset and Stevens
            terms are separate.
        """
        if self.tensor is not None:
            return convert(self.tensor, self.unit, unit)
        d, e = [
            resolve(0 if x is None else x, unit, self.unit) for x in (self.D, self.E)
        ]
        return self.axes @ np.diag([e, -e, d]) @ self.axes.T

    def to_DE(self, unit=None):
        """Extract axial, rhombic and isotropic coefficients from the quadratic tensor.

        Parameters
        ----------
        unit : str, optional
            Output energy unit. Defaults to the unit of this anisotropy.

        Returns
        -------
        DE
            Coefficients, energy unit and principal axes that reconstruct the
            full quadratic tensor.

        Notes
        -----
        Choose z along the eigenvalue farthest from the mean and x along the
        larger remaining eigenvalue so E ≥ 0. Degenerate eigenspaces admit
        multiple orientations.
        """
        unit = self.unit if unit is None else unit
        vals, vecs = np.linalg.eigh(self.matrix(unit))
        z = int(np.argmax(abs(vals - vals.mean())))
        y, x = [i for i in range(3) if i != z]
        axes = vecs[:, [x, y, z]].copy()
        axes[:, 0] *= np.linalg.det(axes)
        Kx, Ky, Kz = vals[[x, y, z]]
        isotropic = (Kx + Ky) / 2
        D = Kz - isotropic
        E = (Kx - Ky) / 2
        return DE(D, E, axes, isotropic, unit)

    def operator(self, angular):
        """Assemble the quadratic, Stevens and constant anisotropy terms.

        Parameters
        ----------
        angular : OperatorVector
            Dimensionless angular momentum with Cartesian and ladder components
            in the chosen basis.

        Returns
        -------
        Operator
            Single-ion Hamiltonian in eV in the supplied angular momentum basis.
        """
        components = (angular.x, angular.y, angular.z)
        result = float(resolve(self.offset, "eV", self.unit)) * (angular.x**0)
        tensor = self.matrix()
        for i, j in np.ndindex(3, 3):
            if tensor[i, j]:
                result += tensor[i, j] * (components[i] @ components[j])
        if self.stevens:
            x, y, z = [
                a * angular.x + b * angular.y + c * angular.z for a, b, c in self.axes.T
            ]
            local = OperatorVector(
                x, y, z, x + 1j * y, x - 1j * y, angular.quantum_number
            )
            for (k, q), coefficient in self.stevens.items():
                result += float(resolve(coefficient, "eV", self.unit)) * local.stevens(
                    k, q
                )
        return result
