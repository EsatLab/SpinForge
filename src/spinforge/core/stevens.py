"""Extended Stevens operators in dimensionless angular-momentum units."""

from __future__ import annotations

from .operators import OperatorVector, Operator

__all__ = [
    "O20",
    "O22",
    "O40",
    "O43",
    "O44",
    "O60",
    "O63",
    "O66",
    "stevens_operator",
    "available_stevens",
]


# ============================================================
# Helpers
# ============================================================


def _require_j(J: OperatorVector) -> float:
    """Return the angular-momentum quantum number or raise an error."""
    if J.quantum_number is None:
        raise ValueError("Stevens operators require OperatorVector.quantum_number.")
    return J.quantum_number


def _I(J: OperatorVector) -> Operator:
    """Return the identity operator for an operator basis."""
    return J.x**0


# ============================================================
# Stevens operators
# ============================================================


def O20(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 2 and component 0.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    j = _require_j(J)
    return (3 * J.z**2 - j * (j + 1) * _I(J)).named("O20")


def O22(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 2 and component 2.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    return (0.5 * (J.p**2 + J.m**2)).named("O22")


def O40(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 4 and component 0.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    j = _require_j(J)
    X = j * (j + 1)
    return (
        35 * J.z**4 - (30 * X - 25) * J.z**2 + (3 * X**2 - 6 * X) * _I(J)
    ).named("O40")


def O43(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 4 and component 3.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    cubic = J.p**3 + J.m**3
    return (0.25 * J.z.anticommutator(cubic)).named("O43")


def O44(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 4 and component 4.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    return (0.5 * (J.p**4 + J.m**4)).named("O44")


def O60(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 6 and component 0.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    j = _require_j(J)
    X = j * (j + 1)

    return (
        231 * J.z**6
        - (315 * X - 735) * J.z**4
        + (105 * X**2 - 525 * X + 294) * J.z**2
        - (5 * X**3 - 40 * X**2 + 60 * X) * _I(J)
    ).named("O60")


def O63(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 6 and component 3.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    j = _require_j(J)
    X = j * (j + 1)
    A = 11 * J.z**3 - (3 * X + 59) * J.z
    B = J.p**3 + J.m**3
    return (0.25 * A.anticommutator(B)).named("O63")


def O66(J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank 6 and component 6.

    Parameters
    ----------
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    return (0.5 * (J.p**6 + J.m**6)).named("O66")


# ============================================================
# Dispatcher
# ============================================================

_STEVENS = {
    (2, 0): O20,
    (2, 2): O22,
    (4, 0): O40,
    (4, 3): O43,
    (4, 4): O44,
    (6, 0): O60,
    (6, 3): O63,
    (6, 6): O66,
}


def stevens_operator(k: int, q: int, J: OperatorVector) -> Operator:
    """Construct the extended Stevens operator of rank k and component q.

    Parameters
    ----------
    k : int
        Rank of the extended Stevens operator.
    q : int
        Tesseral component supported for this rank. See
        ``available_stevens()``.
    J : OperatorVector
        Dimensionless angular momentum with Cartesian and ladder components
        in the chosen basis.

    Returns
    -------
    Operator
        Dimensionless crystal-field operator in the basis of J.
    """
    key = (int(k), int(q))
    if key not in _STEVENS:
        available = ", ".join(f"O{k}{q}" for k, q in sorted(_STEVENS))
        raise ValueError(
            f"Unsupported Stevens operator O{k}{q}. Available: {available}."
        )
    return _STEVENS[key](J)


def available_stevens() -> list[tuple[int, int]]:
    """List the implemented extended Stevens operators.

    Returns
    -------
    list of tuple
        Supported (rank, component) pairs in ascending order.
    """
    return sorted(_STEVENS)
