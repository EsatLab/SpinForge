"""Switching of a finite spin system at fixed bias and field. R[f,i] is in s^-1."""

from dataclasses import dataclass
from heapq import heappop, heappush
from operator import index

import numpy as np
from scipy.sparse.csgraph import breadth_first_order, connected_components

__all__ = [
    "state_lifetimes",
    "relaxation_times",
    "mean_first_passage_time",
    "Path",
    "paths",
]


def _jump_rates(rates):
    """Return state-changing rates R and escape rates lambda_i = sum_f R[f,i]."""
    R = np.array(rates, dtype=float, copy=True)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or not R.size:
        raise ValueError("Expected a nonempty square rate matrix indexed [f,i]")
    np.fill_diagonal(R, 0)
    if not np.isfinite(R).all() or np.any(R < 0):
        raise ValueError("State-changing rates must be finite and nonnegative")
    return R, R.sum(axis=0)


def _states(i, f, size):
    """Validate the initial and final eigenstate indices."""
    i, f = index(i), index(f)
    if not (0 <= i < size and 0 <= f < size):
        raise IndexError("State index outside the rate matrix")
    return i, f


def state_lifetimes(rates):
    """Calculate the mean residence time before leaving each state.

    Parameters
    ----------
    rates : array_like
        Square rate matrix in s⁻¹. Entry [f, i] gives the rate from i to f.
        Diagonal elastic events do not change populations.

    Returns
    -------
    ndarray
        Reciprocal of the total escape rate in seconds for each initial
        state. Absorbing states have infinite lifetime.

    Notes
    -----
    Sum over all final states except the initial state, following Ternes,
    Eq. (42).
    """
    _, escape = _jump_rates(rates)
    return np.divide(1, escape, where=escape > 0, out=np.full_like(escape, np.inf))


def relaxation_times(rates):
    """Extract the decay times of the population modes.

    Parameters
    ----------
    rates : array_like
        Square rate matrix in s⁻¹. Entry [f, i] gives the rate from i to f.
        Diagonal elastic events do not change populations.

    Returns
    -------
    ndarray
        Times −1/Re(λ) in seconds, slowest first. Each closed communicating
        class contributes a stationary mode that the result excludes.

    Notes
    -----
    The generator contains the off-diagonal transition rates and the
    negative escape rates on its diagonal.
    """
    R, escape = _jump_rates(rates)
    generator = R - np.diag(escape)
    count, labels = connected_components(R.T, connection="strong")
    final, initial = np.nonzero(R)
    outgoing = labels[initial][labels[initial] != labels[final]]
    stationary = count - len(np.unique(outgoing))
    decay = np.sort(-np.linalg.eigvals(generator).real)[stationary:]
    if np.any(decay <= 0):
        raise ArithmeticError("Could not resolve a slow relaxation mode numerically")
    return 1 / decay


def mean_first_passage_time(rates, i, f):
    """Calculate the mean time to reach f for the first time from i.

    Parameters
    ----------
    rates : array_like
        Square rate matrix in s⁻¹. Entry [f, i] gives the rate from i to f.
        Diagonal elastic events do not change populations.
    i : int
        Initial eigenstate index, starting at zero.
    f : int
        Final eigenstate index, starting at zero.

    Returns
    -------
    float
        Time in seconds, zero for i = f and infinite when the system can
        become trapped before reaching f.

    Notes
    -----
    Solve the backward rate equation with f absorbing. Intermediate states
    may be visited repeatedly. Positive-term elimination preserves small
    escape rates in metastable systems.
    """
    R, escape = _jump_rates(rates)
    i, f = _states(i, f, len(escape))
    if i == f:
        return 0.0
    R[:, f] = 0  # Stop each trajectory on first arrival.
    reachable = breadth_first_order(R.T > 0, i, return_predecessors=False)
    reaches_target = breadth_first_order(R > 0, f, return_predecessors=False)
    if not np.isin(reachable, reaches_target).all():
        return np.inf

    # Keep i and f last. For elimination use rows as source states.
    order = [j for j in reachable if j not in (i, f)] + [i, f]
    jumps = R.T[np.ix_(order, order)]
    rhs = np.ones(len(order))
    for j in range(len(order) - 2):
        onward = jumps[j, j + 1 :]
        # Substitute T_j = (rhs_j + sum_k R[k,j] T_k) / lambda_j.
        # Each remaining state acquires the indirect transitions through j.
        incoming = jumps[j + 1 :, j].copy()
        exit_rate = onward.sum()
        rhs[j + 1 :] += incoming * (rhs[j] / exit_rate)
        remaining = jumps[j + 1 :, j + 1 :]
        remaining += np.outer(incoming, onward / exit_rate)
        np.fill_diagonal(remaining, 0)
    return float(rhs[-2] / jumps[-2, -1])


@dataclass(frozen=True)
class Path:
    """Record one sequence of jumps that ends at the target state.

    Parameters
    ----------
    states : tuple of int
        State indices from the starting state through the target.
    probability : float
        Product of the conditional jump probabilities.
    step_probabilities : tuple of float
        Probability of each successive jump conditional on leaving its
        initial state.
    """

    states: tuple
    probability: float
    step_probabilities: tuple


def paths(rates, i, f, top=5, min_probability=0.01):
    """Rank loop-free first-passage paths by probability.

    Parameters
    ----------
    rates : array_like
        Square rate matrix in s⁻¹. Entry [f, i] gives the rate from i to f.
        Diagonal elastic events do not change populations.
    i : int
        Initial eigenstate index, starting at zero.
    f : int
        Final eigenstate index, starting at zero.
    top : int, optional
        Maximum number of paths to return, including zero.
    min_probability : float, optional
        Retain paths with probability strictly above this fraction in [0,
        1].

    Returns
    -------
    list of Path
        Up to top paths in decreasing probability, with ties ordered by
        state index. The list is empty if no path qualifies.

    Notes
    -----
    Divide each jump rate by the total escape rate from its source,
    including exits to previously visited states. Multiply these branching
    fractions along the path. Excluding repeated states and applying the
    cutoff can leave the listed probabilities summing to less than one.
    """
    R, escape = _jump_rates(rates)
    i, f = _states(i, f, len(escape))
    top = index(top)
    if top < 0 or not 0 <= min_probability <= 1:
        raise ValueError("Expected top >= 0 and min_probability in [0,1]")
    eligible = breadth_first_order(R > 0, f, return_predecessors=False)
    if i not in eligible or min_probability == 1:
        return []
    P = np.divide(R, escape, where=escape > 0, out=np.zeros_like(R))
    # Every additional jump can only reduce the probability of a sequence.
    # A priority queue therefore emits completed paths in decreasing probability.
    queue = [(-1.0, (i,), ())]
    found = []
    while queue and len(found) < top:
        neg_probability, states, steps = heappop(queue)
        current = states[-1]
        if current == f:
            found.append(Path(states, -neg_probability, steps))
            continue
        for j in eligible:
            step = P[j, current]
            probability = -neg_probability * step
            if j not in states and probability > min_probability:
                heappush(
                    queue, (-probability, (*states, int(j)), (*steps, float(step)))
                )
    return found
