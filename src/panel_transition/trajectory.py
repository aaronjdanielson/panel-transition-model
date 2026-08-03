"""Pure calculations for finite-state trajectories.

The functions accept probability arrays rather than fitted model objects. This
keeps state propagation and trajectory summaries easy to test against R.

Examples
--------
>>> import numpy as np
>>> matrix = np.array([[0.8, 0.2], [0.3, 0.7]])
>>> transitions = np.stack([matrix, matrix])
>>> propagate_states(transitions, initial=0).round(3).tolist()
[[0.8, 0.2], [0.7, 0.3]]
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def propagate_states(
    probabilities: ArrayLike,
    initial: ArrayLike,
    *,
    include_initial: bool = False,
) -> FloatArray:
    """Propagate state probabilities in ``O(B J M^2)`` time.

    Parameters
    ----------
    probabilities:
        Transition matrices with shape ``(..., intervals, states, states)``.
    initial:
        Initial state codes with shape ``...`` or initial probabilities with
        shape ``(..., states)``.
    include_initial:
        Include the initial distribution as the first returned time point.
    """

    transition = _transition_array(probabilities)
    leading = transition.shape[:-3]
    n_intervals, n_states = transition.shape[-3:-1]
    current = _initial_probabilities(initial, leading, n_states)
    offset = int(include_initial)
    occupancy = np.empty((*leading, n_intervals + offset, n_states), dtype=float)

    if include_initial:
        occupancy[..., 0, :] = current
    for interval in range(n_intervals):
        current = np.einsum(
            "...s,...st->...t",
            current,
            transition[..., interval, :, :],
            optimize=True,
        )
        occupancy[..., interval + offset, :] = current
    return occupancy


def make_absorbing(
    probabilities: ArrayLike,
    states: Sequence[int],
) -> FloatArray:
    """Return transition matrices whose selected states cannot be exited."""

    transition = _transition_array(probabilities).copy()
    absorbing = _state_indices(states, transition.shape[-1], allow_empty=True)
    transition[..., absorbing, :] = 0.0
    transition[..., absorbing, absorbing] = 1.0
    return transition


def mean_time_in_states(
    occupancy: ArrayLike,
    states: Sequence[int],
    *,
    weights: ArrayLike | None = None,
) -> FloatArray:
    """Return expected time spent in selected states.

    Equal weights reproduce Rohde et al.'s mean-time-in-state calculation.
    Supply interval lengths when modeled times are not equally spaced.
    """

    probabilities = _occupancy_array(occupancy)
    selected = _state_indices(states, probabilities.shape[-1])
    time_weights = _time_weights(weights, probabilities.shape[-2])
    selected_probability = probabilities[..., selected].sum(axis=-1)
    return np.sum(selected_probability * time_weights, axis=-1)


def difference_in_mean_time(
    first: ArrayLike,
    second: ArrayLike,
    states: Sequence[int],
    *,
    weights: ArrayLike | None = None,
) -> FloatArray:
    """Return first-minus-second expected time in selected states."""

    return mean_time_in_states(first, states, weights=weights) - mean_time_in_states(
        second,
        states,
        weights=weights,
    )


def ordinal_benefit(
    first: ArrayLike,
    second: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    lower_is_better: bool = True,
) -> FloatArray:
    """Return signed ordinal superiority summed over time in ``O(B T M)``.

    At each time the score is ``+1`` when a draw from ``first`` is better than
    a draw from ``second``, ``-1`` when it is worse, and zero for a tie. Rohde
    et al. call this quantity ``days benefit`` when each time point is one day.
    """

    first_prob, second_prob = np.broadcast_arrays(
        _occupancy_array(first),
        _occupancy_array(second),
    )
    below = np.cumsum(second_prob, axis=-1) - second_prob
    above = 1.0 - np.cumsum(second_prob, axis=-1)
    score = np.sum(first_prob * (above - below), axis=-1)
    if not lower_is_better:
        score = -score
    return np.sum(score * _time_weights(weights, first_prob.shape[-2]), axis=-1)


def days_benefit(
    first: ArrayLike,
    second: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    lower_is_better: bool = True,
) -> FloatArray:
    """Return :func:`ordinal_benefit` using Rohde et al.'s terminology."""

    return ordinal_benefit(
        first,
        second,
        weights=weights,
        lower_is_better=lower_is_better,
    )


def _transition_array(probabilities: ArrayLike) -> FloatArray:
    """Validate a dense transition array."""

    values = np.asarray(probabilities, dtype=float)
    if values.ndim < 3 or values.shape[-1] != values.shape[-2]:
        raise ValueError(
            "probabilities must have shape (..., intervals, states, states)."
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Transition probabilities must be finite and nonnegative.")
    if not np.allclose(values.sum(axis=-1), 1.0):
        raise ValueError("Each transition row must sum to one.")
    return values


def _occupancy_array(occupancy: ArrayLike) -> FloatArray:
    """Validate state probabilities indexed by time and state."""

    values = np.asarray(occupancy, dtype=float)
    if values.ndim < 2:
        raise ValueError("occupancy must have shape (..., times, states).")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Occupancy probabilities must be finite and nonnegative.")
    if not np.allclose(values.sum(axis=-1), 1.0):
        raise ValueError("Each occupancy row must sum to one.")
    return values


def _initial_probabilities(
    initial: ArrayLike,
    leading: tuple[int, ...],
    n_states: int,
) -> FloatArray:
    """Broadcast state codes or probability vectors to leading dimensions."""

    values = np.asarray(initial)
    if np.issubdtype(values.dtype, np.integer):
        states = np.broadcast_to(values, leading)
        if np.any((states < 0) | (states >= n_states)):
            raise ValueError("Initial states must lie in the state space.")
        return np.eye(n_states, dtype=float)[states]

    probabilities = np.asarray(initial, dtype=float)
    try:
        probabilities = np.broadcast_to(probabilities, (*leading, n_states))
    except ValueError as error:
        raise ValueError(
            "Initial probabilities do not match transition dimensions."
        ) from error
    return _occupancy_array(probabilities[..., None, :])[..., 0, :]


def _state_indices(
    states: Sequence[int],
    n_states: int,
    *,
    allow_empty: bool = False,
) -> NDArray[np.int_]:
    """Return unique state indices after clear range checks."""

    values = np.asarray(tuple(states), dtype=int)
    if values.ndim != 1 or len(np.unique(values)) != len(values):
        raise ValueError("states must contain unique integer indices.")
    if not allow_empty and not len(values):
        raise ValueError("states must contain at least one index.")
    if np.any((values < 0) | (values >= n_states)):
        raise ValueError(f"states must lie between 0 and {n_states - 1}.")
    return values


def _time_weights(weights: ArrayLike | None, n_times: int) -> FloatArray:
    """Return one finite nonnegative weight per supplied time point."""

    values = (
        np.ones(n_times, dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    if (
        values.shape != (n_times,)
        or np.any(values < 0.0)
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(
            f"weights must be a finite nonnegative vector of length {n_times}."
        )
    return values
