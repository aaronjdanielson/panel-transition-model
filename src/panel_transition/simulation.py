"""Simulation tools for transition-model recovery experiments.

The functions accept the same transition arrays used by the likelihood, which
keeps simulation independent of model fitting and easy to verify.

Examples
--------
>>> import numpy as np
>>> matrix = np.array([[0.8, 0.2], [0.3, 0.7]])
>>> probabilities = np.broadcast_to(matrix, (5, 2, 2, 2))
>>> states = simulate_states(probabilities, np.zeros(5, dtype=int), seed=7)
>>> states.shape
(5, 3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from .likelihood import ParameterLayout, transition_probabilities

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


@dataclass(frozen=True)
class ResponseSpec:
    """Logistic response mechanism for simulated follow-up states.

    ``previous_state_effect`` gives sequential MAR when nonzero.
    ``current_state_effect`` gives MNAR when nonzero. Setting ``monotone=True``
    prevents a participant from returning after the first missed wave.
    """

    intercept: float = 20.0
    previous_state_effect: float = 0.0
    current_state_effect: float = 0.0
    monotone: bool = False


def simulate_model(
    params: FloatArray,
    covariates: FloatArray,
    state_basis: FloatArray,
    layout: ParameterLayout,
    baseline_states: IntArray,
    *,
    schedule: Sequence[object],
    response: ResponseSpec = ResponseSpec(),
    response_offset: FloatArray | None = None,
    ids: Sequence[object] | None = None,
    extra_columns: Mapping[str, Sequence[object]] | None = None,
    seed: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Simulate a long panel from a proportional-odds transition model."""

    probabilities = transition_probabilities(params, covariates, state_basis, layout)
    return simulate_panel(
        probabilities,
        baseline_states,
        schedule=schedule,
        response=response,
        response_offset=response_offset,
        ids=ids,
        extra_columns=extra_columns,
        seed=seed,
    )


def simulate_panel(
    probabilities: FloatArray,
    baseline_states: IntArray,
    *,
    schedule: Sequence[object],
    response: ResponseSpec = ResponseSpec(),
    response_offset: FloatArray | None = None,
    ids: Sequence[object] | None = None,
    extra_columns: Mapping[str, Sequence[object]] | None = None,
    seed: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Simulate states, response indicators, and an observed long data frame."""

    generator = _generator(seed)
    states = simulate_states(probabilities, baseline_states, seed=generator)
    observed = simulate_response(
        states,
        response,
        offset=response_offset,
        seed=generator,
    )
    n_subjects, n_waves = states.shape
    waves = tuple(schedule)
    if len(waves) != n_waves:
        raise ValueError("schedule length must match the simulated waves.")
    subject_ids = tuple(range(n_subjects)) if ids is None else tuple(ids)
    if len(subject_ids) != n_subjects:
        raise ValueError("ids must contain one value per participant.")

    frame = pd.DataFrame(
        {
            "id": np.repeat(subject_ids, n_waves),
            "wave": np.tile(waves, n_subjects),
            "state_true": states.ravel(),
            "response": observed.ravel().astype(int),
        }
    )
    frame["medication_count"] = frame["state_true"].where(frame["response"].eq(1))
    for name, values in (extra_columns or {}).items():
        frame[name] = _expand_column(values, n_subjects, n_waves)
    return frame


def simulate_states(
    probabilities: FloatArray,
    baseline_states: IntArray,
    *,
    seed: int | np.random.Generator | None = None,
) -> IntArray:
    """Sample finite-state trajectories in ``O(n J M)`` time."""

    transition = np.asarray(probabilities, dtype=float)
    baseline = np.asarray(baseline_states, dtype=int)
    if transition.ndim != 4 or transition.shape[-1] != transition.shape[-2]:
        raise ValueError("probabilities must have shape (subjects, intervals, states, states).")
    n_subjects, n_intervals, n_states, _ = transition.shape
    if baseline.shape != (n_subjects,) or np.any((baseline < 0) | (baseline >= n_states)):
        raise ValueError("baseline_states must contain one valid state per participant.")

    generator = _generator(seed)
    states = np.empty((n_subjects, n_intervals + 1), dtype=int)
    states[:, 0] = baseline
    rows = np.arange(n_subjects)
    for interval in range(n_intervals):
        rows_probability = transition[rows, interval, states[:, interval]]
        states[:, interval + 1] = _categorical(rows_probability, generator)
    return states


def simulate_response(
    states: IntArray,
    spec: ResponseSpec,
    *,
    offset: FloatArray | None = None,
    seed: int | np.random.Generator | None = None,
) -> NDArray[np.bool_]:
    """Simulate complete, MAR, or MNAR response patterns."""

    values = np.asarray(states, dtype=int)
    n_subjects, n_waves = values.shape
    additive = (
        np.zeros((n_subjects, n_waves - 1))
        if offset is None
        else np.asarray(offset, dtype=float)
    )
    if additive.shape != (n_subjects, n_waves - 1):
        raise ValueError("offset must have shape (subjects, follow-up waves).")

    linear_predictor = (
        spec.intercept
        + spec.previous_state_effect * values[:, :-1]
        + spec.current_state_effect * values[:, 1:]
        + additive
    )
    generator = _generator(seed)
    follow_up = generator.random(linear_predictor.shape) < expit(linear_predictor)
    if spec.monotone:
        follow_up = np.logical_and.accumulate(follow_up, axis=1)
    return np.column_stack([np.ones(n_subjects, dtype=bool), follow_up])


def _categorical(probabilities: FloatArray, generator: np.random.Generator) -> IntArray:
    """Sample one categorical state from each probability row."""

    cumulative = np.cumsum(probabilities, axis=1)
    cumulative[:, -1] = 1.0  # Avoid a floating-point gap below one.
    draws = generator.random(len(probabilities))
    return (draws[:, None] > cumulative).sum(axis=1)


def _generator(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Return a modern NumPy random generator."""

    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _expand_column(values: Sequence[object], n_subjects: int, n_waves: int) -> np.ndarray:
    """Expand participant- or participant-wave values to long format."""

    array = np.asarray(values)
    if array.shape == (n_subjects,):
        return np.repeat(array, n_waves)
    if array.shape == (n_subjects, n_waves):
        return array.ravel()
    raise ValueError("extra columns must have shape (subjects,) or (subjects, waves).")
