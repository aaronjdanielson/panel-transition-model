"""Post-estimation probabilities and trajectory estimands.

Functions average participant-specific probabilities over the fitted study
population, mirroring standardization workflows common in R.

Examples
--------
>>> # fit.directional_probabilities(set_values={"treatment": 1})
>>> # fit.sustained_probability(rule="not_above_baseline")
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .results import TransitionResults
from .trajectory import propagate_states

FloatArray = NDArray[np.float64]


def transition_probabilities(
    results: TransitionResults,
    *,
    set_values: Mapping[str, object] | None = None,
    raw_params: FloatArray | None = None,
) -> FloatArray:
    """Return fitted transition matrices under optional counterfactual values."""

    prepared = results.prepared
    covariates = prepared.design.values
    if set_values:
        frame = prepared.data.interval_frame.copy()
        for name, value in set_values.items():
            if name not in frame:
                raise ValueError(f"Unknown prediction variable: {name}.")
            frame[name] = value
        covariates = prepared.design.transform(
            frame,
            id_column=prepared.data.id_column,
            interval_column="wave_to",
        )
    params = results.raw_params if raw_params is None else np.asarray(raw_params, dtype=float)
    return prepared.transition_probabilities(params, covariates)


def transition_table(
    results: TransitionResults,
    *,
    previous_state: int,
    interval: int = 0,
    set_values: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Return the average next-state distribution for one previous state."""

    probabilities = transition_probabilities(results, set_values=set_values)
    _check_state(previous_state, probabilities.shape[-1])
    if not 0 <= interval < probabilities.shape[1]:
        raise ValueError("interval is outside the fitted schedule.")
    average = probabilities[:, interval, previous_state].mean(axis=0)
    return pd.DataFrame(
        {
            "previous_state": previous_state,
            "next_state": results.prepared.data.state_labels,
            "probability": average,
        }
    )


def state_occupancy(
    results: TransitionResults,
    *,
    set_values: Mapping[str, object] | None = None,
    raw_params: FloatArray | None = None,
) -> pd.DataFrame:
    """Return standardized medication-state probabilities at every wave."""

    data = results.prepared.data
    probabilities = transition_probabilities(
        results,
        set_values=set_values,
        raw_params=raw_params,
    )
    occupancy = propagate_states(
        probabilities,
        data.states[:, 0],
        include_initial=True,
    )
    rows = (
        _occupancy_row(occupancy[:, index], wave, data.state_labels)
        for index, wave in enumerate(data.schedule)
    )
    return pd.concat(rows, ignore_index=True)


def directional_probabilities(
    results: TransitionResults,
    *,
    set_values: Mapping[str, object] | None = None,
    raw_params: FloatArray | None = None,
) -> pd.DataFrame:
    """Return standardized probabilities of decrease, no change, and increase."""

    data = results.prepared.data
    probabilities = transition_probabilities(
        results,
        set_values=set_values,
        raw_params=raw_params,
    )
    occupancy = propagate_states(
        probabilities,
        data.states[:, 0],
        include_initial=True,
    )
    source, target = np.indices((data.n_states, data.n_states))
    masks = {
        "decrease": target < source,
        "same": target == source,
        "increase": target > source,
    }
    rows: list[dict[str, object]] = []

    for interval, wave in enumerate(data.schedule[1:]):
        joint = occupancy[:, interval, :, None] * probabilities[:, interval]
        for direction, mask in masks.items():
            rows.append(
                {
                    "wave": wave,
                    "direction": direction,
                    "probability": float(joint[:, mask].sum(axis=1).mean()),
                }
            )
    return pd.DataFrame(rows)


def sustained_probability(
    results: TransitionResults,
    *,
    rule: str = "not_above_baseline",
    set_values: Mapping[str, object] | None = None,
    raw_params: FloatArray | None = None,
) -> pd.Series:
    """Return a standardized probability of satisfying a path restriction.

    ``rule="not_above_baseline"`` allows states at or below baseline at every
    follow-up. ``rule="strictly_below_baseline"`` requires every follow-up to
    be below baseline.
    """

    data = results.prepared.data
    probabilities = transition_probabilities(
        results,
        set_values=set_values,
        raw_params=raw_params,
    )
    baseline = data.states[:, 0]
    distribution = np.eye(data.n_states)[baseline]
    states = np.arange(data.n_states)[None, :]
    if rule == "not_above_baseline":
        allowed = states <= baseline[:, None]
    elif rule == "strictly_below_baseline":
        allowed = states < baseline[:, None]
    else:
        raise ValueError("Unknown sustained-path rule.")

    for interval in range(probabilities.shape[1]):
        distribution = np.einsum(
            "ns,nst->nt",
            distribution,
            probabilities[:, interval],
            optimize=True,
        )
        distribution *= allowed
    subject_probability = distribution.sum(axis=1)
    return pd.Series(
        {
            "rule": rule,
            "probability": float(subject_probability.mean()),
            "std_error_between_subjects": float(
                subject_probability.std(ddof=1) / np.sqrt(data.n_subjects)
            ),
        },
        name="sustained probability",
    )


def parametric_interval(
    results: TransitionResults,
    statistic: Callable[[FloatArray], FloatArray],
    *,
    draws: int = 1000,
    level: float = 0.95,
    seed: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Evaluate a statistic over multivariate-normal parameter draws."""

    samples = results.simulate_params(draws, seed)
    values = np.asarray([statistic(sample) for sample in samples], dtype=float)
    lower = (1.0 - level) / 2.0
    return pd.DataFrame(
        {
            "estimate": np.asarray(statistic(results.raw_params)).ravel(),
            "conf_low": np.quantile(values, lower, axis=0).ravel(),
            "conf_high": np.quantile(values, 1.0 - lower, axis=0).ravel(),
        }
    )


def _occupancy_row(
    distribution: FloatArray,
    wave: object,
    labels: tuple[str, ...],
) -> pd.DataFrame:
    """Format one wave of standardized state occupancy."""

    return pd.DataFrame(
        {
            "wave": wave,
            "state": labels,
            "probability": distribution.mean(axis=0),
        }
    )


def _check_state(state: int, n_states: int) -> None:
    """Fail clearly when a requested state is outside the model."""

    if not 0 <= state < n_states:
        raise ValueError(f"previous_state must lie between 0 and {n_states - 1}.")
