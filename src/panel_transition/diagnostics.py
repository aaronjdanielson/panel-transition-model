"""Transparent diagnostics for fitted transition models.

Diagnostics return tidy tables so analysts can inspect and plot them without
hidden pass/fail rules.

Examples
--------
>>> # missingness_patterns(panel)
>>> # compare_observed_predicted(fit)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PanelData
from .estimands import transition_probabilities
from .results import TransitionResults


def missingness_patterns(data: PanelData) -> pd.DataFrame:
    """Count distinct follow-up response patterns."""

    labels = [str(wave) for wave in data.schedule[1:]]
    patterns = pd.DataFrame(data.observed[:, 1:].astype(int), columns=labels)
    return (
        patterns.value_counts(sort=True)
        .rename("subjects")
        .reset_index()
        .rename(columns={name: f"response_{name}" for name in labels})
    )


def state_support_table(data: PanelData) -> pd.DataFrame:
    """Count observed medication states by wave."""

    rows: list[dict[str, object]] = []
    for index, wave in enumerate(data.schedule):
        observed = data.states[data.observed[:, index], index]
        counts = np.bincount(observed, minlength=data.n_states)
        for state, count in enumerate(counts):
            rows.append(
                {
                    "wave": wave,
                    "state": data.state_labels[state],
                    "count": int(count),
                }
            )
    return pd.DataFrame(rows)


def observed_transition_table(data: PanelData) -> pd.DataFrame:
    """Count adjacent transitions with both endpoint states observed."""

    rows: list[dict[str, object]] = []
    for interval, wave in enumerate(data.schedule[1:]):
        complete = data.observed[:, interval] & data.observed[:, interval + 1]
        origin = data.states[complete, interval]
        target = data.states[complete, interval + 1]
        counts = np.zeros((data.n_states, data.n_states), dtype=int)
        np.add.at(counts, (origin, target), 1)
        for source, destination in np.argwhere(counts > 0):
            rows.append(
                {
                    "wave": wave,
                    "previous_state": data.state_labels[source],
                    "next_state": data.state_labels[destination],
                    "count": int(counts[source, destination]),
                }
            )
    return pd.DataFrame(rows)


def compare_observed_predicted(results: TransitionResults) -> pd.DataFrame:
    """Compare observed and fitted transitions among complete adjacent pairs."""

    data = results.prepared.data
    probabilities = transition_probabilities(results)
    rows: list[dict[str, object]] = []

    for interval, wave in enumerate(data.schedule[1:]):
        complete = data.observed[:, interval] & data.observed[:, interval + 1]
        origin = data.states[:, interval]
        target = data.states[:, interval + 1]
        for source in range(data.n_states):
            selected = complete & (origin == source)
            count = int(selected.sum())
            if not count:
                continue
            observed = np.bincount(target[selected], minlength=data.n_states) / count
            predicted = probabilities[selected, interval, source].mean(axis=0)
            for destination in range(data.n_states):
                rows.append(
                    {
                        "wave": wave,
                        "previous_state": data.state_labels[source],
                        "next_state": data.state_labels[destination],
                        "transitions": count,
                        "observed": observed[destination],
                        "predicted": predicted[destination],
                        "residual": observed[destination] - predicted[destination],
                    }
                )
    return pd.DataFrame(rows)


def residual_persistence(
    results: TransitionResults,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.Series:
    """Test for within-person staying beyond the fitted model (mover--stayer tail).

    A mover--stayer or latent-persistence structure leaves participants who stay
    once more likely to stay again than the conditional model predicts. Among
    consecutive-observed intervals, each participant's observed stays are compared
    with the model's expected stays; the person-level dispersion of that residual
    equals one under conditional independence and exceeds one under residual
    persistence. The null distribution comes from a parametric bootstrap that
    simulates staying independently under the fit. A dispersion near one (large
    p-value) means stay-inflation already absorbs the persistence -- no mixture is
    needed.
    """

    data = results.prepared.data
    probabilities = transition_probabilities(results)

    person, stay_prob, stayed = [], [], []
    for subject in range(data.n_subjects):
        intervals = []
        for interval in range(data.n_waves - 1):
            if data.observed[subject, interval] and data.observed[subject, interval + 1]:
                source = data.states[subject, interval]
                probability = probabilities[subject, interval, source, source]
                remained = float(data.states[subject, interval + 1] == source)
                intervals.append((probability, remained))
        if len(intervals) >= 2:                      # repeats are needed to see persistence
            for probability, remained in intervals:
                person.append(subject)
                stay_prob.append(probability)
                stayed.append(remained)

    person = np.asarray(person)
    labels = np.unique(person)
    index = np.searchsorted(labels, person)
    p = np.asarray(stay_prob)
    y = np.asarray(stayed)

    expected = np.bincount(index, weights=p)
    observed = np.bincount(index, weights=y)
    variance = float((p * (1.0 - p)).sum())
    dispersion = float(((observed - expected) ** 2).sum() / variance)

    generator = np.random.default_rng(seed)
    null = np.empty(n_boot, dtype=float)
    for draw in range(n_boot):
        simulated = np.bincount(index, weights=(generator.random(p.size) < p).astype(float))
        null[draw] = ((simulated - expected) ** 2).sum() / variance

    return pd.Series(
        {
            "persons": int(labels.size),
            "intervals": int(p.size),
            "observed_stays": float(y.sum()),
            "expected_stays": float(p.sum()),
            "dispersion": dispersion,
            "null_mean": float(null.mean()),
            "null_sd": float(null.std(ddof=1)),
            "p_value": float((null >= dispersion).mean()),
        },
        name="residual persistence",
    )


def optimization_diagnostics(results: TransitionResults) -> pd.Series:
    """Return numerical diagnostics without making an automatic verdict."""

    thresholds = results.params.iloc[
        results.prepared.group_slices["thresholds"]
    ].to_numpy()
    information = np.linalg.pinv(results.covariance_raw, hermitian=True)
    eigenvalues = np.linalg.eigvalsh((information + information.T) / 2.0)
    probabilities = transition_probabilities(results)
    return pd.Series(
        {
            "gradient_infinity_norm": results.gradient_norm,
            "smallest_threshold_gap": float(np.diff(thresholds).min()),
            "minimum_transition_probability": float(probabilities.min()),
            "information_min_eigenvalue": float(eigenvalues.min()),
            "information_condition_number": float(np.linalg.cond(information)),
            "iterations": results.iterations,
            "converged": results.converged,
        },
        name="optimization diagnostics",
    )
