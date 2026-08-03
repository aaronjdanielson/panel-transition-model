"""Shared preparation for descriptive longitudinal summaries."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .data import PanelData

BASELINE_COUNT = "baseline_medication_count"


def analysis_frame(
    data: PanelData,
    baseline_columns: Sequence[str],
) -> pd.DataFrame:
    """Create one analysis row per participant and wave in ``O(nJ)``."""

    columns = tuple(dict.fromkeys(baseline_columns))
    baseline = baseline_values(data, columns)
    n_subjects, n_waves = data.observed.shape
    wave_index = np.tile(np.arange(n_waves), n_subjects)
    last_observed = np.where(data.observed, np.arange(n_waves), -1).max(axis=1)
    last_long = np.repeat(last_observed, n_waves)

    # A missing wave is temporary only when a later outcome is observed.
    future_response = np.flip(
        np.maximum.accumulate(np.flip(data.observed, axis=1), axis=1),
        axis=1,
    )
    future_response[:, :-1] = future_response[:, 1:]
    future_response[:, -1] = False

    frame = pd.DataFrame(
        {
            data.id_column: np.repeat(data.subject_ids, n_waves),
            "wave": np.tile(data.schedule, n_subjects),
            "wave_index": wave_index,
            "observed": data.observed.ravel(),
            "missing": (~data.observed).ravel(),
            "temporary_miss": ((~data.observed) & future_response).ravel(),
            "at_risk": (wave_index > 0) & (wave_index <= last_long + 1),
            "new_dropout": (wave_index == last_long + 1)
            & (last_long < n_waves - 1),
            "cumulative_dropout": wave_index > last_long,
        }
    )
    frame[BASELINE_COUNT] = _baseline_count(data, n_waves)
    frame["medication_count"] = _wave_count(data)
    for column in columns:
        frame[column] = np.repeat(baseline[column].to_numpy(), n_waves)
    return frame


def baseline_values(
    data: PanelData,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Return complete baseline values in participant order."""

    if not columns:
        return pd.DataFrame(index=range(data.n_subjects))
    missing = set(columns) - set(data.wave_frame.columns)
    if missing:
        raise ValueError(f"Unknown baseline columns: {', '.join(sorted(missing))}.")

    baseline = (
        data.wave_frame[data.wave_frame[data.time_column].eq(data.schedule[0])]
        .set_index(data.id_column)
        .reindex(data.subject_ids)
    )
    if baseline[list(columns)].isna().any().any():
        raise ValueError("Baseline grouping variables must be fully observed.")
    return baseline.loc[:, list(columns)].reset_index(drop=True)


def columns(values: str | Sequence[str]) -> tuple[str, ...]:
    """Normalize one or several grouping-column names."""

    return (values,) if isinstance(values, str) else tuple(values)


def divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide counts while returning ``NaN`` for an empty denominator."""

    return numerator / denominator.replace(0, np.nan)


def _baseline_count(data: PanelData, n_waves: int) -> pd.Categorical:
    """Return repeated ordered labels for the baseline medication state."""

    labels = np.asarray(data.state_labels, dtype=object)[data.states[:, 0]]
    return pd.Categorical(
        np.repeat(labels, n_waves),
        categories=data.state_labels,
        ordered=True,
    )


def _wave_count(data: PanelData) -> pd.Categorical:
    """Return ordered state labels with missing outcomes left missing."""

    labels = np.full(data.states.shape, None, dtype=object)
    labels[data.observed] = np.asarray(data.state_labels, dtype=object)[
        data.states[data.observed]
    ]
    return pd.Categorical(
        labels.ravel(),
        categories=data.state_labels,
        ordered=True,
    )
