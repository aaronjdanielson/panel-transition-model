"""Prepare long medication records for finite-state transition models.

Examples
--------
>>> import pandas as pd
>>> records = pd.DataFrame({
...     "id": [1, 1, 1, 2, 2],
...     "month": [0, 6, 12, 0, 3],
...     "count": [2, 1, 0, 7, 5],
...     "treated": [0, 0, 0, 1, 1],
... })
>>> panel = PanelData.from_long(
...     records, id="id", time="month", outcome="count",
...     schedule=(0, 3, 6, 9, 12), max_state=6,
...     baseline_covariates=("treated",),
... )
>>> panel.states.tolist()
[[2, -1, 1, -1, 0], [6, 5, -1, -1, -1]]
>>> int(panel.glance()["transition_informative"])
2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

IntArray = NDArray[np.int_]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class PanelData:
    """Validated participant-by-wave states and interval-level predictors."""

    states: IntArray
    observed: BoolArray
    wave_frame: pd.DataFrame
    interval_frame: pd.DataFrame
    subject_ids: tuple[Hashable, ...]
    schedule: tuple[Hashable, ...]
    state_labels: tuple[str, ...]
    id_column: str
    time_column: str
    outcome_column: str
    max_state: int
    missing_value: int = -1

    def __post_init__(self) -> None:
        states = np.asarray(self.states, dtype=int)
        observed = np.asarray(self.observed, dtype=bool)
        expected = (len(self.subject_ids), len(self.schedule))
        if states.shape != expected or observed.shape != expected:
            raise ValueError(f"states and observed must have shape {expected}.")
        if not np.array_equal(observed, states != self.missing_value):
            raise ValueError("observed must equal states != missing_value.")
        if np.any((states[observed] < 0) | (states[observed] > self.max_state)):
            raise ValueError("Observed states must lie in the state space.")
        if not observed[:, 0].all():
            raise ValueError("Baseline outcomes must be observed.")

        expected_rows = len(self.subject_ids) * (len(self.schedule) - 1)
        if len(self.interval_frame) != expected_rows:
            raise ValueError(f"interval_frame must contain {expected_rows} rows.")

        states, observed = states.copy(), observed.copy()
        states.setflags(write=False)
        observed.setflags(write=False)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "wave_frame", self.wave_frame.copy())
        object.__setattr__(self, "interval_frame", self.interval_frame.copy())

    @classmethod
    def from_long(
        cls,
        frame: pd.DataFrame,
        *,
        id: str,
        time: str,
        outcome: str,
        schedule: Sequence[Hashable],
        max_state: int,
        response: str | None = None,
        baseline_covariates: Sequence[str] = (),
        time_varying_covariates: Sequence[str] = (),
        missing_value: int = -1,
    ) -> "PanelData":
        """Create a complete finite-state panel from long records.

        Missing scheduled rows are added explicitly. Counts at or above
        ``max_state`` enter the final overflow state. Baseline predictors are
        repeated across intervals; time-varying predictors are read at each
        interval start and are never carried forward silently.

        Examples
        --------
        >>> # `panel = PanelData.from_long(data, id="id", time="month",`
        >>> # `    outcome="count", schedule=(0, 3, 6), max_state=5)`
        """

        waves = _schedule(schedule)
        baseline = tuple(baseline_covariates)
        varying = tuple(time_varying_covariates)
        _validate_input(frame, id, time, outcome, response, waves, baseline, varying)

        subject_ids = tuple(pd.unique(frame[id]))
        wave_frame = _complete_grid(frame, id, time, subject_ids, waves)
        states, observed = _state_arrays(
            wave_frame, outcome, response, max_state, missing_value
        )
        states = states.reshape(len(subject_ids), len(waves))
        observed = observed.reshape(states.shape)
        interval_frame = _interval_frame(
            wave_frame, observed, id, time, subject_ids, waves, baseline, varying
        )

        labels = tuple(map(str, range(max_state))) + (f"{max_state}+",)
        return cls(
            states,
            observed,
            wave_frame,
            interval_frame,
            subject_ids,
            waves,
            labels,
            id,
            time,
            outcome,
            max_state,
            missing_value,
        )

    @property
    def n_subjects(self) -> int:
        """Number of participants."""

        return self.states.shape[0]

    @property
    def n_waves(self) -> int:
        """Number of scheduled waves."""

        return self.states.shape[1]

    @property
    def n_states(self) -> int:
        """Number of finite medication-count states."""

        return self.max_state + 1

    @property
    def informative(self) -> BoolArray:
        """Participants with at least one observed follow-up outcome."""

        return self.observed[:, 1:].any(axis=1)

    def subset(self, mask: BoolArray) -> "PanelData":
        """Return a new panel with the participants selected by a boolean mask."""

        keep = np.asarray(mask, dtype=bool)
        if keep.shape != (self.n_subjects,):
            raise ValueError("mask must contain one flag per participant.")
        ids = [subject for subject, take in zip(self.subject_ids, keep) if take]
        kept = set(ids)
        wave = self.wave_frame[self.wave_frame[self.id_column].isin(kept)]
        interval = self.interval_frame[self.interval_frame[self.id_column].isin(kept)]
        return PanelData(
            self.states[keep],
            self.observed[keep],
            wave.reset_index(drop=True),
            interval.reset_index(drop=True),
            tuple(ids),
            self.schedule,
            self.state_labels,
            self.id_column,
            self.time_column,
            self.outcome_column,
            self.max_state,
            self.missing_value,
        )

    def glance(self) -> pd.Series:
        """Return a compact R-style summary of the prepared panel."""

        return pd.Series(
            {
                "subjects": self.n_subjects,
                "waves": self.n_waves,
                "states": self.n_states,
                "observed_followups": int(self.observed[:, 1:].sum()),
                "transition_informative": int(self.informative.sum()),
                "baseline_only": int((~self.informative).sum()),
            },
            name="panel",
            dtype="int64",
        )


def _schedule(values: Sequence[Hashable]) -> tuple[Hashable, ...]:
    """Return a strictly increasing schedule."""

    waves = tuple(values)
    if len(waves) < 2 or len(set(waves)) != len(waves):
        raise ValueError("schedule must contain at least two unique waves.")
    try:
        increasing = all(a < b for a, b in zip(waves, waves[1:]))
    except TypeError as error:
        raise ValueError("schedule values must have a meaningful order.") from error
    if not increasing:
        raise ValueError("schedule must be strictly increasing.")
    return waves


def _validate_input(
    frame: pd.DataFrame,
    id: str,
    time: str,
    outcome: str,
    response: str | None,
    schedule: tuple[Hashable, ...],
    baseline: tuple[str, ...],
    varying: tuple[str, ...],
) -> None:
    """Reject malformed long data before reshaping."""

    requested = {id, time, outcome, *baseline, *varying}
    requested.update([response] if response else [])
    missing = requested - set(frame.columns)
    if missing:
        raise ValueError(f"frame is missing columns: {', '.join(sorted(missing))}.")
    if frame.empty or frame[id].isna().any() or frame[time].isna().any():
        raise ValueError("participant and wave values must be present.")
    if frame.duplicated([id, time]).any():
        raise ValueError("frame contains duplicate participant-wave rows.")
    outside = set(pd.unique(frame[time])) - set(schedule)
    if outside:
        raise ValueError(f"frame contains waves outside schedule: {sorted(outside)}.")
    if len(baseline) != len(set(baseline)) or len(varying) != len(set(varying)):
        raise ValueError("Covariate names must be unique.")
    overlap = set(baseline) & set(varying)
    if overlap:
        raise ValueError(f"Covariates have two roles: {sorted(overlap)}.")


def _complete_grid(
    frame: pd.DataFrame,
    id: str,
    time: str,
    subject_ids: tuple[Hashable, ...],
    schedule: tuple[Hashable, ...],
) -> pd.DataFrame:
    """Complete and order the participant-by-wave Cartesian product."""

    index = pd.MultiIndex.from_product([subject_ids, schedule], names=[id, time])
    return frame.set_index([id, time]).reindex(index).reset_index()


def _state_arrays(
    frame: pd.DataFrame,
    outcome: str,
    response: str | None,
    max_state: int,
    missing_value: int,
) -> tuple[IntArray, BoolArray]:
    """Validate counts and return finite states plus their observation mask."""

    if max_state < 1 or 0 <= missing_value <= max_state:
        raise ValueError("max_state and missing_value define an invalid state space.")

    observed = frame[outcome].notna().to_numpy()
    if response:
        supplied = frame[response]
        if not supplied.dropna().isin([0, 1, False, True]).all():
            raise ValueError("response must contain only zero and one.")
        if not np.array_equal(supplied.fillna(0).astype(bool), observed):
            raise ValueError("response must agree with outcome observation.")

    numeric = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
    counts = numeric[observed]
    if np.any(~np.isfinite(counts)):
        raise ValueError("Observed medication counts must be numeric and finite.")
    if np.any(counts < 0) or not np.allclose(counts, np.round(counts)):
        raise ValueError("Observed medication counts must be nonnegative integers.")

    states = np.full(len(frame), missing_value, dtype=int)
    states[observed] = np.minimum(counts.astype(int), max_state)
    return states, observed


def _interval_frame(
    waves: pd.DataFrame,
    observed: BoolArray,
    id: str,
    time: str,
    subject_ids: tuple[Hashable, ...],
    schedule: tuple[Hashable, ...],
    baseline_names: tuple[str, ...],
    varying_names: tuple[str, ...],
) -> pd.DataFrame:
    """Build one predictor row per participant and transition interval."""

    n_subjects, n_intervals = len(subject_ids), len(schedule) - 1
    baseline = waves[waves[time] == schedule[0]]
    origins = waves[waves[time].isin(schedule[:-1])]
    _require_complete(baseline, baseline_names, "baseline")
    _require_complete(origins, varying_names, "interval-start")

    observed = observed.reshape(n_subjects, len(schedule))
    result = pd.DataFrame(
        {
            id: np.repeat(subject_ids, n_intervals),
            "interval": np.tile(np.arange(1, n_intervals + 1), n_subjects),
            "wave_from": np.tile(schedule[:-1], n_subjects),
            "wave_to": np.tile(schedule[1:], n_subjects),
            "observed_from": observed[:, :-1].ravel(),
            "observed_to": observed[:, 1:].ravel(),
        }
    )
    for name in baseline_names:
        result[name] = np.repeat(baseline[name].to_numpy(), n_intervals)
    for name in varying_names:
        result[name] = origins[name].to_numpy()
    return result


def _require_complete(frame: pd.DataFrame, names: tuple[str, ...], label: str) -> None:
    """Require predictors used by the likelihood to be observed."""

    missing = [name for name in names if frame[name].isna().any()]
    if missing:
        raise ValueError(f"Missing {label} covariates: {', '.join(missing)}.")
