"""Wave-level response (observation) frame for nonresponse modeling.

For each participant and each post-baseline wave, one row records whether the
outcome was observed and the observed history available *before* that wave. The
frame is built by a forward sweep: every feature is recorded from history through
wave ``j-1`` and only then updated with wave ``j``, so no future information can
leak into an earlier-wave prediction.

The response model is a diagnostic and robustness tool. Under ignorable MAR it is
omitted from the medication likelihood; it characterizes the observed predictors
of participation and supplies weights and MNAR context. It does not verify MAR.

Example
-------
>>> from panel_transition import PanelData
>>> import pandas as pd
>>> records = pd.DataFrame({
...     "id": [1, 1, 1, 2, 2], "month": [0, 6, 12, 0, 3],
...     "count": [2, 1, 0, 4, 3], "treated": [0, 0, 0, 1, 1]})
>>> panel = PanelData.from_long(records, id="id", time="month", outcome="count",
...     schedule=(0, 3, 6, 9, 12), max_state=6, baseline_covariates=("treated",))
>>> frame = response_frame(panel, baseline=("treated",))
>>> frame.shape[0]                       # 2 subjects x 4 post-baseline waves
8
>>> frame.loc[frame["wave_to"] == 6, "response_previous"].tolist()   # subj 1 missed wave 3
[0, 0]
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .data import PanelData


def response_frame(panel: PanelData, baseline: Sequence[str] = ()) -> pd.DataFrame:
    """Return one row per participant and post-baseline wave with observed history."""

    states, observed = panel.states, panel.observed
    schedule = panel.schedule
    n_subjects, n_waves = states.shape
    base = _baseline_block(panel, tuple(baseline))

    seen = observed[:, 0].astype(int)                 # responses so far (baseline = 1)
    misses = np.zeros(n_subjects, dtype=int)
    ever_returned = np.zeros(n_subjects, dtype=int)
    last_index = np.zeros(n_subjects, dtype=int)      # index of the last observed wave
    last_count = states[:, 0].copy()                  # count at the last observed wave
    prev_count = np.full(n_subjects, -1)              # count at the second-last observed wave

    blocks = []
    for wave in range(1, n_waves):
        has_change = (seen >= 2).astype(int)
        block = base.copy()
        block["wave_to"] = schedule[wave]
        block["response"] = observed[:, wave].astype(int)
        block["response_previous"] = observed[:, wave - 1].astype(int)
        block["responses_seen_prior"] = seen
        block["misses_prior"] = misses
        block["response_fraction_prior"] = seen / wave
        block["ever_missed_prior"] = (misses > 0).astype(int)
        block["ever_returned_after_prior_miss"] = ever_returned
        block["last_observed_count"] = last_count
        block["waves_since_last_observation"] = wave - last_index
        block["last_observed_change"] = np.where(has_change == 1, last_count - prev_count, 0)
        block["has_last_observed_change"] = has_change
        blocks.append(block)

        now = observed[:, wave]                        # update history *after* recording
        ever_returned = np.where(now & (misses > 0), 1, ever_returned)
        prev_count = np.where(now, last_count, prev_count)
        last_count = np.where(now, states[:, wave], last_count)
        last_index = np.where(now, wave, last_index)
        seen = seen + now.astype(int)
        misses = misses + (~now).astype(int)

    return pd.concat(blocks, ignore_index=True)


def _baseline_block(panel: PanelData, baseline: tuple[str, ...]) -> pd.DataFrame:
    """One row per participant with the id and baseline covariates, in panel order."""

    first = panel.interval_frame[panel.interval_frame["interval"] == 1]
    columns = [panel.id_column, *baseline]
    return first[columns].reset_index(drop=True)
