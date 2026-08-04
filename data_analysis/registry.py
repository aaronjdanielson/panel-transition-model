"""Load the registry medication panel into a ``PanelData`` object.

Reads the private long CSV, replaces the registry UUID with a local
``analysis_id``, standardizes the two baseline predictors, and builds the
finite-state panel. No identifiable value leaves this module.

Frozen choices (see ``data_analysis/PLAN.md``): schedule 0/3/6/9/12; state is the
raw count with ``max_state=15`` (no raw value exceeds 15, so ``15`` == "15+");
covariates cannabis, cohort (reference V2), standardized age with a missing
indicator, and standardized baseline count.

Example
-------
>>> panel, scaling = load_panel("data/synthetic_example.csv")
>>> int(panel.glance()["subjects"])
8
"""

from __future__ import annotations

import pandas as pd

from panel_transition import PanelData

SCHEDULE = (0, 3, 6, 9, 12)
MAX_STATE = 15
MODEL_COVARIATES = (
    "cannabis_at_baseline",
    "registry_cohort",
    "age_z",
    "age_missing",
    "baseline_count_z",
)


def load_panel(path: str, max_state: int = MAX_STATE) -> tuple[PanelData, dict[str, float]]:
    """Return the prepared panel and the frozen standardization constants.

    ``max_state`` defaults to the frozen 15 (numerically exact); a lower value
    merges the sparse top counts into one overflow state for inference-stability
    refits, and does not change the standardization.
    """

    frame, scaling = standardize(anonymize(pd.read_csv(path)))
    panel = PanelData.from_long(
        frame,
        id="analysis_id",
        time="month",
        outcome="raw_count",
        response="response",
        schedule=SCHEDULE,
        max_state=max_state,
        baseline_covariates=MODEL_COVARIATES,
    )
    return panel, scaling


def anonymize(frame: pd.DataFrame, id_column: str = "roc_uuid") -> pd.DataFrame:
    """Replace the registry UUID with a stable sequential ``analysis_id``."""

    codes = {uid: index for index, uid in enumerate(pd.unique(frame[id_column]))}
    analysis_id = frame[id_column].map(codes).to_numpy()
    frame = frame.drop(columns=[id_column]).copy()
    frame.insert(0, "analysis_id", analysis_id)
    return frame


def standardize(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add ``age_missing``, ``age_z`` and ``baseline_count_z``; return the constants.

    Constants come from the month-0 rows (age median first, then the mean and
    population sd of the median-filled age). Returning them lets refits and
    bootstraps reuse the same standardization.
    """

    base = frame[frame["month"] == SCHEDULE[0]]
    age = pd.to_numeric(base["age"], errors="coerce")
    median = float(age.median())
    filled = age.fillna(median)
    count = pd.to_numeric(base["baseline_total_medication_count"], errors="coerce")
    scaling = {
        "age_median": median,
        "age_mean": float(filled.mean()),
        "age_sd": float(filled.std(ddof=0)),
        "count_mean": float(count.mean()),
        "count_sd": float(count.std(ddof=0)),
    }

    frame = frame.copy()
    full_age = pd.to_numeric(frame["age"], errors="coerce")
    full_count = pd.to_numeric(frame["baseline_total_medication_count"], errors="coerce")
    frame["age_missing"] = full_age.isna().astype(int)
    frame["age_z"] = (full_age.fillna(median) - scaling["age_mean"]) / scaling["age_sd"]
    frame["baseline_count_z"] = (full_count - scaling["count_mean"]) / scaling["count_sd"]
    return frame, scaling
