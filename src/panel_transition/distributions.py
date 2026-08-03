"""Medication-count and respondent-composition summaries by wave."""

from __future__ import annotations

import pandas as pd

from ._descriptive import analysis_frame, divide
from .data import PanelData


def medication_count_by_wave(
    data: PanelData,
    *,
    collapse_overflow: bool = True,
) -> pd.DataFrame:
    """Return the medication-count distribution among respondents by wave.

    By default, counts use the finite-state support, including the final
    overflow category. Set ``collapse_overflow=False`` for raw counts.
    """

    if not collapse_overflow:
        return _raw_medication_distribution(data)
    return medication_distribution(analysis_frame(data, ()), data)


def baseline_distribution_by_wave(
    data: PanelData,
    variable: str,
) -> pd.DataFrame:
    """Return respondent composition and retention for a baseline variable."""

    return baseline_distribution(analysis_frame(data, (variable,)), data, variable)


def medication_distribution(
    frame: pd.DataFrame,
    data: PanelData,
) -> pd.DataFrame:
    """Summarize the finite-state count distribution among respondents."""

    observed = frame[frame["observed"]]
    counts = observed.groupby(
        ["wave", "medication_count"], observed=False, sort=False
    ).size()
    index = pd.MultiIndex.from_product(
        [data.schedule, data.state_labels],
        names=["wave", "medication_count"],
    )
    table = counts.reindex(index, fill_value=0).rename("n").reset_index()
    totals = frame.groupby("wave", sort=False)["observed"].sum()
    table["n_observed"] = table["wave"].map(totals).astype(int)
    table["n_total"] = data.n_subjects
    table["share_among_observed"] = divide(table["n"], table["n_observed"])
    table["share_of_cohort"] = table["n"] / table["n_total"]
    return table


def baseline_distribution(
    frame: pd.DataFrame,
    data: PanelData,
    variable: str,
) -> pd.DataFrame:
    """Summarize a baseline group's composition among wave respondents."""

    levels = tuple(pd.unique(frame[variable]))
    observed = frame[frame["observed"]]
    counts = observed.groupby(["wave", variable], sort=False).size()
    index = pd.MultiIndex.from_product(
        [data.schedule, levels], names=["wave", variable]
    )
    table = counts.reindex(index, fill_value=0).rename("n_respondents").reset_index()

    wave_totals = observed.groupby("wave").size()
    group_totals = frame[frame["wave_index"].eq(0)].groupby(variable).size()
    table["n_wave_respondents"] = table["wave"].map(wave_totals).fillna(0).astype(int)
    table["n_baseline_group"] = table[variable].map(group_totals).astype(int)
    table["share_among_respondents"] = divide(
        table["n_respondents"], table["n_wave_respondents"]
    )
    table["retention_rate"] = table["n_respondents"] / table["n_baseline_group"]
    return table


def _raw_medication_distribution(data: PanelData) -> pd.DataFrame:
    """Summarize uncollapsed observed medication counts."""

    frame = data.wave_frame[[data.time_column, data.outcome_column]].rename(
        columns={
            data.time_column: "wave",
            data.outcome_column: "medication_count",
        }
    )
    observed = frame.dropna(subset=["medication_count"])
    table = (
        observed.groupby(["wave", "medication_count"], sort=False)
        .size()
        .rename("n")
        .reset_index()
    )
    totals = observed.groupby("wave").size()
    table["n_observed"] = table["wave"].map(totals).astype(int)
    table["n_total"] = data.n_subjects
    table["share_among_observed"] = table["n"] / table["n_observed"]
    table["share_of_cohort"] = table["n"] / table["n_total"]
    return table
