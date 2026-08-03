"""Descriptive attrition tables for longitudinal medication studies.

Wave-level nonresponse and permanent dropout are reported separately because a
missed visit is not necessarily dropout when a participant can return later.

Examples
--------
>>> # report = dropout_tables(
>>> #     panel, cannabis="cannabis_baseline", cohort="cohort"
>>> # )
>>> # report.by_wave[["wave", "response_rate"]]
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import pandas as pd

from ._descriptive import BASELINE_COUNT, analysis_frame, columns, divide
from .data import PanelData
from .distributions import (
    baseline_distribution,
    baseline_distribution_by_wave,
    medication_count_by_wave,
    medication_distribution,
)


@dataclass(frozen=True)
class DropoutTables:
    """The six prespecified descriptive tables for the paper."""

    by_wave: pd.DataFrame
    by_cannabis: pd.DataFrame
    by_baseline_count: pd.DataFrame
    by_cohort_cannabis: pd.DataFrame
    medication_count_by_wave: pd.DataFrame
    cannabis_distribution_by_wave: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        """Return copies keyed by stable output names."""

        return {
            field.name: getattr(self, field.name).copy()
            for field in fields(self)
        }


def dropout_tables(
    data: PanelData,
    *,
    cannabis: str,
    cohort: str,
) -> DropoutTables:
    """Build the six prespecified dropout and composition tables."""

    frame = analysis_frame(data, (cannabis, cohort))
    return DropoutTables(
        by_wave=_dropout_table(frame, ()),
        by_cannabis=_dropout_table(frame, (cannabis,)),
        by_baseline_count=_dropout_table(frame, (BASELINE_COUNT,)),
        by_cohort_cannabis=_dropout_table(frame, (cohort, cannabis)),
        medication_count_by_wave=medication_distribution(frame, data),
        cannabis_distribution_by_wave=baseline_distribution(
            frame, data, cannabis
        ),
    )


def dropout_by_wave(
    data: PanelData,
    *,
    by: str | Sequence[str] = (),
) -> pd.DataFrame:
    """Summarize response, temporary misses, and permanent dropout by wave.

    ``n_missing`` is contemporaneous nonresponse. ``n_new_dropout`` is the
    first wave after a participant's final observed outcome. This retrospective
    distinction prevents an intermittent missed visit from being called
    dropout.
    """

    groups = columns(by)
    return _dropout_table(analysis_frame(data, groups), groups)


def _dropout_table(
    frame: pd.DataFrame,
    groups: Sequence[str],
) -> pd.DataFrame:
    """Aggregate one prepared analysis frame into a tidy attrition table."""

    keys = ["wave", *groups]
    table = (
        frame.groupby(keys, observed=True, dropna=False, sort=False)
        .agg(
            n_total=("observed", "size"),
            n_observed=("observed", "sum"),
            n_missing=("missing", "sum"),
            n_temporary_miss=("temporary_miss", "sum"),
            n_at_risk=("at_risk", "sum"),
            n_new_dropout=("new_dropout", "sum"),
            n_cumulative_dropout=("cumulative_dropout", "sum"),
        )
        .reset_index()
    )
    table["response_rate"] = table["n_observed"] / table["n_total"]
    table["nonresponse_rate"] = table["n_missing"] / table["n_total"]
    table["dropout_hazard"] = divide(
        table["n_new_dropout"], table["n_at_risk"]
    )
    table["cumulative_dropout_rate"] = (
        table["n_cumulative_dropout"] / table["n_total"]
    )
    return table
