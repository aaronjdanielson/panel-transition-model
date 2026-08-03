"""Fixed-parameter MNAR sensitivity grids and tipping-point summaries.

Examples
--------
>>> # grid = fit_mnar_grid(model, panel, lambdas=(-0.5, 0.0, 0.5),
>>> #                      response_formula="response ~ treatment + C(wave_to)")
>>> # grid.table
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .data import PanelData
from .missingness import FixedLambdaSelection
from .model import TransitionModel
from .results import TransitionResults


@dataclass(frozen=True)
class SensitivityResults:
    """Fitted models and tidy results from a fixed-``lambda`` grid."""

    table: pd.DataFrame
    fits: dict[float, TransitionResults]

    def tipping_point(self, column: str, null: float = 0.0) -> pd.Series:
        """Return the first grid interval where a statistic crosses ``null``."""

        if column not in self.table:
            raise ValueError(f"Unknown sensitivity column: {column}.")
        ordered = self.table.sort_values("lambda")
        values = ordered[column].to_numpy(dtype=float) - null
        crossing = np.where(values[:-1] * values[1:] <= 0.0)[0]
        if not len(crossing):
            return pd.Series(
                {"column": column, "null": null, "lambda_low": np.nan, "lambda_high": np.nan},
                name="tipping point",
            )
        index = crossing[0]
        return pd.Series(
            {
                "column": column,
                "null": null,
                "lambda_low": ordered.iloc[index]["lambda"],
                "lambda_high": ordered.iloc[index + 1]["lambda"],
            },
            name="tipping point",
        )

    def plot_data(self) -> pd.DataFrame:
        """Return a copy of the tidy grid for external plotting."""

        return self.table.copy()


def fit_mnar_grid(
    model: TransitionModel,
    data: PanelData,
    *,
    lambdas: Iterable[float],
    response_formula: str,
    state_function: str = "linear",
    post_dropout_waves: int | None = None,
    term: str | None = None,
    estimand: Callable[[TransitionResults], float] | None = None,
    warm_start: bool = True,
    **fit_options,
) -> SensitivityResults:
    """Fit fixed-``lambda`` selection models by direct FIML.

    ``post_dropout_waves`` controls how many terminal nonresponse indicators
    enter each joint likelihood. ``None`` includes the full scheduled suffix.
    """

    values = tuple(float(value) for value in lambdas)
    if not values or len(set(values)) != len(values):
        raise ValueError("lambdas must contain unique values.")

    rows: list[dict[str, object]] = []
    fits: dict[float, TransitionResults] = {}
    start = None

    for lambda_value in values:
        selection = FixedLambdaSelection(
            response_formula,
            lambda_value=lambda_value,
            state_function=state_function,
            post_dropout_waves=post_dropout_waves,
        )
        fitted = replace(model, missingness=selection).fit(
            data,
            method="fiml",
            start_params=start,
            **fit_options,
        )
        fits[lambda_value] = fitted
        row: dict[str, object] = {
            "lambda": lambda_value,
            "response_odds_ratio": np.exp(lambda_value),
            "log_likelihood": fitted.loglike,
            "converged": fitted.converged,
        }
        if term:
            if term not in fitted.params:
                raise ValueError(f"Unknown coefficient name: {term}.")
            row.update(
                {
                    "estimate": fitted.params[term],
                    "std_error": fitted.bse[term],
                    "p_value": fitted.pvalues[term],
                }
            )
        if estimand:
            row["estimand"] = float(estimand(fitted))
        rows.append(row)
        start = fitted.raw_params if warm_start else None

    return SensitivityResults(pd.DataFrame(rows), fits)
