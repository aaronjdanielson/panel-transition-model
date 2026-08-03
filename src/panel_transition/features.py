"""R-style covariate design matrices for transition models.

Patsy performs formula parsing and categorical coding. The ordinary formula
intercept is removed only after Patsy creates reference-coded terms, because
the ordinal thresholds already supply the model intercepts.

Examples
--------
>>> import pandas as pd
>>> frame = pd.DataFrame({
...     "id": [1, 1, 2, 2],
...     "wave": [3, 6, 3, 6],
...     "treatment": [0, 0, 1, 1],
... })
>>> design = build_transition_design(
...     "outcome ~ treatment + C(wave)",
...     frame,
...     id_column="id",
...     interval_column="wave",
...     intervals=(3, 6),
... )
>>> design.values.shape
(2, 2, 2)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from patsy import DesignInfo, ModelDesc, build_design_matrices, dmatrix

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TransitionDesign:
    """Covariate array and reusable Patsy metadata.

    Parameters
    ----------
    values:
        Covariates with shape ``(subjects, intervals, terms)``.
    names:
        Coefficient names in column order.
    design_info:
        Patsy metadata used to transform prediction data identically.
    subject_ids:
        Participant order represented by the first array axis.
    intervals:
        Scheduled destination-wave order represented by the second axis.
    formula:
        Original R-style model formula.
    """

    values: FloatArray
    names: tuple[str, ...]
    design_info: DesignInfo
    subject_ids: tuple[Hashable, ...]
    intervals: tuple[Hashable, ...]
    formula: str

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        expected = (len(self.subject_ids), len(self.intervals), len(self.names))
        if values.shape != expected:
            raise ValueError(f"values must have shape {expected}.")
        if not np.all(np.isfinite(values)):
            raise ValueError("values must contain only finite covariates.")

        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "values", values)

    def transform(
        self,
        frame: pd.DataFrame,
        *,
        id_column: str,
        interval_column: str,
    ) -> FloatArray:
        """Apply the fitted formula coding to a new complete interval panel.

        Examples
        --------
        >>> # `new_values = design.transform(new_frame, id_column="id", interval_column="wave")`
        """

        ordered = _complete_grid(
            frame,
            id_column,
            interval_column,
            self.subject_ids,
            self.intervals,
        )
        matrix = build_design_matrices(
            [self.design_info],
            ordered,
            NA_action="raise",
            return_type="dataframe",
        )[0]
        return np.asarray(matrix, dtype=float).reshape(
            len(self.subject_ids),
            len(self.intervals),
            len(self.names),
        )

    def transform_new(
        self,
        frame: pd.DataFrame,
        *,
        id_column: str,
        interval_column: str,
        subject_ids: Sequence[Hashable],
        intervals: Sequence[Hashable],
    ) -> FloatArray:
        """Apply the fitted coding to a *new* panel with its own participants.

        Unlike :meth:`transform`, the grid is built over ``subject_ids`` rather
        than the training participants, and the trained ``design_info`` supplies
        the columns --- so held-out folds keep the fitted coding even when a
        covariate is constant within the fold (no refit, no rank check).
        """

        ordered = _complete_grid(frame, id_column, interval_column, subject_ids, intervals)
        matrix = build_design_matrices(
            [self.design_info], ordered, NA_action="raise", return_type="dataframe"
        )[0]
        return np.asarray(matrix, dtype=float).reshape(
            len(subject_ids), len(intervals), len(self.names)
        )


def build_transition_design(
    formula: str,
    frame: pd.DataFrame,
    *,
    id_column: str,
    interval_column: str,
    intervals: Sequence[Hashable],
) -> TransitionDesign:
    """Build an intercept-free transition design from an R-style formula.

    The frame must contain one row for every participant and destination wave.
    Formulas may include a response, as in ``"count ~ treatment + C(wave)"``;
    only the right-hand side is used.

    Examples
    --------
    >>> # `design = build_transition_design("y ~ a + C(wave)", frame,`
    >>> # `                                 id_column="id", interval_column="wave",`
    >>> # `                                 intervals=(3, 6, 9, 12))`
    """

    _require_columns(frame, id_column, interval_column)
    subject_ids = tuple(pd.unique(frame[id_column]))
    interval_order = tuple(intervals)
    if not subject_ids:
        raise ValueError("frame must contain at least one participant.")
    if not interval_order or len(set(interval_order)) != len(interval_order):
        raise ValueError("intervals must be a nonempty sequence of unique values.")

    ordered = _complete_grid(
        frame,
        id_column,
        interval_column,
        subject_ids,
        interval_order,
    )
    full = dmatrix(
        _right_hand_side(formula),
        ordered,
        NA_action="raise",
        return_type="dataframe",
    )
    if "Intercept" not in full.design_info.column_names:
        raise ValueError(
            "Use an ordinary R formula with an intercept; the package removes "
            "it after Patsy creates reference-coded terms."
        )

    terms = [name for name in full.design_info.term_names if name != "Intercept"]
    design_info = full.design_info.subset(terms)
    matrix = build_design_matrices(
        [design_info],
        ordered,
        NA_action="raise",
        return_type="dataframe",
    )[0]
    values = np.asarray(matrix, dtype=float)
    _validate_rank(values, tuple(matrix.design_info.column_names))

    names = tuple(matrix.design_info.column_names)
    values = values.reshape(len(subject_ids), len(interval_order), len(names))
    return TransitionDesign(
        values=values,
        names=names,
        design_info=design_info,
        subject_ids=subject_ids,
        intervals=interval_order,
        formula=formula,
    )


def _right_hand_side(formula: str) -> str:
    """Return a one-sided Patsy formula while preserving its terms."""

    description = ModelDesc.from_formula(formula)
    return ModelDesc([], description.rhs_termlist).describe()


def _complete_grid(
    frame: pd.DataFrame,
    id_column: str,
    interval_column: str,
    subject_ids: Sequence[Hashable],
    intervals: Sequence[Hashable],
) -> pd.DataFrame:
    """Order a complete participant-by-interval frame or fail clearly."""

    _require_columns(frame, id_column, interval_column)
    if frame.duplicated([id_column, interval_column]).any():
        raise ValueError("frame contains duplicate participant-interval rows.")

    index = pd.MultiIndex.from_product(
        [subject_ids, intervals],
        names=[id_column, interval_column],
    )
    indexed = frame.set_index([id_column, interval_column])
    if not index.isin(indexed.index).all():
        raise ValueError("frame must contain every requested participant-interval row.")
    return indexed.reindex(index).reset_index()


def _require_columns(frame: pd.DataFrame, *columns: str) -> None:
    """Fail clearly when panel index columns are absent."""

    missing = set(columns) - set(frame.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"frame is missing required columns: {names}.")


def _validate_rank(matrix: FloatArray, names: tuple[str, ...]) -> None:
    """Reject aliased covariates before numerical estimation begins."""

    if not names:
        return
    rank = np.linalg.matrix_rank(matrix)
    if rank < len(names):
        raise ValueError(
            f"The covariate design is rank deficient ({rank} of {len(names)} columns)."
        )
