"""Basis functions for the previous medication state.

Every basis is anchored at state zero, so ``f(0) = 0`` and the state
terms cannot duplicate the ordinal thresholds.

Examples
--------
>>> basis = categorical(max_state=3)
>>> basis.names
('state[1]', 'state[2]', 'state[3+]')
>>> basis.matrix.shape
(4, 3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from patsy import dmatrix
from scipy.linalg import qr

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class StateBasis:
    """Validated basis matrix for ``f(previous_state)``.

    Parameters
    ----------
    matrix:
        Basis values with one row per state and one column per coefficient.
    names:
        Human-readable coefficient names.
    label:
        Short description used in model summaries.
    """

    matrix: FloatArray
    names: tuple[str, ...]
    label: str

    def __post_init__(self) -> None:
        values = np.asarray(self.matrix, dtype=float)
        if values.ndim != 2 or values.shape[0] < 2:
            raise ValueError("matrix must have one row per state and at least two rows.")
        if values.shape[1] != len(self.names):
            raise ValueError("names must contain one entry per basis column.")
        if not np.all(np.isfinite(values)):
            raise ValueError("matrix must contain only finite values.")
        if not np.allclose(values[0], 0.0):
            raise ValueError("The state basis must be anchored so that f(0) = 0.")
        if values.shape[1] and np.linalg.matrix_rank(values) < values.shape[1]:
            raise ValueError("The state basis is not full column rank.")

        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "matrix", values)

    @property
    def n_states(self) -> int:
        """Number of medication-count states."""

        return self.matrix.shape[0]

    @property
    def n_terms(self) -> int:
        """Number of coefficients used by the basis."""

        return self.matrix.shape[1]


def linear(max_state: int) -> StateBasis:
    """Return ``f(s) = theta * s``.

    Examples
    --------
    >>> linear(3).matrix.ravel().tolist()
    [0.0, 1.0, 2.0, 3.0]
    """

    states = _states(max_state)
    return StateBasis(states[:, None], ("state",), "linear")


def log1p(max_state: int) -> StateBasis:
    """Return ``f(s) = theta * log(1 + s)``.

    Examples
    --------
    >>> round(float(log1p(2).matrix[-1, 0]), 3)
    1.099
    """

    states = _states(max_state)
    return StateBasis(np.log1p(states)[:, None], ("log1p(state)",), "log1p")


def categorical(max_state: int) -> StateBasis:
    """Return one indicator for each nonzero state.

    State zero is the reference. The final coefficient name includes ``+``
    because the final state is normally an overflow category.

    Examples
    --------
    >>> categorical(2).matrix.tolist()
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    """

    _validate_max_state(max_state)
    matrix = np.eye(max_state + 1, dtype=float)[:, 1:]
    names = tuple(
        f"state[{state}{'+' if state == max_state else ''}]"
        for state in range(1, max_state + 1)
    )
    return StateBasis(matrix, names, "categorical")


def piecewise(max_state: int, knots: Sequence[float]) -> StateBasis:
    """Return a continuous piecewise-linear basis.

    The columns are ``s`` and ``max(s - knot, 0)`` for each knot.

    Examples
    --------
    >>> piecewise(4, knots=(2,)).matrix.tolist()
    [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 1.0], [4.0, 2.0]]
    """

    states = _states(max_state)
    knot_values = _validate_knots(knots, max_state)
    columns = [states, *(np.maximum(states - knot, 0.0) for knot in knot_values)]
    names = ("state", *(f"state_after_{_format_number(knot)}" for knot in knot_values))
    return StateBasis(np.column_stack(columns), tuple(names), "piecewise linear")


def natural_spline(max_state: int, df: int = 3) -> StateBasis:
    """Return a centered natural-cubic-spline basis from Patsy.

    Patsy's ``cr`` transform supplies the spline construction. Subtracting the
    state-zero row gives the identifying constraint ``f(0) = 0``.

    Examples
    --------
    >>> basis = natural_spline(max_state=6, df=3)
    >>> basis.matrix.shape
    (7, 3)
    >>> basis.matrix[0].tolist()
    [0.0, 0.0, 0.0]
    """

    _validate_max_state(max_state)
    if not isinstance(df, int) or not 2 <= df <= max_state:
        raise ValueError("df must be an integer between 2 and max_state.")

    states = _states(max_state)
    formula = f'0 + cr(state, df={df}, constraints="center")'
    design = dmatrix(formula, {"state": states}, return_type="dataframe")
    matrix = np.asarray(design, dtype=float)
    matrix = matrix - matrix[0]  # avoid in-place mutation of a read-only patsy array

    names = tuple(f"state_spline[{index + 1}]" for index in range(matrix.shape[1]))
    matrix, names = _independent_columns(matrix, names)
    return StateBasis(matrix, names, f"natural spline ({df} df)")


def _states(max_state: int) -> FloatArray:
    """Return the finite state grid after validating its upper state."""

    _validate_max_state(max_state)
    return np.arange(max_state + 1, dtype=float)


def _validate_max_state(max_state: int) -> None:
    """Validate the largest finite-state code."""

    if not isinstance(max_state, int) or max_state < 1:
        raise ValueError("max_state must be a positive integer.")


def _validate_knots(knots: Sequence[float], max_state: int) -> tuple[float, ...]:
    """Return sorted, unique interior knots."""

    values = tuple(float(knot) for knot in knots)
    if not values:
        raise ValueError("At least one knot is required.")
    if tuple(sorted(set(values))) != values:
        raise ValueError("knots must be unique and strictly increasing.")
    if values[0] <= 0 or values[-1] >= max_state:
        raise ValueError("knots must lie strictly inside the state range.")
    return values


def _independent_columns(
    matrix: FloatArray,
    names: tuple[str, ...],
) -> tuple[FloatArray, tuple[str, ...]]:
    """Remove numerically dependent columns with rank-revealing QR."""

    _, upper, pivots = qr(matrix, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(upper))
    tolerance = np.finfo(float).eps * max(matrix.shape) * diagonal.max(initial=0.0)
    rank = int(np.sum(diagonal > tolerance))
    keep = np.sort(pivots[:rank])
    return matrix[:, keep], tuple(names[index] for index in keep)


def _format_number(value: float) -> str:
    """Format a knot compactly for a coefficient name."""

    return f"{value:g}".replace("-", "minus_").replace(".", "_")
