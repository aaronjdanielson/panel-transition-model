"""Structural stay-inflation for the finite-state transition kernel.

The plain ordinal kernel ``q(s, s')`` can under-predict the probability of
remaining in the same state from one wave to the next. Stay-inflation mixes an
extra point mass onto the diagonal:

    ``p(s, s') = (1 - rho) q(s, s') + rho * 1[s' == s]``,   ``logit(rho) = gamma0``.

``rho`` is an interval-specific extra probability of staying. The mixture leaves
every row summing to one, so the forward and backward recursions are unchanged
and the cost stays ``O(n J M^2)``. The first specification is a single intercept
``gamma0`` (a constant ``rho``); a later design can replace it with covariates.

Examples
--------
>>> import numpy as np
>>> q = np.full((1, 1, 2, 2), 0.5)
>>> ConstantStayInflation().inflate(q, np.array([0.0]))[0, 0]
array([[0.75, 0.25],
       [0.25, 0.75]])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from .state_effects import StateBasis

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class NoStayInflation:
    """The plain kernel: no extra staying mass and no parameters."""

    n_parameters: int = 0
    names: tuple[str, ...] = ()

    @property
    def start_params(self) -> FloatArray:
        """Empty starting vector."""

        return np.zeros(0, dtype=float)

    def inflate(self, kernel: FloatArray, params: FloatArray, covariates=None) -> FloatArray:
        """Return the kernel unchanged."""

        return np.asarray(kernel, dtype=float)


@dataclass(frozen=True)
class ConstantStayInflation:
    """One intercept ``gamma0`` giving a constant ``rho = expit(gamma0)``."""

    n_parameters: int = 1
    names: tuple[str, ...] = ("stay_inflation[logit_rho]",)

    @property
    def start_params(self) -> FloatArray:
        """Start near the plain kernel (``rho`` about 0.1)."""

        return np.array([-2.2], dtype=float)

    def inflate(self, kernel: FloatArray, params: FloatArray, covariates=None) -> FloatArray:
        """Mix a diagonal point mass ``rho`` into every transition matrix."""

        q = np.asarray(kernel, dtype=float)
        rho = float(expit(params[0]))
        identity = np.eye(q.shape[-1], dtype=float)
        return (1.0 - rho) * q + rho * identity


@dataclass(frozen=True)
class StateStayInflation:
    """State-dependent staying: ``logit(rho(s)) = gamma0 + f(s)'gamma``.

    The extra staying mass is allowed to vary with the previous state through a
    reused :class:`StateBasis`, so a single global ``rho`` is not forced onto
    every state. An intercept is prepended to the basis.

    Examples
    --------
    >>> from panel_transition.state_effects import linear
    >>> spec = StateStayInflation(linear(3))
    >>> spec.n_parameters
    2
    >>> spec.names
    ('stay_inflation[Intercept]', 'stay_inflation[state]')
    """

    basis: StateBasis

    @property
    def design(self) -> FloatArray:
        """Design matrix over previous states: intercept then basis columns."""

        return np.column_stack([np.ones(self.basis.n_states), self.basis.matrix])

    @property
    def n_parameters(self) -> int:
        """Intercept plus one coefficient per basis column."""

        return self.design.shape[1]

    @property
    def names(self) -> tuple[str, ...]:
        """Reported coefficient names for the staying design."""

        return ("stay_inflation[Intercept]",) + tuple(
            f"stay_inflation[{name}]" for name in self.basis.names
        )

    @property
    def start_params(self) -> FloatArray:
        """Start near a small constant ``rho`` (intercept about -2.2, zero slopes)."""

        start = np.zeros(self.n_parameters, dtype=float)
        start[0] = -2.2
        return start

    def inflate(self, kernel: FloatArray, params: FloatArray, covariates=None) -> FloatArray:
        """Mix a per-previous-state point mass ``rho(s)`` into every matrix."""

        q = np.asarray(kernel, dtype=float)
        rho = expit(self.design @ np.asarray(params, dtype=float))  # one rho per state
        identity = np.eye(q.shape[-1], dtype=float)
        return (1.0 - rho)[:, None] * q + rho[:, None] * identity


@dataclass(frozen=True)
class WaveStayInflation:
    """Stay probability varying linearly with follow-up time.

    ``logit rho_j = gamma0 + gamma1 * (month_j - month_1) / 3`` -- one extra
    parameter asking whether structural persistence rises or falls over the year.
    Prepared against the panel so it knows the interval times.
    """

    def prepare(self, data, design) -> "PreparedWaveStayInflation":
        months = np.asarray(data.schedule[1:], dtype=float)
        return PreparedWaveStayInflation((months - months[0]) / 3.0)


@dataclass(frozen=True)
class PreparedWaveStayInflation:
    """``WaveStayInflation`` bound to the interval times."""

    centered_month: FloatArray
    n_parameters: int = 2
    names: tuple[str, ...] = ("stay_inflation[Intercept]", "stay_inflation[month]")

    @property
    def start_params(self) -> FloatArray:
        return np.array([-2.2, 0.0], dtype=float)

    def inflate(self, kernel: FloatArray, params: FloatArray, covariates=None) -> FloatArray:
        q = np.asarray(kernel, dtype=float)
        rho = expit(params[0] + params[1] * self.centered_month)     # one rho per interval
        identity = np.eye(q.shape[-1], dtype=float)
        weight = rho[None, :, None, None]                            # broadcast over subjects
        return (1.0 - weight) * q + weight * identity


@dataclass(frozen=True)
class CannabisStayInflation:
    """Stay probability differing by a baseline exposure indicator.

    ``logit rho_i = gamma0 + gamma1 * A_i`` -- one extra parameter asking whether
    the exact-no-change probability differs for exposed participants, distinct from
    exposure shifting the destination state through the ordinal kernel.
    """

    column: str = "cannabis_at_baseline"

    def prepare(self, data, design) -> "PreparedCannabisStayInflation":
        return PreparedCannabisStayInflation(list(design.names).index(self.column))


@dataclass(frozen=True)
class PreparedCannabisStayInflation:
    """``CannabisStayInflation`` bound to the exposure column index.

    The exposure is read from the covariate array at inflate time (not baked in),
    so the same fitted model scores held-out participants correctly.
    """

    column_index: int
    n_parameters: int = 2
    names: tuple[str, ...] = ("stay_inflation[Intercept]", "stay_inflation[cannabis]")

    @property
    def start_params(self) -> FloatArray:
        return np.array([-2.2, 0.0], dtype=float)

    def inflate(self, kernel: FloatArray, params: FloatArray, covariates=None) -> FloatArray:
        q = np.asarray(kernel, dtype=float)
        exposure = np.asarray(covariates, dtype=float)[:, 0, self.column_index]  # one value per subject
        rho = expit(params[0] + params[1] * exposure)
        identity = np.eye(q.shape[-1], dtype=float)
        weight = rho[:, None, None, None]                            # broadcast over intervals
        return (1.0 - weight) * q + weight * identity
