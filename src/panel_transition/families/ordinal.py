"""Proportional-odds ordinal transition family.

    logit P(S_ij <= k | S_i,j-1 = s, x_ij) = kappa_k - f(s) - x_ij' beta.

The ordered thresholds act as the intercepts, so the design carries no intercept.
This family reproduces the original hard-coded ordinal behaviour and still exposes
its :class:`ParameterLayout` as ``layout`` for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from ..data import PanelData
from ..features import TransitionDesign
from ..likelihood import (
    ParameterLayout,
    ordered_thresholds,
    transition_probabilities,
    unconstrained_thresholds,
)
from ..state_effects import StateBasis

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Ordinal:
    """Ordinal-family specification: a previous-state basis ``f(s)``."""

    state_effect: StateBasis

    def prepare(self, data: PanelData, design: TransitionDesign) -> "PreparedOrdinal":
        """Bind the family to a panel and design after checking the state space."""

        if self.state_effect.n_states != data.n_states:
            raise ValueError("state_effect and data must use the same state space.")
        layout = ParameterLayout(
            n_thresholds=data.n_states - 1,
            n_state_terms=self.state_effect.n_terms,
            n_covariates=len(design.names),
        )
        return PreparedOrdinal(data, design, self.state_effect, layout)


@dataclass(frozen=True)
class PreparedOrdinal:
    """Ordinal family bound to a panel and design."""

    data: PanelData
    design: TransitionDesign
    state_effect: StateBasis
    layout: ParameterLayout

    @property
    def label(self) -> str:
        return f"ordinal ({self.state_effect.label})"

    @property
    def size(self) -> int:
        return self.layout.size

    @property
    def names(self) -> tuple[str, ...]:
        labels = self.data.state_labels
        thresholds = tuple(
            f"threshold[{labels[k]}|{labels[k + 1]}]" for k in range(self.layout.n_thresholds)
        )
        return (*thresholds, *self.state_effect.names, *self.design.names)

    @property
    def reparameterized(self) -> tuple[int, ...]:
        """The ordered thresholds; their raw increments are not reported directly."""

        return tuple(range(self.layout.n_thresholds))

    def group_slices(self) -> dict[str, slice]:
        threshold_end = self.layout.n_thresholds
        state_end = threshold_end + self.layout.n_state_terms
        return {
            "thresholds": slice(0, threshold_end),
            "state_effect": slice(threshold_end, state_end),
            "covariates": slice(state_end, self.size),
        }

    def start_params(self) -> FloatArray:
        """Empirical thresholds from the follow-up state distribution; zero slopes."""

        observed = self.data.states[:, 1:][self.data.observed[:, 1:]]
        counts = np.bincount(observed, minlength=self.data.n_states).astype(float) + 0.5
        cumulative = np.cumsum(counts)[:-1] / counts.sum()
        thresholds = np.log(cumulative / (1.0 - cumulative))
        params = np.zeros(self.size, dtype=float)
        params[: self.layout.n_thresholds] = unconstrained_thresholds(thresholds)
        return params

    def probabilities(self, params: FloatArray, covariates: FloatArray) -> FloatArray:
        return transition_probabilities(params, covariates, self.state_effect.matrix, self.layout)

    def natural_params(self, raw: FloatArray) -> FloatArray:
        thresholds, state_coef, covariate_coef = self.layout.split(raw)
        return np.concatenate([ordered_thresholds(thresholds), state_coef, covariate_coef])

    def natural_jacobian(self, raw: FloatArray) -> FloatArray:
        raw_thresholds, _, _ = self.layout.split(raw)
        jacobian = np.eye(self.size, dtype=float)
        n = self.layout.n_thresholds
        jacobian[:n, :n] = 0.0
        jacobian[:n, 0] = 1.0
        for column in range(1, n):
            jacobian[column:, column] = expit(raw_thresholds[column])
        return jacobian
