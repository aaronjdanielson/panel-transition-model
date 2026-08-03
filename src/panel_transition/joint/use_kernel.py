"""Binary cannabis-use transition ``P_A(a' = 1 | a, s)`` as a logistic model.

The use hazard depends on the current use ``a`` and the current medication level
``s`` through an anchored state basis ``f(s)``. A positive ``prev_use`` coefficient
means users tend to stay users (persistence); the intercept sets the initiation
hazard for a non-user at medication level zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class UseTransition:
    """logit P(a'=1 | a, s) = intercept + prev_use * a + f(s) @ state_coef."""

    state_basis: FloatArray

    @property
    def n_states(self) -> int:
        """Number of medication levels ``M`` spanned by the state basis."""

        return self.state_basis.shape[0]

    @property
    def size(self) -> int:
        """Intercept, previous-use effect, and one coefficient per basis column."""

        return 2 + self.state_basis.shape[1]

    @property
    def names(self) -> tuple[str, ...]:
        """Human-readable coefficient names in parameter order."""

        state = tuple(f"use[state{j}]" for j in range(self.state_basis.shape[1]))
        return ("use[intercept]", "use[prev_use]", *state)

    def start_params(self) -> FloatArray:
        """Deterministic zero start (uniform initiation and persistence)."""

        return np.zeros(self.size)

    def probabilities(self, params: FloatArray, n_subjects: int, n_intervals: int) -> FloatArray:
        """Return P(a'=1 | a, s) with shape ``(subjects, intervals, 2, M)``.

        The last two axes index the origin use ``a`` and origin medication ``s``.
        The kernel currently has no interval covariates, so it is broadcast across
        participants and intervals.
        """

        params = np.asarray(params, dtype=float)
        intercept, prev_use = params[0], params[1]
        state_eta = self.state_basis @ params[2:]
        eta = np.stack([intercept + state_eta, intercept + prev_use + state_eta])
        probability = expit(eta)
        return np.broadcast_to(probability, (n_subjects, n_intervals, 2, self.n_states))
