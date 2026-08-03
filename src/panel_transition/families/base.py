"""The transition-family interface.

A *family* turns outcome parameters and interval covariates into one-step
transition matrices ``P_ij`` with shape ``(subjects, intervals, states, states)``.
Everything downstream --- the forward/backward recursion, EM, missingness
weighting, and trajectory estimands --- consumes only those matrices, so a new
outcome distribution is added by writing a family, not by touching the likelihood.

A prepared family owns its own parameter block: how many parameters it has, their
reported names, how to start them, and how to map the unconstrained (raw) scale
the optimiser sees to the reported (natural) scale.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@runtime_checkable
class PreparedFamily(Protocol):
    """One-step transition distribution bound to a panel and a design."""

    label: str

    @property
    def size(self) -> int:
        """Number of outcome parameters this family owns."""

    @property
    def names(self) -> tuple[str, ...]:
        """Reported coefficient names, in raw-parameter order."""

    @property
    def reparameterized(self) -> tuple[int, ...]:
        """Indices whose raw and reported scales differ (unsafe to profile)."""

    def group_slices(self) -> dict[str, slice]:
        """Named parameter blocks for R-style summary sections."""

    def start_params(self) -> FloatArray:
        """Deterministic starting values for the outcome parameters."""

    def probabilities(self, params: FloatArray, covariates: FloatArray) -> FloatArray:
        """Return transition matrices for ``covariates`` of shape (n, J, terms)."""

    def natural_params(self, raw: FloatArray) -> FloatArray:
        """Map raw parameters to the reported scale."""

    def natural_jacobian(self, raw: FloatArray) -> FloatArray:
        """Return the ``size x size`` Jacobian of :meth:`natural_params`."""
