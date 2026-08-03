"""Generic structural stay-inflation wrapper.

Any base family builds a transition matrix ``Q_ij``; wrapping it adds an extra
probability ``rho_ij`` of remaining in the same state,

    P_ij = rho_ij * I + (1 - rho_ij) * Q_ij,

which keeps each row summing to one. The wrapper is family-agnostic, so an ordinal
and a negative-binomial kernel gain persistence through the same code. The
``rho`` specification (its parameters, names, and ``inflate`` rule) is supplied by
the objects in :mod:`panel_transition.stay_inflation`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data import PanelData
from ..features import TransitionDesign
from ..stay_inflation import ConstantStayInflation

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class StayInflated:
    """Wrap a base family with a structural stay term."""

    base: Any
    inflation: Any = field(default_factory=ConstantStayInflation)

    def prepare(self, data: PanelData, design: TransitionDesign) -> "PreparedStayInflated":
        inflation = self.inflation
        if hasattr(inflation, "prepare"):                 # covariate-dependent rho needs the panel
            inflation = inflation.prepare(data, design)
        return PreparedStayInflated(self.base.prepare(data, design), inflation)


@dataclass(frozen=True)
class PreparedStayInflated:
    """A prepared base family plus a structural stay block appended to its parameters."""

    base: Any
    inflation: Any

    @property
    def label(self) -> str:
        return f"{self.base.label} + stay"

    @property
    def size(self) -> int:
        return self.base.size + self.inflation.n_parameters

    @property
    def names(self) -> tuple[str, ...]:
        return (*self.base.names, *self.inflation.names)

    @property
    def reparameterized(self) -> tuple[int, ...]:
        """The stay parameters are on the identity scale, so only the base's carry over."""

        return self.base.reparameterized

    def group_slices(self) -> dict[str, slice]:
        slices = dict(self.base.group_slices())
        if self.inflation.n_parameters:
            slices["stay_inflation"] = slice(self.base.size, self.size)
        return slices

    def start_params(self) -> FloatArray:
        return np.concatenate([self.base.start_params(), self.inflation.start_params])

    def _split(self, params: FloatArray) -> tuple[FloatArray, FloatArray]:
        return params[: self.base.size], params[self.base.size :]

    def probabilities(self, params: FloatArray, covariates: FloatArray) -> FloatArray:
        base_params, stay = self._split(params)
        kernel = self.base.probabilities(base_params, covariates)
        return self.inflation.inflate(kernel, stay, covariates)

    def natural_params(self, raw: FloatArray) -> FloatArray:
        base_params, stay = self._split(raw)
        return np.concatenate([self.base.natural_params(base_params), stay])

    def natural_jacobian(self, raw: FloatArray) -> FloatArray:
        base_params, _ = self._split(raw)
        jacobian = np.eye(self.size, dtype=float)
        jacobian[: self.base.size, : self.base.size] = self.base.natural_jacobian(base_params)
        return jacobian
