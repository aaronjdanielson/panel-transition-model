"""Top-coded count transition families: Poisson and negative binomial (NB2).

The conditional mean is log-linear in the previous state and the covariates,

    log mu_ijs = beta0 + g(s) + x_ij' beta,

and the next state is the count top-coded to the shared state space,
``S_ij = min(Y_ij, K)``. For target states below the overflow category the row
probability is the count pmf; the overflow category collects the survival tail, so
every row sums to one. NB2 adds a dispersion ``alpha = exp(delta)`` with variance
``mu + alpha mu^2``; Poisson is the ``alpha -> 0`` limit and carries no dispersion
parameter. SciPy supplies the pmf and survival function.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import nbinom, poisson

from ..data import PanelData
from ..features import TransitionDesign
from ..state_effects import StateBasis

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Poisson:
    """Poisson count transition family with previous-state basis ``g(s)``."""

    state_effect: StateBasis

    def prepare(self, data: PanelData, design: TransitionDesign) -> "PreparedCount":
        return _prepare(self.state_effect, data, design, dispersion=False, label="Poisson")


@dataclass(frozen=True)
class NegativeBinomial:
    """NB2 count transition family with previous-state basis ``g(s)``."""

    state_effect: StateBasis

    def prepare(self, data: PanelData, design: TransitionDesign) -> "PreparedCount":
        return _prepare(self.state_effect, data, design, dispersion=True, label="negative binomial")


def _prepare(state_effect, data, design, *, dispersion, label):
    """Check the state space and bind a count family to the panel and design."""

    if state_effect.n_states != data.n_states:
        raise ValueError("state_effect and data must use the same state space.")
    return PreparedCount(data, design, state_effect, dispersion, label)


@dataclass(frozen=True)
class PreparedCount:
    """Top-coded Poisson or NB2 family bound to a panel and design."""

    data: PanelData
    design: TransitionDesign
    state_effect: StateBasis
    dispersion: bool
    label: str

    @property
    def _terms(self) -> tuple[int, int]:
        """Number of state-basis terms and covariate terms."""

        return self.state_effect.n_terms, len(self.design.names)

    @property
    def size(self) -> int:
        state_terms, covariates = self._terms
        return 1 + state_terms + covariates + int(self.dispersion)

    @property
    def names(self) -> tuple[str, ...]:
        base = ("count_intercept", *self.state_effect.names, *self.design.names)
        return base + (("dispersion",) if self.dispersion else ())

    @property
    def reparameterized(self) -> tuple[int, ...]:
        """The log-dispersion, reported as ``alpha = exp(delta)``."""

        return (self.size - 1,) if self.dispersion else ()

    def group_slices(self) -> dict[str, slice]:
        state_terms, covariates = self._terms
        state_end = 1 + state_terms
        covariate_end = state_end + covariates
        slices = {
            "count_intercept": slice(0, 1),
            "state_effect": slice(1, state_end),
            "covariates": slice(state_end, covariate_end),
        }
        if self.dispersion:
            slices["dispersion"] = slice(covariate_end, self.size)
        return slices

    def start_params(self) -> FloatArray:
        """Intercept at the log mean follow-up count; zero slopes; unit dispersion."""

        observed = self.data.states[:, 1:][self.data.observed[:, 1:]]
        params = np.zeros(self.size, dtype=float)
        params[0] = np.log(max(float(observed.mean()), 0.1))
        return params

    def probabilities(self, params: FloatArray, covariates: FloatArray) -> FloatArray:
        state_terms, covariates_count = self._terms
        intercept = params[0]
        state_coef = params[1 : 1 + state_terms]
        covariate_coef = params[1 + state_terms : 1 + state_terms + covariates_count]

        state_eta = self.state_effect.matrix @ state_coef            # g(s), one per previous state
        covariate_eta = np.asarray(covariates, dtype=float) @ covariate_coef
        mu = np.exp(intercept + covariate_eta[..., None] + state_eta)  # (n, J, states)
        return self._top_coded(mu, params)

    def _top_coded(self, mu: FloatArray, params: FloatArray) -> FloatArray:
        """Assemble transition rows from the count pmf and its survival tail."""

        top = self.data.n_states - 1
        exact = np.arange(top)
        if self.dispersion:
            size = 1.0 / np.exp(params[-1])                          # r = 1 / alpha
            prob = size / (size + mu)                                # p = r / (r + mu)
            body = nbinom.pmf(exact, size, prob[..., None])
            tail = nbinom.sf(top - 1, size, prob)
        else:
            body = poisson.pmf(exact, mu[..., None])
            tail = poisson.sf(top - 1, mu)
        return np.concatenate([body, tail[..., None]], axis=-1)

    def natural_params(self, raw: FloatArray) -> FloatArray:
        natural = np.asarray(raw, dtype=float).copy()
        if self.dispersion:
            natural[-1] = np.exp(natural[-1])                        # alpha = exp(delta)
        return natural

    def natural_jacobian(self, raw: FloatArray) -> FloatArray:
        jacobian = np.eye(self.size, dtype=float)
        if self.dispersion:
            jacobian[-1, -1] = np.exp(raw[-1])
        return jacobian
