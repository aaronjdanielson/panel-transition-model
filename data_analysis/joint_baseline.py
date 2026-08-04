"""Recruit the entry-cannabis population into the joint transition model.

The joint transition kernel is identified off the ~194 fully observed use switches
among the 961 informative participants. But 62.5% of the registry *entered* as
cannabis users, use is 92% persistent, and 2251 participants are baseline-only --
so the entry-user population barely appears in the transitions. Modelling the entry
distribution P(S0 | A0, X) brings all 3212 in and lets the entry cannabis status A0
inform the cannabis effect.

Two fits, mirroring Paper 1:
- ``fit_shared`` ties one cannabis coefficient across the entry model and the
  transition kernel (pooled effect, recruited by everyone).
- ``fit_offset`` frees them: an entry cross-sectional effect ``beta_A0`` plus a
  transition deviation ``delta_A``; ``delta_A = 0`` recovers the shared fit and
  tests whether entering users differ from switchers.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from statsmodels.tools.numdiff import approx_hess3

from data_analysis.baseline_joint import _threshold_start, ordinal_loglike
from panel_transition.likelihood import ordered_thresholds

SHARED = "cannabis_use"


def _layout(prepared, baseline):
    """Return the shared-coefficient index, transition size, and threshold count."""

    return list(prepared.names).index(SHARED), prepared.size, baseline.n_states - 1


def fit_shared(prepared, baseline):
    """Fit with one cannabis coefficient shared across entry and transitions."""

    shared, t_size, n_thresholds = _layout(prepared, baseline)

    def unpack(vector):
        transition = vector[:t_size]
        thresholds = ordered_thresholds(vector[t_size : t_size + n_thresholds])
        alpha = vector[t_size + n_thresholds :]
        eta = transition[shared] * baseline.cannabis + baseline.extra @ alpha
        return transition, thresholds, eta

    def negative(vector):
        transition, thresholds, eta = unpack(vector)
        return -prepared.loglike(transition) - ordinal_loglike(thresholds, eta, baseline.states)

    start = np.concatenate([
        prepared.start_params(),
        _threshold_start(baseline.states, baseline.n_states),
        np.zeros(baseline.extra.shape[1]),
    ])
    result = minimize(negative, start, method="L-BFGS-B", options={"maxiter": 2000})
    se = _standard_errors(negative, result.x)
    transition, thresholds, eta = unpack(result.x)
    return {
        "beta_A": float(result.x[shared]),
        "beta_A_se": float(se[shared]),
        "loglike": -float(result.fun),
        "transition_loglike": float(prepared.loglike(transition)),
        "baseline_loglike": float(ordinal_loglike(thresholds, eta, baseline.states)),
        "converged": bool(result.success),
    }


def fit_offset(prepared, baseline):
    """Fit a free entry effect ``beta_A0`` and a transition deviation ``delta_A``."""

    shared, t_size, n_thresholds = _layout(prepared, baseline)

    def negative(vector):
        transition = vector[:t_size].copy()
        thresholds = ordered_thresholds(vector[t_size : t_size + n_thresholds])
        alpha = vector[t_size + n_thresholds : -1]
        entry = transition[shared]
        eta = entry * baseline.cannabis + baseline.extra @ alpha
        transition[shared] = entry + vector[-1]
        return -prepared.loglike(transition) - ordinal_loglike(thresholds, eta, baseline.states)

    start = np.concatenate([
        prepared.start_params(),
        _threshold_start(baseline.states, baseline.n_states),
        np.zeros(baseline.extra.shape[1] + 1),
    ])
    result = minimize(negative, start, method="L-BFGS-B", options={"maxiter": 2000})
    se = _standard_errors(negative, result.x)
    return {
        "beta_A0": float(result.x[shared]),
        "beta_A0_se": float(se[shared]),
        "delta_A": float(result.x[-1]),
        "delta_A_se": float(se[-1]),
        "loglike": -float(result.fun),
        "converged": bool(result.success),
    }


def _standard_errors(negative, estimate):
    """Return Hessian-based standard errors at the optimum."""

    hessian = approx_hess3(estimate, negative)
    inverse = np.linalg.pinv((hessian + hessian.T) / 2.0)
    return np.sqrt(np.clip(np.diag(inverse), 0.0, np.inf))
