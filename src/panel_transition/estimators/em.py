"""Expectation-maximization for the same observed likelihood used by FIML.

The E-step uses forward-backward smoothing. The numerical M-step maximizes the
expected complete-data log likelihood, making this a generalized EM algorithm.

Examples
--------
>>> # fit = model.fit(panel, method="em", maxiter=200)
>>> # fit.estimator
>>> # 'FIML, generalized EM'
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from statsmodels.tools.numdiff import approx_fprime

from ..model import PreparedTransitionModel
from ..results import TransitionResults
from .fiml import build_results

FloatArray = NDArray[np.float64]


def fit_em(
    prepared: PreparedTransitionModel,
    *,
    start_params: FloatArray | None = None,
    maxiter: int = 500,
    mstep_maxiter: int = 200,
    tolerance: float = 1e-8,
    covariance: str = "observed",
) -> TransitionResults:
    """Fit the FIML model by generalized EM.

    Convergence requires both the observed log likelihood and parameter vector
    to stabilize. A short line search preserves EM's nondecreasing-likelihood
    property when the numerical M-step is imperfect.
    """

    current = prepared.start_params() if start_params is None else _check_start(
        start_params, prepared.size
    )
    loglike = prepared.loglike(current)
    converged = False
    message = "Maximum EM iterations reached."

    for iteration in range(1, maxiter + 1):
        smoothing = prepared.smooth(current)

        def objective(candidate: FloatArray) -> float:
            return -prepared.expected_complete_loglike(
                candidate,
                smoothing.transition_probabilities,
                smoothing.state_probabilities,
            )

        mstep = minimize(
            objective,
            current,
            method="BFGS",
            options={"maxiter": mstep_maxiter, "gtol": tolerance},
        )
        candidate, candidate_loglike = _monotone_update(
            prepared,
            current,
            mstep.x,
            loglike,
        )
        parameter_change = float(np.max(np.abs(candidate - current)))
        likelihood_change = abs(candidate_loglike - loglike) / (1.0 + abs(loglike))
        current, loglike = candidate, candidate_loglike

        if likelihood_change < tolerance and parameter_change < np.sqrt(tolerance):
            converged = True
            message = "EM convergence criteria satisfied."
            break

    gradient = approx_fprime(current, prepared.negative_loglike, centered=True)
    gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
    return build_results(
        prepared,
        current,
        estimator="FIML, generalized EM",
        converged=converged,
        iterations=iteration,
        message=message,
        gradient_norm=gradient_norm,
        covariance=covariance,
    )


def _monotone_update(
    prepared: PreparedTransitionModel,
    current: FloatArray,
    candidate: FloatArray,
    current_loglike: float,
    max_halvings: int = 20,
) -> tuple[FloatArray, float]:
    """Shorten an M-step until the observed likelihood does not decrease."""

    step = np.asarray(candidate, dtype=float) - current
    for _ in range(max_halvings + 1):
        proposal = current + step
        proposal_loglike = prepared.loglike(proposal)
        if proposal_loglike >= current_loglike - 1e-10:
            return proposal, proposal_loglike
        step /= 2.0
    return current.copy(), current_loglike


def _check_start(values: FloatArray, size: int) -> FloatArray:
    """Validate a user-supplied EM starting vector."""

    start = np.asarray(values, dtype=float)
    if start.shape != (size,) or not np.all(np.isfinite(start)):
        raise ValueError(f"start_params must be a finite vector of length {size}.")
    return start
