"""Direct maximization of the observed-data likelihood.

The estimator is intentionally thin: all transition and missing-data
mathematics live in the shared prepared model and likelihood modules.

Examples
--------
>>> # fit = model.fit(panel, method="fiml", optimizer="BFGS")
>>> # print(fit.coef_table())
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize
from statsmodels.tools.numdiff import approx_fprime, approx_hess3

from ..model import PreparedTransitionModel
from ..results import TransitionResults

FloatArray = NDArray[np.float64]


def fit_fiml(
    prepared: PreparedTransitionModel,
    *,
    start_params: FloatArray | None = None,
    optimizer: str = "BFGS",
    maxiter: int = 1000,
    tolerance: float = 1e-8,
    covariance: str = "observed",
) -> TransitionResults:
    """Fit the observed-data likelihood directly.

    Parameters
    ----------
    prepared:
        Model arrays created by ``TransitionModel.prepare``.
    start_params:
        Optional raw parameter vector. Empirical thresholds and zero slopes are
        used by default.
    optimizer:
        Any unconstrained method accepted by ``scipy.optimize.minimize``.
    covariance:
        ``"observed"`` for inverse observed information or ``"sandwich"`` for
        a participant-level score sandwich.
    """

    start = prepared.start_params() if start_params is None else _check_start(
        start_params, prepared.size
    )
    options = {"maxiter": maxiter}
    if optimizer.upper() in {"BFGS", "CG", "L-BFGS-B"}:
        options["gtol"] = tolerance

    optimization = minimize(
        prepared.negative_loglike,
        start,
        method=optimizer,
        options=options,
        tol=tolerance,
    )
    gradient = approx_fprime(optimization.x, prepared.negative_loglike, centered=True)
    gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
    converged = bool(optimization.success or gradient_norm < np.sqrt(tolerance))
    return build_results(
        prepared,
        optimization.x,
        estimator=f"FIML, direct {optimizer}",
        converged=converged,
        iterations=int(getattr(optimization, "nit", 0)),
        message=str(optimization.message),
        gradient_norm=gradient_norm,
        optimizer_result=optimization,
        covariance=covariance,
    )


def build_results(
    prepared: PreparedTransitionModel,
    params: FloatArray,
    *,
    estimator: str,
    converged: bool,
    iterations: int,
    message: str,
    gradient_norm: float,
    optimizer_result: OptimizeResult | None = None,
    covariance: str = "observed",
) -> TransitionResults:
    """Create a common result object for direct FIML and EM."""

    covariance_raw = estimate_covariance(prepared, params, method=covariance)
    return TransitionResults(
        prepared=prepared,
        raw_params=np.asarray(params, dtype=float),
        covariance_raw=covariance_raw,
        loglike=prepared.loglike(params),
        converged=converged,
        iterations=iterations,
        estimator=estimator,
        message=message,
        gradient_norm=gradient_norm,
        optimizer_result=optimizer_result,
    )


def estimate_covariance(
    prepared: PreparedTransitionModel,
    params: FloatArray,
    *,
    method: str = "observed",
) -> FloatArray:
    """Estimate raw-parameter covariance from observed likelihood derivatives."""

    hessian = approx_hess3(np.asarray(params, dtype=float), prepared.negative_loglike)
    hessian = (hessian + hessian.T) / 2.0
    bread = np.linalg.pinv(hessian, hermitian=True)
    if method == "observed":
        return bread
    if method != "sandwich":
        raise ValueError("covariance must be 'observed' or 'sandwich'.")

    scores = approx_fprime(
        np.asarray(params, dtype=float),
        prepared.loglike_by_subject,
        centered=True,
    )
    meat = scores.T @ scores
    return bread @ meat @ bread


def _check_start(values: FloatArray, size: int) -> FloatArray:
    """Validate a user-supplied starting vector."""

    start = np.asarray(values, dtype=float)
    if start.shape != (size,) or not np.all(np.isfinite(start)):
        raise ValueError(f"start_params must be a finite vector of length {size}.")
    return start
