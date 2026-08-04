"""Joint baseline-state and transition model with a shared cannabis effect.

The transition model conditions on the observed baseline state, so the 2251
baseline-only participants (transition likelihood = 1) carry no information about
the cannabis effect. Modelling the baseline distribution ``P(S0 | X)`` recruits
every participant. A single cannabis coefficient ``beta_A`` is shared between the
baseline ordinal model and the transition kernel, tying the cross-sectional and
the longitudinal association to one estimand:

    logit P(S0 <= s | X) = kappa_s - (beta_A * cannabis + X_extra' alpha)
    L_joint = P(S0 | X; kappa, alpha, beta_A) * L_transition(theta, beta_A).

The baseline model uses all participants; the transition term uses the
informative subset. ``beta_A`` lives in the transition parameter vector and the
baseline linear predictor reads it, so the two terms share it by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from patsy import dmatrix
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, norm
from statsmodels.tools.numdiff import approx_hess3

from data_analysis.registry import MAX_STATE, SCHEDULE, anonymize, standardize
from panel_transition.likelihood import ordered_thresholds, unconstrained_thresholds
from panel_transition.model import PreparedTransitionModel
from panel_transition.results import TransitionResults

FloatArray = NDArray[np.float64]
TINY = np.finfo(float).tiny


@dataclass(frozen=True)
class BaselineArrays:
    """Participant-level baseline state and design (cannabis kept separate)."""

    states: NDArray[np.int_]
    cannabis: FloatArray
    extra: FloatArray
    extra_names: tuple[str, ...]
    n_states: int


def build_baseline(
    path: str,
    max_state: int = MAX_STATE,
    cannabis_column: str = "cannabis_at_baseline",
) -> BaselineArrays:
    """Return the month-0 state and covariate design for every participant.

    ``cannabis_column`` selects the entry exposure. Paper 1 uses the broad
    ``cannabis_at_baseline`` flag; the joint model passes ``cannabis_any`` so the
    entry state matches the product-based transition use state.
    """

    frame, _ = standardize(anonymize(pd.read_csv(path)))
    base = frame[frame["month"] == SCHEDULE[0]].reset_index(drop=True)
    states = np.minimum(base["raw_count"].to_numpy(dtype=int), max_state)
    cannabis = base[cannabis_column].to_numpy(dtype=float)
    # Keep the intercept out of the design (the ordinal thresholds are the
    # intercepts) but use reference coding, so the categorical drops its
    # reference level rather than emitting a collinear full dummy set.
    extra = dmatrix(
        "C(registry_cohort, Treatment(reference='V2')) + age_z + age_missing",
        base, return_type="dataframe",
    ).drop(columns="Intercept")
    return BaselineArrays(
        states, cannabis, np.asarray(extra, dtype=float), tuple(extra.columns), max_state + 1
    )


def ordinal_loglike(thresholds: FloatArray, eta: FloatArray, states: NDArray[np.int_]) -> float:
    """Cumulative-logit ordinal log likelihood for observed states."""

    cumulative = expit(thresholds[None, :] - eta[:, None])
    n, _ = cumulative.shape
    probabilities = np.empty((n, thresholds.size + 1), dtype=float)
    probabilities[:, 0] = cumulative[:, 0]
    probabilities[:, 1:-1] = np.diff(cumulative, axis=1)
    probabilities[:, -1] = 1.0 - cumulative[:, -1]
    picked = probabilities[np.arange(n), states]
    return float(np.sum(np.log(np.clip(picked, TINY, 1.0))))


def _threshold_start(states: NDArray[np.int_], n_states: int) -> FloatArray:
    """Empirical unconstrained baseline thresholds from the state distribution."""

    counts = np.bincount(states, minlength=n_states).astype(float) + 0.5
    cumulative = np.cumsum(counts)[:-1] / counts.sum()
    return unconstrained_thresholds(np.log(cumulative / (1.0 - cumulative)))


def _marginal_null(states: NDArray[np.int_], n_states: int) -> float:
    """Log likelihood of the marginal (intercept-only) null over observed states."""

    frequency = np.bincount(states, minlength=n_states) / states.size
    return float(np.sum(np.log(frequency[states])))


@dataclass(frozen=True)
class JointResults:
    """Fitted joint model with a shared cannabis coefficient."""

    params: pd.Series
    bse: pd.Series
    covariance: pd.DataFrame
    loglike: float
    baseline_loglike: float
    transition_loglike: float
    shared_name: str
    converged: bool
    n_baseline: int
    n_transition: int
    transition_null_loglike: float
    baseline_null_loglike: float
    transition_results: TransitionResults

    @property
    def mcfadden_transition(self) -> float:
        """McFadden's pseudo-R^2 for the transition component (marginal null)."""

        return 1.0 - self.transition_loglike / self.transition_null_loglike

    @property
    def mcfadden_baseline(self) -> float:
        """McFadden's pseudo-R^2 for the baseline sub-model (marginal-S0 null)."""

        return 1.0 - self.baseline_loglike / self.baseline_null_loglike

    def wald_test(self, terms) -> pd.Series:
        """Joint Wald test that one or more identity-scale coefficients are zero.

        Valid for the covariate, cannabis, and stay coefficients (raw and
        reported scales coincide); do not apply it to thresholds.
        """

        names = [terms] if isinstance(terms, str) else list(terms)
        estimate = self.params.loc[names].to_numpy()
        block = self.covariance.loc[names, names].to_numpy()
        statistic = float(estimate @ np.linalg.pinv(block) @ estimate)
        return pd.Series(
            {"statistic": statistic, "df": len(names), "p_value": chi2.sf(statistic, len(names))},
            name="Wald test",
        )

    @property
    def aic(self) -> float:
        """Akaike information criterion."""

        return -2.0 * self.loglike + 2.0 * len(self.params)

    @property
    def bic(self) -> float:
        """Bayesian information criterion using participants as units."""

        return -2.0 * self.loglike + len(self.params) * np.log(self.n_baseline)

    def glance(self) -> pd.Series:
        """One-row model summary with observation counts and fit statistics."""

        return pd.Series(
            {
                "participants (baseline)": self.n_baseline,
                "participants (transition)": self.n_transition,
                "parameters": len(self.params),
                "log_likelihood": self.loglike,
                "baseline_loglike": self.baseline_loglike,
                "transition_loglike": self.transition_loglike,
                "pseudo_r2_transition": self.mcfadden_transition,
                "pseudo_r2_baseline": self.mcfadden_baseline,
                "aic": self.aic,
                "bic": self.bic,
                "converged": self.converged,
            },
            name="joint model",
        )

    def shared_row(self) -> pd.Series:
        """Estimate and standard error of the shared cannabis coefficient."""

        return pd.Series(
            {"estimate": self.params[self.shared_name], "std_error": self.bse[self.shared_name]},
            name=self.shared_name,
        )

    def coef_table(self, level: float = 0.95) -> pd.DataFrame:
        """R-style coefficient table over every joint parameter."""

        from scipy.stats import norm

        z = self.params / self.bse
        critical = norm.ppf(0.5 + level / 2.0)
        return pd.DataFrame(
            {
                "estimate": self.params,
                "std_error": self.bse,
                "z_value": z,
                "p_value": 2.0 * norm.sf(np.abs(z)),
                "conf_low": self.params - critical * self.bse,
                "conf_high": self.params + critical * self.bse,
            }
        )


def fit_shared(
    prepared: PreparedTransitionModel,
    baseline: BaselineArrays,
    shared_name: str = "cannabis_at_baseline",
    covariance: bool = True,
) -> JointResults:
    """Fit the joint model, sharing ``shared_name`` between baseline and transitions."""

    names = list(prepared.natural_names)
    shared = names.index(shared_name)
    t_size = prepared.size
    n_thresholds = baseline.n_states - 1

    def unpack(vector: FloatArray):
        transition = vector[:t_size]
        thresholds = ordered_thresholds(vector[t_size : t_size + n_thresholds])
        alpha = vector[t_size + n_thresholds :]
        eta = transition[shared] * baseline.cannabis + baseline.extra @ alpha
        return transition, thresholds, eta

    def negative(vector: FloatArray) -> float:
        transition, thresholds, eta = unpack(vector)
        return prepared.negative_loglike(transition) - ordinal_loglike(
            thresholds, eta, baseline.states
        )

    start = np.concatenate([
        prepared.start_params(),
        _threshold_start(baseline.states, baseline.n_states),
        np.zeros(baseline.extra.shape[1]),
    ])
    result = minimize(negative, start, method="L-BFGS-B", options={"maxiter": 2000})

    labels = (
        names
        + [f"baseline_threshold[{s}|{s + 1}]" for s in range(n_thresholds)]
        + [f"baseline_{name}" for name in baseline.extra_names]
    )
    estimate = prepared.natural_params(result.x[:t_size])
    full = np.concatenate([estimate, result.x[t_size:]])
    params = pd.Series(full, index=labels, name="estimate")

    bse = pd.Series(np.full(len(labels), np.nan), index=labels, name="std_error")
    cov = pd.DataFrame(np.nan, index=labels, columns=labels)
    if covariance:
        hessian = approx_hess3(result.x, negative)
        inverse = np.linalg.pinv((hessian + hessian.T) / 2.0)
        bse = pd.Series(np.sqrt(np.clip(np.diag(inverse), 0.0, np.inf)), index=labels, name="std_error")
        cov = pd.DataFrame(inverse, index=labels, columns=labels)

    transition, thresholds, eta = unpack(result.x)
    base_ll = ordinal_loglike(thresholds, eta, baseline.states)
    transition_block = np.asarray(cov.to_numpy()[:t_size, :t_size], dtype=float)
    transition_results = TransitionResults(
        prepared=prepared,
        raw_params=result.x[:t_size].copy(),
        covariance_raw=transition_block,
        loglike=prepared.loglike(transition),
        converged=bool(result.success),
        iterations=int(getattr(result, "nit", 0)),
        estimator="joint (baseline-shared) transition block",
    )
    return JointResults(
        transition_null_loglike=_marginal_null(
            prepared.data.states[:, 1:][prepared.data.observed[:, 1:]], prepared.data.n_states
        ),
        baseline_null_loglike=_marginal_null(baseline.states, baseline.n_states),
        transition_results=transition_results,
        params=params,
        bse=bse,
        covariance=cov,
        loglike=-float(result.fun),
        baseline_loglike=base_ll,
        transition_loglike=prepared.loglike(transition),
        shared_name=shared_name,
        converged=bool(result.success),
        n_baseline=int(baseline.states.size),
        n_transition=int(prepared.data.n_subjects),
    )


def fit_offset(
    prepared: PreparedTransitionModel,
    baseline: BaselineArrays,
    shared_name: str = "cannabis_at_baseline",
) -> pd.Series:
    """Joint fit with a free baseline-to-transition cannabis offset ``delta_A``.

    The baseline level ``beta_A0`` is shared (recruited by all participants); the
    transition cannabis level is ``beta_A0 + delta_A``. ``delta_A`` is the single
    extra parameter measuring how far the longitudinal transition association
    departs from the cross-sectional baseline association; ``delta_A = 0`` recovers
    :func:`fit_shared`. Returns the fitted log likelihood and ``delta_A`` with its
    standard error, for the offset likelihood-ratio and Wald tests.
    """

    names = list(prepared.natural_names)
    shared = names.index(shared_name)
    t_size = prepared.size
    n_thresholds = baseline.n_states - 1

    def negative(vector: FloatArray) -> float:
        transition = vector[:t_size].copy()
        thresholds = ordered_thresholds(vector[t_size : t_size + n_thresholds])
        alpha = vector[t_size + n_thresholds : -1]
        beta_a0 = transition[shared]
        eta = beta_a0 * baseline.cannabis + baseline.extra @ alpha
        transition[shared] = beta_a0 + vector[-1]                # transition level = beta_A0 + delta_A
        return prepared.negative_loglike(transition) - ordinal_loglike(
            thresholds, eta, baseline.states
        )

    start = np.concatenate([
        prepared.start_params(),
        _threshold_start(baseline.states, baseline.n_states),
        np.zeros(baseline.extra.shape[1] + 1),
    ])
    result = minimize(negative, start, method="L-BFGS-B", options={"maxiter": 2000})
    hessian = approx_hess3(result.x, negative)
    delta_var = float(np.linalg.pinv((hessian + hessian.T) / 2.0)[-1, -1])
    return pd.Series(
        {
            "loglike": -float(result.fun),
            "delta_A": float(result.x[-1]),
            "delta_A_se": float(np.sqrt(max(delta_var, 0.0))),
            "converged": bool(result.success),
        },
        name="offset fit",
    )


def fit_baseline_alone(baseline: BaselineArrays, shared_name: str = "cannabis_at_baseline") -> float:
    """Return the maximized baseline log likelihood with a free cannabis coefficient."""

    design = np.column_stack([baseline.cannabis, baseline.extra])
    n_thresholds = baseline.n_states - 1

    def negative(vector: FloatArray) -> float:
        thresholds = ordered_thresholds(vector[:n_thresholds])
        eta = design @ vector[n_thresholds:]
        return -ordinal_loglike(thresholds, eta, baseline.states)

    start = np.concatenate([
        _threshold_start(baseline.states, baseline.n_states),
        np.zeros(design.shape[1]),
    ])
    return -float(minimize(negative, start, method="L-BFGS-B", options={"maxiter": 2000}).fun)
