"""R-style results for finite-state transition models.

Examples
--------
>>> # print(fit.summary())
>>> # fit.coef_table().round(3)
>>> # fit.wald_test("treatment")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize
from scipy.stats import chi2, norm

from .data import PanelData
from .likelihood import forward_pass
from .model import PreparedTransitionModel

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TransitionResults:
    """Maximum-likelihood results for a finite-state transition model."""

    prepared: PreparedTransitionModel
    raw_params: FloatArray
    covariance_raw: FloatArray
    loglike: float
    converged: bool
    iterations: int
    estimator: str
    message: str = ""
    gradient_norm: float = np.nan
    optimizer_result: Any | None = None

    @property
    def params(self) -> pd.Series:
        """Reported thresholds and coefficients."""

        return pd.Series(
            self.prepared.natural_params(self.raw_params),
            index=self.prepared.natural_names,
            name="estimate",
        )

    @property
    def covariance(self) -> pd.DataFrame:
        """Covariance matrix on the reported parameter scale."""

        jacobian = self.prepared.natural_jacobian(self.raw_params)
        values = jacobian @ self.covariance_raw @ jacobian.T
        names = self.prepared.natural_names
        return pd.DataFrame(values, index=names, columns=names)

    @property
    def bse(self) -> pd.Series:
        """Standard errors of reported parameters."""

        variance = np.clip(np.diag(self.covariance), 0.0, np.inf)
        return pd.Series(np.sqrt(variance), index=self.params.index, name="std_error")

    @property
    def zvalues(self) -> pd.Series:
        """Wald z-statistics."""

        return (self.params / self.bse).rename("z_value")

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided normal-approximation p-values."""

        values = 2.0 * norm.sf(np.abs(self.zvalues))
        return pd.Series(values, index=self.params.index, name="p_value")

    @property
    def aic(self) -> float:
        """Akaike information criterion."""

        return -2.0 * self.loglike + 2.0 * len(self.raw_params)

    @property
    def bic(self) -> float:
        """Bayesian information criterion using participants as units."""

        return -2.0 * self.loglike + len(self.raw_params) * np.log(self.n_subjects)

    @property
    def null_loglike(self) -> float:
        """Log likelihood of the marginal-next-state null model.

        When every transition row equals the overall next-state distribution,
        missing waves integrate to one and each observed follow-up state
        contributes its marginal log-probability. This is the intercept-only
        baseline for McFadden's pseudo-R^2, on the same observed-data likelihood
        scale as the fitted model.
        """

        data = self.prepared.data
        follow_up = data.states[:, 1:][data.observed[:, 1:]]
        frequency = np.bincount(follow_up, minlength=data.n_states) / follow_up.size
        return float(np.sum(np.log(frequency[follow_up])))

    @property
    def mcfadden_r2(self) -> float:
        """McFadden's pseudo-R^2 relative to the marginal-next-state null."""

        return 1.0 - self.loglike / self.null_loglike

    @property
    def n_subjects(self) -> int:
        """Number of participants in the panel."""

        return self.prepared.data.n_subjects

    @property
    def n_informative(self) -> int:
        """Number with at least one observed follow-up state."""

        return int(self.prepared.data.informative.sum())

    @property
    def llf(self) -> float:
        """Alias for the fitted log likelihood."""

        return self.loglike

    def conf_int(self, level: float = 0.95) -> pd.DataFrame:
        """Return normal-approximation confidence intervals."""

        if not 0.0 < level < 1.0:
            raise ValueError("level must lie between zero and one.")
        critical = norm.ppf(0.5 + level / 2.0)
        return pd.DataFrame(
            {
                "conf_low": self.params - critical * self.bse,
                "conf_high": self.params + critical * self.bse,
            }
        )

    def coef_table(self, level: float = 0.95) -> pd.DataFrame:
        """Return an R-style coefficient table."""

        intervals = self.conf_int(level)
        return pd.DataFrame(
            {
                "estimate": self.params,
                "std_error": self.bse,
                "z_value": self.zvalues,
                "p_value": self.pvalues,
                "conf_low": intervals["conf_low"],
                "conf_high": intervals["conf_high"],
            }
        )

    def tidy(self, level: float = 0.95) -> pd.DataFrame:
        """Alias for :meth:`coef_table`."""

        return self.coef_table(level).rename_axis("term").reset_index()

    def glance(self) -> pd.Series:
        """Return one-row model-level statistics."""

        return pd.Series(
            {
                "log_likelihood": self.loglike,
                "aic": self.aic,
                "bic": self.bic,
                "pseudo_r2_mcfadden": self.mcfadden_r2,
                "parameters": len(self.raw_params),
                "subjects": self.n_subjects,
                "transition_informative": self.n_informative,
                "converged": self.converged,
                "iterations": self.iterations,
            },
            name="model",
        )

    def wald_test(self, terms: str | Sequence[str]) -> pd.Series:
        """Test that one or more named coefficients equal zero."""

        names = [terms] if isinstance(terms, str) else list(terms)
        missing = set(names) - set(self.params.index)
        if missing:
            raise ValueError(f"Unknown coefficient names: {sorted(missing)}.")
        estimates = self.params.loc[names].to_numpy()
        covariance = self.covariance.loc[names, names].to_numpy()
        statistic = float(estimates @ np.linalg.pinv(covariance) @ estimates)
        return pd.Series(
            {
                "statistic": statistic,
                "df": len(names),
                "p_value": chi2.sf(statistic, len(names)),
            },
            name="Wald test",
        )

    def profile_interval(
        self,
        term: str,
        level: float = 0.95,
        max_step: float = 12.0,
    ) -> pd.Series:
        """Return a profile-likelihood interval for one coefficient.

        The interval inverts the likelihood-ratio test: it is the set of values
        whose constrained refit stays within ``chi2(1, level) / 2`` of the
        maximum. Unlike the Wald interval it stays valid when nuisance
        parameters (for example sparse top thresholds) leave the observed
        information near-singular. Only identity-scale terms -- state effects,
        covariates, and stay-inflation -- are supported; thresholds are
        reparameterized and excluded.
        """

        names = list(self.prepared.natural_names)
        if term not in names:
            raise ValueError(f"Unknown coefficient name: {term}.")
        index = names.index(term)
        if index in self.prepared.reparameterized:
            raise ValueError("Profiling a reparameterized parameter is not supported.")

        target = 0.5 * chi2.ppf(level, 1)
        estimate = float(self.raw_params[index])

        def excess(value: float) -> float:
            return self.loglike - _profiled_loglike(self.prepared, self.raw_params, index, value) - target

        return pd.Series(
            {
                "estimate": estimate,
                "profile_low": _cross(excess, estimate, -1.0, max_step),
                "profile_high": _cross(excess, estimate, 1.0, max_step),
            },
            name=term,
        )

    def score(self, panel: PanelData) -> pd.Series:
        """Held-out observed-data log score, one value per participant.

        Prepares the fitted model on ``panel`` and evaluates the observed-data
        log likelihood at the fitted parameters, integrating over any missing
        waves with the same forward recursion used in fitting. The held-out
        design must match the fitted one (same formula, family, and state space),
        which participant-level folds of one panel guarantee.
        """

        prepared = self.prepared
        outcome, response = prepared.split(self.raw_params)
        covariates = prepared.design.transform_new(
            panel.interval_frame,
            id_column=panel.id_column,
            interval_column="wave_to",
            subject_ids=panel.subject_ids,
            intervals=panel.schedule[1:],
        )
        probabilities = prepared.family.probabilities(outcome, covariates)
        weights = prepared.observation.weights(response, panel)
        forward = forward_pass(probabilities, panel.states[:, 0], weights)
        return pd.Series(forward.loglike_by_subject, index=panel.subject_ids, name="log_score")

    def lr_test(self, reduced: "TransitionResults", boundary: bool = False) -> pd.Series:
        """Compare this fit with a nested reduced model.

        Set ``boundary=True`` when the single extra parameter is tested at the
        edge of its space -- for example ``rho = 0`` (no stay inflation), where
        the plain kernel is the boundary of the mixture weight. The reference is
        then the ``0.5 chi2(0) + 0.5 chi2(1)`` mixture (Self and Liang), so the
        p-value is halved. Only valid for a single boundary parameter.
        """

        if self.n_subjects != reduced.n_subjects:
            raise ValueError("Likelihood-ratio models must use the same participants.")
        degrees = len(self.raw_params) - len(reduced.raw_params)
        if degrees <= 0:
            raise ValueError("The current fit must have more parameters than reduced.")
        if boundary and degrees != 1:
            raise ValueError("The boundary reference is only defined for one parameter.")
        statistic = 2.0 * (self.loglike - reduced.loglike)
        p_value = chi2.sf(statistic, degrees)
        reference = "0.5 chi2(0)+0.5 chi2(1)" if boundary else f"chi2({degrees})"
        return pd.Series(
            {
                "statistic": statistic,
                "df": degrees,
                "p_value": 0.5 * p_value if boundary else p_value,
            },
            name=f"Likelihood-ratio test ({reference})",
        )

    def simulate_params(
        self,
        draws: int = 1000,
        seed: int | np.random.Generator | None = None,
    ) -> FloatArray:
        """Draw raw parameters for parametric uncertainty calculations."""

        if draws < 1:
            raise ValueError("draws must be positive.")
        generator = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        return generator.multivariate_normal(self.raw_params, self.covariance_raw, draws)

    def summary(self, digits: int = 4) -> "ModelSummary":
        """Return a printable R-style model summary."""

        return ModelSummary(self, digits)

    def transition_probabilities(self, **kwargs):
        """Return fitted one-step transition probabilities."""

        from .estimands import transition_probabilities

        return transition_probabilities(self, **kwargs)

    def state_occupancy(self, **kwargs):
        """Return standardized medication-state distributions by wave."""

        from .estimands import state_occupancy

        return state_occupancy(self, **kwargs)

    def directional_probabilities(self, **kwargs):
        """Return standardized decrease, same, and increase probabilities."""

        from .estimands import directional_probabilities

        return directional_probabilities(self, **kwargs)

    def sustained_probability(self, **kwargs):
        """Return a standardized sustained-path probability."""

        from .estimands import sustained_probability

        return sustained_probability(self, **kwargs)


@dataclass(frozen=True)
class ModelSummary:
    """Printable text summary returned by ``fit.summary()``."""

    results: TransitionResults
    digits: int = 4

    def __str__(self) -> str:
        """Render model metadata and sectioned coefficient tables."""

        fit = self.results
        family_label = fit.prepared.family.label
        title = (
            "Finite-state proportional-odds transition model"
            if family_label.startswith("ordinal")
            else "Finite-state transition model"
        )
        lines = [
            title,
            "=" * 56,
            f"Estimation:              {fit.estimator}",
            f"Missingness:             {fit.prepared.observation.label}",
            f"Transition family:       {family_label}",
            f"Subjects:                {fit.n_subjects}",
            f"Transition-informative:  {fit.n_informative}",
            f"Log likelihood:          {fit.loglike:.{self.digits}f}",
            f"AIC / BIC:               {fit.aic:.{self.digits}f} / {fit.bic:.{self.digits}f}",
            f"Converged:               {'Yes' if fit.converged else 'No'}",
        ]
        table = fit.coef_table()[["estimate", "std_error", "z_value", "p_value"]]
        for label, parameter_slice in fit.prepared.group_slices.items():
            section = table.iloc[parameter_slice]
            if not section.empty:
                lines.extend(["", label.replace("_", " ").title(), "-" * 56])
                lines.append(section.round(self.digits).to_string())
        if fit.message:
            lines.extend(["", f"Optimizer: {fit.message}"])
        return "\n".join(lines)

    def as_text(self) -> str:
        """Return the text representation explicitly."""

        return str(self)


def _profiled_loglike(
    prepared: PreparedTransitionModel,
    mle: FloatArray,
    index: int,
    value: float,
) -> float:
    """Return the log likelihood maximized over all parameters but one held fixed."""

    free = np.delete(np.arange(prepared.size), index)

    def negative(free_params: FloatArray) -> float:
        full = mle.copy()
        full[index] = value
        full[free] = free_params
        return prepared.negative_loglike(full)

    # Flat nuisance directions (sparse top thresholds) never satisfy a tight
    # gradient tolerance; the profile only needs precision well under the target.
    result = minimize(
        negative, mle[free], method="L-BFGS-B", options={"gtol": 1e-4, "maxiter": 200}
    )
    return -float(result.fun)


def _cross(excess, center: float, direction: float, max_step: float) -> float:
    """Find where ``excess`` crosses zero moving out from ``center`` in one direction."""

    step = 0.5
    while step <= max_step:
        edge = center + direction * step
        if excess(edge) > 0.0:
            return float(brentq(excess, center, edge))
        step *= 2.0
    return float(direction * np.inf)
