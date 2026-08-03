"""Observation models for MAR analyses and MNAR sensitivity checks.

The outcome and response models remain separate. Ignorable MAR uses only the
observation mask. A fixed-``lambda`` selection model weights each latent state
by its response or nonresponse probability.

Examples
--------
>>> mar = IgnorableMAR()
>>> mar.label
'sequential MAR (ignorable)'
>>> mnar = FixedLambdaSelection("response ~ treatment", lambda_value=-0.5)
>>> round(mnar.response_odds_ratio, 3)
0.607
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from patsy import ModelDesc, dmatrix
from scipy.special import expit, logit

from .data import PanelData
from .likelihood import observation_weights

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class PreparedObservationModel(Protocol):
    """Prepared response model used by FIML and EM."""

    label: str
    names: tuple[str, ...]
    start_params: FloatArray

    @property
    def n_parameters(self) -> int:
        """Number of response-model coefficients."""

    def weights(self, params: FloatArray, data: PanelData) -> FloatArray:
        """Return state-specific observation weights."""

    def expected_log_likelihood(
        self,
        params: FloatArray,
        state_probabilities: FloatArray,
        data: PanelData,
    ) -> float:
        """Return the response part of the EM objective."""


@dataclass(frozen=True)
class IgnorableMAR:
    """Sequential-MAR response process omitted by likelihood ignorability."""

    label: str = "sequential MAR (ignorable)"

    def prepare(self, data: PanelData) -> "PreparedMAR":
        """Prepare deterministic outcome-observation masks."""

        return PreparedMAR(data.n_states, self.label)


@dataclass(frozen=True)
class PreparedMAR:
    """Prepared ignorable-MAR observation model."""

    n_states: int
    label: str
    names: tuple[str, ...] = ()

    @property
    def n_parameters(self) -> int:
        """MAR ignorability adds no fitted response parameters."""

        return 0

    @property
    def start_params(self) -> FloatArray:
        """Return the empty response-parameter vector."""

        return np.empty(0, dtype=float)

    def weights(self, params: FloatArray, data: PanelData) -> FloatArray:
        """Return one-hot weights for observed states and ones when missing."""

        if np.asarray(params).size:
            raise ValueError("Ignorable MAR has no response parameters.")
        return observation_weights(data.states, self.n_states, data.missing_value)

    def expected_log_likelihood(
        self,
        params: FloatArray,
        state_probabilities: FloatArray,
        data: PanelData,
    ) -> float:
        """Return zero because the MAR response model is not estimated."""

        return 0.0


@dataclass(frozen=True)
class FixedLambdaSelection:
    """State-dependent response model with fixed MNAR sensitivity.

    Parameters
    ----------
    formula:
        R-style response formula evaluated on ``PanelData.interval_frame``.
    lambda_value:
        Fixed log response-odds change per unit of ``h(state)``.
    state_function:
        Either ``"linear"`` or ``"log1p"``.
    post_dropout_waves:
        Number of terminal missed waves retained in the response likelihood.
        ``None`` retains the full scheduled suffix; zero ignores nonresponse
        after the final observed outcome. Cole et al. discuss these choices.
    """

    formula: str
    lambda_value: float
    state_function: str = "linear"
    post_dropout_waves: int | None = None

    @property
    def response_odds_ratio(self) -> float:
        """Response odds ratio for a one-unit increase in ``h(state)``."""

        return float(np.exp(self.lambda_value))

    def prepare(self, data: PanelData) -> "PreparedSelection":
        """Build the response design and deterministic starting values."""

        design = dmatrix(
            _right_hand_side(self.formula),
            data.interval_frame,
            NA_action="raise",
            return_type="dataframe",
        )
        values = np.asarray(design, dtype=float).reshape(
            data.n_subjects,
            data.n_waves - 1,
            design.shape[1],
        )
        names = tuple(f"response:{name}" for name in design.design_info.column_names)
        window = _response_window(data.observed, self.post_dropout_waves)
        active_response = data.observed[:, 1:][window]
        response_rate = active_response.mean() if active_response.size else 0.5
        start = np.zeros(values.shape[-1], dtype=float)
        if "Intercept" in design.design_info.column_names:
            index = design.design_info.column_names.index("Intercept")
            start[index] = logit(np.clip(response_rate, 1e-4, 1.0 - 1e-4))

        suffix = "all" if self.post_dropout_waves is None else self.post_dropout_waves
        return PreparedSelection(
            design=values,
            names=names,
            start_params=start,
            lambda_value=float(self.lambda_value),
            state_values=_state_values(data.n_states, self.state_function),
            response_window=window,
            label=(
                f"MNAR selection model (lambda={self.lambda_value:g}, "
                f"post-dropout={suffix})"
            ),
        )


@dataclass(frozen=True)
class PreparedSelection:
    """Prepared fixed-``lambda`` selection model."""

    design: FloatArray
    names: tuple[str, ...]
    start_params: FloatArray
    lambda_value: float
    state_values: FloatArray
    response_window: BoolArray
    label: str

    @property
    def n_parameters(self) -> int:
        """Number of response-regression coefficients."""

        return len(self.names)

    def weights(self, params: FloatArray, data: PanelData) -> FloatArray:
        """Return joint response and outcome-observation weights."""

        probability = self._probabilities(params)
        response = data.observed[:, 1:, None]
        weights = np.where(response, probability, 1.0 - probability)
        weights = np.where(self.response_window[..., None], weights, 1.0)

        # Observed outcomes select one state; missing outcomes retain all states.
        mask = observation_weights(data.states, data.n_states, data.missing_value)
        return weights * mask

    def expected_log_likelihood(
        self,
        params: FloatArray,
        state_probabilities: FloatArray,
        data: PanelData,
    ) -> float:
        """Return the expected response log likelihood for an EM M-step."""

        probability = np.clip(self._probabilities(params), 1e-12, 1.0 - 1e-12)
        response = data.observed[:, 1:, None]
        log_probability = np.where(response, np.log(probability), np.log1p(-probability))
        log_probability *= self.response_window[..., None]
        return float(np.sum(state_probabilities[:, 1:] * log_probability))

    def _probabilities(self, params: FloatArray) -> FloatArray:
        """Return response probabilities for every interval and latent state."""

        coefficients = np.asarray(params, dtype=float)
        if coefficients.shape != (self.n_parameters,):
            raise ValueError(f"Expected {self.n_parameters} response parameters.")
        linear_predictor = self.design @ coefficients
        return expit(
            linear_predictor[..., None]
            + self.lambda_value * self.state_values
        )


def _response_window(
    observed: BoolArray,
    post_dropout_waves: int | None,
) -> BoolArray:
    """Mark response indicators retained after the final observed outcome."""

    follow_up = np.asarray(observed, dtype=bool)[:, 1:]
    if post_dropout_waves is None:
        return np.ones_like(follow_up)
    if not isinstance(post_dropout_waves, int) or post_dropout_waves < 0:
        raise ValueError("post_dropout_waves must be a nonnegative integer or None.")

    wave = np.arange(follow_up.shape[1])[None, :]
    last_observed = np.where(follow_up, wave, -1).max(axis=1)
    return wave <= last_observed[:, None] + post_dropout_waves


def _right_hand_side(formula: str) -> str:
    """Return the right-hand side of an R-style formula."""

    description = ModelDesc.from_formula(formula)
    return ModelDesc([], description.rhs_termlist).describe()


def _state_values(n_states: int, method: str) -> FloatArray:
    """Return the fixed sensitivity scale ``h(state)``."""

    states = np.arange(n_states, dtype=float)
    if method == "linear":
        return states
    if method == "log1p":
        return np.log1p(states)
    raise ValueError("state_function must be 'linear' or 'log1p'.")
