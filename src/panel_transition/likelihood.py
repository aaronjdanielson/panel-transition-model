"""Likelihood calculations for finite-state ordinal transition models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


@dataclass(frozen=True)
class ParameterLayout:
    """Slices for thresholds, the previous-state basis, and covariates."""

    n_thresholds: int
    n_state_terms: int
    n_covariates: int

    def __post_init__(self) -> None:
        if self.n_thresholds < 1:
            raise ValueError("At least one threshold is required.")
        if self.n_state_terms < 0 or self.n_covariates < 0:
            raise ValueError("Parameter counts cannot be negative.")

    @property
    def size(self) -> int:
        """Total number of unconstrained parameters."""

        return self.n_thresholds + self.n_state_terms + self.n_covariates

    def split(self, params: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Split a flat parameter vector into model components."""

        values = np.asarray(params, dtype=float)
        if values.ndim != 1 or values.size != self.size:
            raise ValueError(f"Expected {self.size} parameters; received {values.size}.")

        state_start = self.n_thresholds
        covariate_start = state_start + self.n_state_terms
        return (
            values[:state_start],
            values[state_start:covariate_start],
            values[covariate_start:],
        )


@dataclass(frozen=True)
class ForwardResult:
    """Scaled forward probabilities and subject log likelihoods."""

    filtered: FloatArray
    scales: FloatArray
    loglike_by_subject: FloatArray

    @property
    def loglike(self) -> float:
        """Total observed-data log likelihood."""

        return float(self.loglike_by_subject.sum())


@dataclass(frozen=True)
class SmoothingResult:
    """Posterior state and transition probabilities."""

    backward: FloatArray
    state_probabilities: FloatArray
    transition_probabilities: FloatArray


def ordered_thresholds(raw: ArrayLike, min_gap: float = 1e-8) -> FloatArray:
    """Map unconstrained values to strictly increasing thresholds."""

    values = np.asarray(raw, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Threshold parameters must be a nonempty vector.")
    if min_gap <= 0:
        raise ValueError("min_gap must be positive.")

    thresholds = np.empty_like(values)
    thresholds[0] = values[0]
    if values.size > 1:
        gaps = np.logaddexp(0.0, values[1:]) + min_gap
        thresholds[1:] = values[0] + np.cumsum(gaps)
    return thresholds


def unconstrained_thresholds(
    thresholds: ArrayLike,
    min_gap: float = 1e-8,
) -> FloatArray:
    """Map increasing thresholds back to unconstrained values."""

    values = np.asarray(thresholds, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Thresholds must be a nonempty vector.")
    if min_gap <= 0:
        raise ValueError("min_gap must be positive.")

    raw = np.empty_like(values)
    raw[0] = values[0]
    if values.size == 1:
        return raw

    gaps = np.diff(values) - min_gap
    if np.any(gaps <= 0):
        raise ValueError("Threshold gaps must exceed min_gap.")
    raw[1:] = gaps + np.log(-np.expm1(-gaps))
    return raw


def transition_probabilities(
    params: ArrayLike,
    covariates: ArrayLike,
    state_basis: ArrayLike,
    layout: ParameterLayout,
) -> FloatArray:
    """Return one-step transition probabilities for every previous state.

    Parameters
    ----------
    params:
        Unconstrained thresholds followed by state and covariate coefficients.
    covariates:
        Array with shape ``(subjects, intervals, covariates)``.
    state_basis:
        Basis matrix with shape ``(states, state_terms)``.
    layout:
        Parameter counts used to split ``params``.
    """

    x = np.asarray(covariates, dtype=float)
    basis = np.asarray(state_basis, dtype=float)
    if x.ndim != 3:
        raise ValueError("covariates must have shape (subjects, intervals, terms).")
    if basis.ndim != 2:
        raise ValueError("state_basis must have shape (states, terms).")

    n_states, n_state_terms = basis.shape
    if layout.n_thresholds != n_states - 1:
        raise ValueError("The number of thresholds must equal states minus one.")
    if layout.n_state_terms != n_state_terms:
        raise ValueError("state_basis does not match the parameter layout.")
    if layout.n_covariates != x.shape[-1]:
        raise ValueError("covariates do not match the parameter layout.")

    raw_thresholds, state_coef, covariate_coef = layout.split(params)
    thresholds = ordered_thresholds(raw_thresholds)

    state_eta = basis @ state_coef
    covariate_eta = x @ covariate_coef
    eta = covariate_eta[..., None] + state_eta

    cumulative = expit(thresholds - eta[..., None])
    probabilities = np.empty((*eta.shape, n_states), dtype=float)
    probabilities[..., 0] = cumulative[..., 0]
    probabilities[..., 1:-1] = np.diff(cumulative, axis=-1)
    probabilities[..., -1] = 1.0 - cumulative[..., -1]
    return probabilities


def observation_weights(
    states: ArrayLike,
    n_states: int,
    missing_value: int = -1,
) -> FloatArray:
    """Return deterministic state weights for observed and missing outcomes."""

    y = np.asarray(states, dtype=int)
    if y.ndim != 2 or y.shape[1] < 2:
        raise ValueError("states must have shape (subjects, waves), with waves >= 2.")
    if n_states < 2:
        raise ValueError("n_states must be at least two.")
    if np.any((y[:, 0] < 0) | (y[:, 0] >= n_states)):
        raise ValueError("Baseline states must be observed and in the state space.")

    follow_up = y[:, 1:]
    valid = (follow_up == missing_value) | (
        (follow_up >= 0) & (follow_up < n_states)
    )
    if not np.all(valid):
        raise ValueError("Follow-up states must be missing or in the state space.")

    weights = np.ones((*follow_up.shape, n_states), dtype=float)
    rows, intervals = np.where(follow_up != missing_value)
    weights[rows, intervals] = 0.0
    weights[rows, intervals, follow_up[rows, intervals]] = 1.0
    return weights


def forward_pass(
    probabilities: ArrayLike,
    initial_states: ArrayLike,
    state_weights: ArrayLike,
) -> ForwardResult:
    """Evaluate the scaled forward recursion in ``O(n J M^2)`` time."""

    transition = np.asarray(probabilities, dtype=float)
    initial = np.asarray(initial_states, dtype=int)
    weights = np.asarray(state_weights, dtype=float)

    if transition.ndim != 4:
        raise ValueError("probabilities must have shape (subjects, intervals, states, states).")
    n_subjects, n_intervals, n_states, next_states = transition.shape
    if n_states != next_states:
        raise ValueError("Transition matrices must be square.")
    if initial.shape != (n_subjects,):
        raise ValueError("initial_states must contain one state per subject.")
    if weights.shape != (n_subjects, n_intervals, n_states):
        raise ValueError("state_weights do not match the transition array.")
    if np.any((initial < 0) | (initial >= n_states)):
        raise ValueError("Initial states must lie in the state space.")

    filtered = np.empty((n_subjects, n_intervals + 1, n_states), dtype=float)
    filtered[:, 0] = np.eye(n_states, dtype=float)[initial]
    scales = np.empty((n_subjects, n_intervals), dtype=float)

    for interval in range(n_intervals):
        predicted = np.einsum(
            "ns,nst->nt",
            filtered[:, interval],
            transition[:, interval],
            optimize=True,
        )
        weighted = predicted * weights[:, interval]
        scale = weighted.sum(axis=1)
        if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
            raise FloatingPointError("A forward probability is zero or nonfinite.")

        scales[:, interval] = scale
        filtered[:, interval + 1] = weighted / scale[:, None]

    loglike_by_subject = np.log(scales).sum(axis=1)
    return ForwardResult(filtered, scales, loglike_by_subject)


def smooth_states(
    probabilities: ArrayLike,
    state_weights: ArrayLike,
    forward: ForwardResult,
) -> SmoothingResult:
    """Run the scaled backward recursion and return EM sufficient statistics."""

    transition = np.asarray(probabilities, dtype=float)
    weights = np.asarray(state_weights, dtype=float)
    n_subjects, n_intervals, n_states, _ = transition.shape

    if weights.shape != (n_subjects, n_intervals, n_states):
        raise ValueError("state_weights do not match the transition array.")
    if forward.filtered.shape != (n_subjects, n_intervals + 1, n_states):
        raise ValueError("forward probabilities do not match the transition array.")

    backward = np.ones_like(forward.filtered)
    expected = np.empty_like(transition)

    for interval in range(n_intervals - 1, -1, -1):
        future = weights[:, interval] * backward[:, interval + 1]
        backward[:, interval] = np.einsum(
            "nst,nt->ns",
            transition[:, interval],
            future,
            optimize=True,
        ) / forward.scales[:, interval, None]

        expected[:, interval] = (
            forward.filtered[:, interval, :, None]
            * transition[:, interval]
            * future[:, None, :]
            / forward.scales[:, interval, None, None]
        )

    state_probabilities = forward.filtered * backward
    state_probabilities /= state_probabilities.sum(axis=-1, keepdims=True)
    return SmoothingResult(backward, state_probabilities, expected)


def observed_log_likelihood(
    params: ArrayLike,
    states: ArrayLike,
    covariates: ArrayLike,
    state_basis: ArrayLike,
    layout: ParameterLayout,
    state_weights: ArrayLike | None = None,
) -> ForwardResult:
    """Evaluate the observed-data likelihood for a complete panel."""

    y = np.asarray(states, dtype=int)
    probabilities = transition_probabilities(params, covariates, state_basis, layout)
    weights = (
        observation_weights(y, probabilities.shape[-1])
        if state_weights is None
        else np.asarray(state_weights, dtype=float)
    )
    return forward_pass(probabilities, y[:, 0], weights)


def negative_log_likelihood(
    params: ArrayLike,
    states: ArrayLike,
    covariates: ArrayLike,
    state_basis: ArrayLike,
    layout: ParameterLayout,
    state_weights: ArrayLike | None = None,
) -> float:
    """Return the negative observed-data log likelihood."""

    result = observed_log_likelihood(
        params,
        states,
        covariates,
        state_basis,
        layout,
        state_weights,
    )
    return -result.loglike


def expected_complete_log_likelihood(
    params: ArrayLike,
    expected_transitions: ArrayLike,
    covariates: ArrayLike,
    state_basis: ArrayLike,
    layout: ParameterLayout,
) -> float:
    """Return the EM expected complete-data log likelihood."""

    expected = np.asarray(expected_transitions, dtype=float)
    probabilities = transition_probabilities(params, covariates, state_basis, layout)
    if expected.shape != probabilities.shape:
        raise ValueError("expected_transitions do not match the transition array.")

    tiny = np.finfo(float).tiny
    return float(np.sum(expected * np.log(np.clip(probabilities, tiny, 1.0))))
