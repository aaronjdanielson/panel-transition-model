"""Public model specification, generic over the transition family.

``TransitionModel`` behaves like an R model specification: it stores a formula and
a *family* that turns parameters into transition matrices. The ordinal family is
the default and can be given directly through ``state_effect`` (with optional
``stay_inflation``) for backward compatibility; count families are passed through
``family``.

Examples
--------
>>> from panel_transition.model import TransitionModel
>>> from panel_transition.state_effects import linear
>>> model = TransitionModel("count ~ treatment + C(wave_to)", linear(3))
>>> model.state_effect.label
'linear'
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .data import PanelData
from .families import Ordinal, StayInflated
from .features import TransitionDesign, build_transition_design
from .likelihood import ForwardResult, forward_pass, smooth_states
from .missingness import IgnorableMAR, PreparedObservationModel
from .stay_inflation import NoStayInflation

if TYPE_CHECKING:
    from .results import TransitionResults

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TransitionModel:
    """Finite-state transition model over a chosen outcome family.

    Parameters
    ----------
    formula:
        R-style formula for interval-level covariates. The response name is
        accepted for readability but only the right-hand side is used.
    state_effect:
        Ordinal previous-state basis ``f(s)``. A convenience shortcut for
        ``family=Ordinal(state_effect)``; leave as ``None`` when passing ``family``.
    missingness:
        Ignorable MAR by default, or a fixed-parameter sensitivity model.
    stay_inflation:
        Structural stay term for the ordinal shortcut; ignored when ``family`` is
        given (wrap the family in ``StayInflated`` instead).
    family:
        An explicit transition family (for example ``Poisson`` or
        ``NegativeBinomial``). Takes precedence over ``state_effect``.
    """

    formula: str
    state_effect: Any = None
    missingness: Any = field(default_factory=IgnorableMAR)
    stay_inflation: Any = field(default_factory=NoStayInflation)
    family: Any = None

    def _family(self) -> Any:
        """Return the family to fit, building the ordinal shortcut when needed."""

        if self.family is not None:
            return self.family
        if self.state_effect is None:
            raise ValueError("Provide either a family or a state_effect.")
        base = Ordinal(self.state_effect)
        if isinstance(self.stay_inflation, NoStayInflation):
            return base
        return StayInflated(base, self.stay_inflation)

    def prepare(self, data: PanelData) -> "PreparedTransitionModel":
        """Validate data and create arrays shared by every estimator."""

        design = build_transition_design(
            self.formula,
            data.interval_frame,
            id_column=data.id_column,
            interval_column="wave_to",
            intervals=data.schedule[1:],
        )
        if design.subject_ids != data.subject_ids:
            raise ValueError("Feature and outcome participant orders do not match.")
        return PreparedTransitionModel(
            model=self,
            data=data,
            design=design,
            family=self._family().prepare(data, design),
            observation=self.missingness.prepare(data),
        )

    def fit(
        self,
        data: PanelData,
        *,
        method: str = "fiml",
        **options: Any,
    ) -> "TransitionResults":
        """Estimate the model by direct FIML or EM.

        Examples
        --------
        >>> # fit = model.fit(panel, method="fiml")
        >>> # print(fit.summary())
        """

        prepared = self.prepare(data)
        if method == "fiml":
            from .estimators.fiml import fit_fiml

            return fit_fiml(prepared, **options)
        if method == "em":
            from .estimators.em import fit_em

            return fit_em(prepared, **options)
        raise ValueError("method must be 'fiml' or 'em'.")


@dataclass(frozen=True)
class PreparedTransitionModel:
    """Numerical representation shared by FIML, EM, and prediction.

    The family owns the outcome parameters and builds the transition matrices; the
    observation model owns the response parameters. This class only stitches the
    two blocks together and runs the forward/backward recursion.
    """

    model: TransitionModel
    data: PanelData
    design: TransitionDesign
    family: Any
    observation: PreparedObservationModel

    @property
    def layout(self):
        """Ordinal parameter layout, exposed for backward compatibility."""

        return self.family.layout

    @property
    def outcome_size(self) -> int:
        """Number of transition (family) parameters."""

        return self.family.size

    @property
    def size(self) -> int:
        """Total number of outcome and response parameters."""

        return self.outcome_size + self.observation.n_parameters

    @property
    def natural_names(self) -> tuple[str, ...]:
        """Human-readable coefficient names in reported order."""

        return (*self.family.names, *self.observation.names)

    @property
    def reparameterized(self) -> tuple[int, ...]:
        """Indices whose raw and reported scales differ (unsafe to profile)."""

        return self.family.reparameterized

    @property
    def group_slices(self) -> dict[str, slice]:
        """Parameter slices used by R-style summary sections."""

        slices = dict(self.family.group_slices())
        slices["response"] = slice(self.outcome_size, self.size)
        return slices

    def split(self, params: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Split a full raw parameter vector into outcome and response parts."""

        values = np.asarray(params, dtype=float)
        if values.shape != (self.size,):
            raise ValueError(f"Expected {self.size} parameters; received {values.size}.")
        return values[: self.outcome_size], values[self.outcome_size :]

    def start_params(self) -> FloatArray:
        """Concatenate deterministic family and response starting values."""

        return np.concatenate([self.family.start_params(), self.observation.start_params])

    def transition_probabilities(
        self,
        params: FloatArray,
        covariates: FloatArray | None = None,
    ) -> FloatArray:
        """Return one-step medication-state probabilities."""

        outcome, _ = self.split(params)
        x = self.design.values if covariates is None else np.asarray(covariates, dtype=float)
        return self.family.probabilities(outcome, x)

    def forward(self, params: FloatArray) -> ForwardResult:
        """Evaluate the joint observed-data likelihood."""

        outcome, response = self.split(params)
        probabilities = self.family.probabilities(outcome, self.design.values)
        weights = self.observation.weights(response, self.data)
        return forward_pass(probabilities, self.data.states[:, 0], weights)

    def loglike(self, params: FloatArray) -> float:
        """Return the total observed-data log likelihood."""

        return self.forward(params).loglike

    def loglike_by_subject(self, params: FloatArray) -> FloatArray:
        """Return one observed-data log likelihood per participant."""

        return self.forward(params).loglike_by_subject

    def negative_loglike(self, params: FloatArray) -> float:
        """Return the optimizer-facing negative log likelihood."""

        return -self.loglike(params)

    def expected_complete_loglike(
        self,
        params: FloatArray,
        expected_transitions: FloatArray,
        state_probabilities: FloatArray,
    ) -> float:
        """Return the EM objective for fixed posterior state weights."""

        outcome, response = self.split(params)
        probabilities = self.family.probabilities(outcome, self.design.values)
        expected = np.asarray(expected_transitions, dtype=float)
        tiny = np.finfo(float).tiny
        value = float(np.sum(expected * np.log(np.clip(probabilities, tiny, 1.0))))
        return value + self.observation.expected_log_likelihood(
            response,
            state_probabilities,
            self.data,
        )

    def smooth(self, params: FloatArray):
        """Return posterior state and transition probabilities."""

        outcome, response = self.split(params)
        probabilities = self.family.probabilities(outcome, self.design.values)
        weights = self.observation.weights(response, self.data)
        forward = forward_pass(probabilities, self.data.states[:, 0], weights)
        return smooth_states(probabilities, weights, forward)

    def natural_params(self, raw_params: FloatArray) -> FloatArray:
        """Map raw parameters to the reported scale, per family and response block."""

        outcome, response = self.split(raw_params)
        return np.concatenate([self.family.natural_params(outcome), response])

    def natural_jacobian(self, raw_params: FloatArray) -> FloatArray:
        """Return the Jacobian from raw to reported parameters."""

        outcome, _ = self.split(raw_params)
        jacobian = np.eye(self.size, dtype=float)
        jacobian[: self.outcome_size, : self.outcome_size] = self.family.natural_jacobian(outcome)
        return jacobian
