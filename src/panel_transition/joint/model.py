"""The joint medication-count and cannabis-use transition model.

The medication block reuses the ordinal stay-inflated family: its design is rebuilt
at both use levels (``cannabis_use = 0`` and ``1``) so every cannabis-derived term,
including interactions such as a cannabis-by-month trend, stays internally
consistent. This gives ``P_S(s' | s, a=0)`` and ``P_S(s' | s, a=1)``. The
cannabis-use block adds a small logistic kernel. The two combine into the joint
2M-state matrix and are scored with the shared forward recursion, so missing waves
integrate over the joint state exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from panel_transition import ConstantStayInflation, NoStayInflation, TransitionModel
from panel_transition.likelihood import forward_pass
from panel_transition.state_effects import linear

from .kernel import joint_transition, joint_weights
from .state_space import JointStateSpace
from .use_kernel import UseTransition

FloatArray = NDArray[np.float64]
USE_COLUMN = "cannabis_use"


def _origin_use(use: FloatArray) -> FloatArray:
    """Return the interval-start use as a flat design column, missing filled.

    The medication design is rebuilt at both use levels, so these values do not
    enter the likelihood; they only give the fitted design a full-rank column that
    reflects the observed origin exposure. Unobserved origins take the baseline use.
    """

    origin = np.asarray(use[:, :-1], dtype=float)
    baseline = np.asarray(use[:, 0], dtype=float)
    filled = np.where(origin < 0, baseline[:, None], origin)
    return filled.reshape(-1)


def _design_at(design, frame, panel, level: float) -> FloatArray:
    """Rebuild the medication design with ``cannabis_use`` fixed at ``level``."""

    modified = frame.copy()
    modified[USE_COLUMN] = level
    return design.transform_new(
        modified,
        id_column=panel.id_column,
        interval_column="wave_to",
        subject_ids=panel.subject_ids,
        intervals=panel.schedule[1:],
    )


@dataclass(frozen=True)
class JointModel:
    """A medication formula paired with a logistic cannabis-use kernel."""

    med_formula: str
    max_state: int
    stay: bool = True
    timing: str = "lagged"

    def _med_spec(self) -> TransitionModel:
        inflation = ConstantStayInflation() if self.stay else NoStayInflation()
        return TransitionModel(self.med_formula, linear(self.max_state), stay_inflation=inflation)

    def prepare(self, joint_panel) -> "PreparedJointModel":
        """Build the shared arrays on the transition-informative participants."""

        mask = joint_panel.informative
        panel = joint_panel.panel.subset(mask)
        frame = panel.interval_frame.copy()
        frame[USE_COLUMN] = _origin_use(joint_panel.use[mask])
        med = self._med_spec().prepare(replace(panel, interval_frame=frame))
        covariates = tuple(_design_at(med.design, frame, panel, level) for level in (0.0, 1.0))
        weights = joint_weights(panel.states, joint_panel.use[mask], joint_panel.space)
        initial_states = joint_panel.joint_states[mask][:, 0]
        return PreparedJointModel(
            med, UseTransition(linear(self.max_state).matrix),
            covariates, initial_states, weights, joint_panel.space,
            self.timing == "concurrent",
        )

    def fit(self, joint_panel, **options):
        """Prepare and fit by direct FIML over the joint state space."""

        return self.prepare(joint_panel).fit(**options)


@dataclass(frozen=True)
class PreparedJointModel:
    """Numerical joint model: medication family, use kernel, and joint states."""

    med: object
    use: UseTransition
    covariates_by_use: tuple[FloatArray, FloatArray]
    initial_states: FloatArray
    weights: FloatArray
    space: JointStateSpace
    concurrent: bool = False

    @property
    def n_subjects(self) -> int:
        """Number of transition-informative participants."""

        return self.initial_states.shape[0]

    @property
    def med_size(self) -> int:
        """Number of medication (ordinal, stay-inflated) parameters."""

        return self.med.outcome_size

    @property
    def size(self) -> int:
        """Total number of joint parameters."""

        return self.med_size + self.use.size

    @property
    def names(self) -> tuple[str, ...]:
        """Coefficient names for the medication then the use block."""

        return (*self.med.family.names, *self.use.names)

    def joint_probabilities(self, params: FloatArray) -> FloatArray:
        """Return the joint transition matrices for a full parameter vector."""

        med_outcome = np.asarray(params[: self.med_size], dtype=float)
        use_params = np.asarray(params[self.med_size :], dtype=float)
        blocks = [self.med.family.probabilities(med_outcome, cov) for cov in self.covariates_by_use]
        n_subjects, n_intervals = blocks[0].shape[:2]
        use_p1 = self.use.probabilities(use_params, n_subjects, n_intervals)
        return joint_transition((blocks[0], blocks[1]), use_p1, self.space, self.concurrent)

    def loglike(self, params: FloatArray) -> float:
        """Return the observed-data log likelihood over the joint state space."""

        joint = self.joint_probabilities(params)
        return forward_pass(joint, self.initial_states, self.weights).loglike

    def start_params(self) -> FloatArray:
        """Concatenate deterministic medication and use starting values."""

        return np.concatenate([self.med.family.start_params(), self.use.start_params()])

    def fit(self, **options):
        """Minimise the negative log likelihood with L-BFGS-B."""

        result = minimize(
            lambda params: -self.loglike(params),
            self.start_params(),
            method="L-BFGS-B",
            **options,
        )
        return result
