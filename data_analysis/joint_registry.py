"""Load the enriched registry panel into joint (medication, cannabis-use) states.

Reuses ``registry.load_panel`` for the medication side (anonymisation, top-coding,
standardisation, interval frame) and adds a wave-aligned cannabis-use array read
from the same anonymised frame. Medication and use are co-observed at a visit, so
the joint state is present when both are and missing otherwise.

Example
-------
>>> # joint = load_joint_panel("data/private/medication_cannabis_panel_long.csv", 10)
>>> # joint.glance()
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from panel_transition import PanelData
from panel_transition.joint import JointStateSpace

from .registry import MODEL_COVARIATES, SCHEDULE, anonymize, standardize

USE_COLUMN = "cannabis_user"  # current_cannabis_use != 0, the validated self-report construct
OBSERVED_COLUMN = "cannabis_observed"


@dataclass(frozen=True)
class JointPanel:
    """Medication panel paired with a wave-aligned cannabis-use array."""

    panel: PanelData
    use: np.ndarray
    joint_states: np.ndarray
    space: JointStateSpace
    scaling: dict

    @property
    def informative(self) -> np.ndarray:
        """Participants with at least one observed follow-up medication.

        Medication is the outcome whose transitions are modelled; a latent cannabis
        status at an otherwise observed wave is integrated over, so it must not drop
        the participant. Under co-observed cannabis this equals the joint-state rule.
        """

        return self.panel.informative

    def glance(self) -> pd.Series:
        """Return a compact summary of the joint panel."""

        follow = self.joint_states[:, 1:]
        med, use = self.space.decode(np.where(follow >= 0, follow, 0))
        moves = follow >= 0
        prev_use = self.use[:, :-1]
        return pd.Series(
            {
                "subjects": self.panel.n_subjects,
                "joint_states": self.space.n_states,
                "observed_followups": int(moves.sum()),
                "informative": int(self.informative.sum()),
                "initiations": int(((prev_use == 0) & (use == 1) & moves).sum()),
                "discontinuations": int(((prev_use == 1) & (use == 0) & moves).sum()),
            },
            name="joint_panel",
            dtype="int64",
        )


def load_joint_panel(path: str, max_state: int, use_98_missing: bool = False) -> JointPanel:
    """Return the joint panel from the enriched long CSV.

    ``use_98_missing`` is a sensitivity: at follow-up it treats the unknown
    ``current_cannabis_use == 98`` code as a latent (integrated) cannabis status
    instead of a user. Baseline stays observed (the validated definition).
    """

    frame, scaling = standardize(anonymize(pd.read_csv(path)))
    panel = PanelData.from_long(
        frame,
        id="analysis_id",
        time="month",
        outcome="raw_count",
        response="response",
        schedule=SCHEDULE,
        max_state=max_state,
        baseline_covariates=MODEL_COVARIATES,
    )
    use = _use_array(frame, panel.subject_ids)
    if use_98_missing:
        use = _strict_use_array(frame, panel.subject_ids, use[:, 0])
    space = JointStateSpace(panel.n_states)
    joint_states = space.encode(panel.states, use)
    return JointPanel(panel, use, joint_states, space, scaling)


def _use_array(frame: pd.DataFrame, subject_ids: tuple) -> np.ndarray:
    """Return a subjects-by-waves cannabis-use array, -1 where use is unobserved."""

    observed = frame[OBSERVED_COLUMN] == 1
    wide_use = frame.loc[observed].pivot(index="analysis_id", columns="month", values=USE_COLUMN)
    wide_use = wide_use.reindex(index=subject_ids, columns=SCHEDULE)
    return np.where(wide_use.isna().to_numpy(), -1, wide_use.to_numpy()).astype(int)


def _strict_use_array(frame: pd.DataFrame, subject_ids: tuple, baseline_use: np.ndarray) -> np.ndarray:
    """Recode use with ``current_cannabis_use == 98`` latent (1/2 user, 0 non-user).

    Baseline is restored to the validated observed status so the initial joint
    state is never latent.
    """

    observed = frame[OBSERVED_COLUMN] == 1
    wide = frame.loc[observed].pivot(index="analysis_id", columns="month", values="current_cannabis_use")
    values = wide.reindex(index=subject_ids, columns=SCHEDULE).to_numpy()
    use = np.where(np.isin(values, [1, 2]), 1, np.where(values == 0, 0, -1))
    use[:, 0] = baseline_use
    return use.astype(int)
