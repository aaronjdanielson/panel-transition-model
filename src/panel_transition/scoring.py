"""Participant-level cross-validation by the held-out observed-data log score.

The score is the exact observed-data predictive log likelihood on held-out
participants: for each fold the model is refit on the other folds and evaluated on
the held-out participants with :meth:`TransitionResults.score`, which integrates
over their missing waves. Folds are assigned by participant, so no participant
crosses folds, and the same ``seed`` gives identical folds to every candidate
model --- the requirement for a fair comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PanelData


def participant_folds(n_subjects: int, folds: int, seed: int) -> np.ndarray:
    """Assign each participant to one of ``folds`` groups, balanced and shuffled."""

    if folds < 2 or folds > n_subjects:
        raise ValueError("folds must be between 2 and the number of participants.")
    generator = np.random.default_rng(seed)
    return generator.permutation(n_subjects) % folds


def cross_validate(model, panel: PanelData, folds: int = 5, seed: int = 0) -> pd.Series:
    """Return the total and per-fold held-out log score for one candidate model."""

    assignment = participant_folds(panel.n_subjects, folds, seed)
    per_fold = np.empty(folds, dtype=float)
    for fold in range(folds):
        held_out = assignment == fold
        fit = model.fit(panel.subset(~held_out), method="fiml")
        per_fold[fold] = float(fit.score(panel.subset(held_out)).sum())
    return pd.Series(
        {
            "cv_log_score": float(per_fold.sum()),
            "cv_log_score_sd": float(per_fold.std(ddof=1)),
            "folds": folds,
        },
        name="cross-validation",
    )
