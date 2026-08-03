"""Assemble the joint transition matrix from the medication and use sub-kernels.

The joint one-step law factors as ``P(s', a' | s, a) = P_A(a' | a, s) P_S(s' | s, a)``
with origin-lagged use: the medication kernel depends on the use level at the start
of the interval. In the block layout ``u = a * M + s`` the joint matrix is a
two-by-two grid of ``M`` by ``M`` blocks, one per ``(a, a')`` pair.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .state_space import JointStateSpace

FloatArray = NDArray[np.float64]


def joint_transition(
    med_probs: tuple[FloatArray, FloatArray],
    use_p1: FloatArray,
    space: JointStateSpace,
    concurrent: bool = False,
) -> FloatArray:
    """Return ``P(s', a' | s, a)`` with shape ``(subjects, intervals, 2M, 2M)``.

    Parameters
    ----------
    med_probs:
        Medication kernels for use ``a = 0`` and ``a = 1``, each with shape
        ``(subjects, intervals, M, M)``.
    use_p1:
        ``P(a' = 1 | origin a, origin s)`` with shape ``(subjects, intervals, 2, M)``.
    space:
        The joint state space that fixes the block layout.
    concurrent:
        If ``True`` the medication kernel is indexed by the destination use ``a'``
        (same-visit exposure); by default it uses the origin use ``a`` (lagged).
    """

    n_subjects, n_intervals, n_med, _ = med_probs[0].shape
    joint = np.zeros((n_subjects, n_intervals, space.n_states, space.n_states))
    for use in (0, 1):
        p_next_user = use_p1[..., use, :]
        p_next = (1.0 - p_next_user, p_next_user)
        for next_use in (0, 1):
            block = p_next[next_use][..., None] * med_probs[next_use if concurrent else use]
            joint[..., space.use_block(use), space.use_block(next_use)] = block
    return joint


def joint_weights(med_states, use_states, space):
    """Observation weights over joint states, allowing a latent cannabis status.

    ``med_states`` and ``use_states`` have shape ``(subjects, waves)`` with ``-1``
    for missing. The returned ``(subjects, waves-1, 2M)`` array places, per interval:
    an indicator on the single joint state when both are observed; an indicator on
    both use levels at the observed medication when use is latent; and a uniform row
    over every joint state when medication is missing.
    """

    med = np.asarray(med_states, dtype=int)[:, 1:]
    use = np.asarray(use_states, dtype=int)[:, 1:]
    n_subjects, n_intervals = med.shape
    weights = np.ones((n_subjects, n_intervals, space.n_states))

    observed = med >= 0
    weights[observed] = 0.0
    rows, cols = np.where(observed)
    med_here, use_here = med[rows, cols], use[rows, cols]
    both = use_here >= 0
    weights[rows[both], cols[both], space.encode(med_here[both], use_here[both])] = 1.0
    latent = ~both
    weights[rows[latent], cols[latent], space.encode(med_here[latent], np.zeros(latent.sum(), int))] = 1.0
    weights[rows[latent], cols[latent], space.encode(med_here[latent], np.ones(latent.sum(), int))] = 1.0
    return weights
