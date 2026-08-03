"""The joint (medication, cannabis-use) state space and its index arithmetic.

The joint state ``u`` packs a medication count ``s`` in ``0..M-1`` and a binary use
flag ``a`` as ``u = a * M + s``. This block layout keeps the two non-user and user
medication blocks contiguous, so a transition matrix over ``u`` reads as a two-by-two
grid of medication-sized blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int_]


@dataclass(frozen=True)
class JointStateSpace:
    """Encode and decode joint states over ``M`` medication levels and use in {0, 1}."""

    n_med: int

    def __post_init__(self) -> None:
        if self.n_med < 2:
            raise ValueError("n_med must be at least two.")

    @property
    def n_use(self) -> int:
        """Number of cannabis-use levels (non-user and user)."""

        return 2

    @property
    def n_states(self) -> int:
        """Total number of joint states, ``2 * M``."""

        return self.n_use * self.n_med

    def encode(self, med: IntArray, use: IntArray) -> IntArray:
        """Return the joint index for medication and use arrays, preserving -1 missing."""

        med = np.asarray(med, dtype=int)
        use = np.asarray(use, dtype=int)
        missing = (med < 0) | (use < 0)
        joint = use * self.n_med + med
        joint[missing] = -1
        return joint

    def decode(self, joint: IntArray) -> tuple[IntArray, IntArray]:
        """Return medication and use arrays for a joint index array."""

        joint = np.asarray(joint, dtype=int)
        return joint % self.n_med, joint // self.n_med

    @property
    def med_of_state(self) -> IntArray:
        """Medication level for each joint state ``0..2M-1``."""

        return np.arange(self.n_states) % self.n_med

    @property
    def use_of_state(self) -> IntArray:
        """Use level for each joint state ``0..2M-1``."""

        return np.arange(self.n_states) // self.n_med

    def use_block(self, use: int) -> slice:
        """Return the contiguous joint-state slice for a given use level."""

        return slice(use * self.n_med, (use + 1) * self.n_med)
