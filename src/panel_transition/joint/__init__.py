"""Joint medication-count and cannabis-status transition model (Paper 2).

The joint state is ``U = (S, A)``: a medication count ``S`` in ``0..M-1`` and a
binary cannabis-use status ``A``. States are indexed ``u = a * M + s`` so the first
``M`` states are non-users and the next ``M`` are users. The joint one-step kernel
factors as ``P(s', a' | s, a) = P_A(a' | a, s) * P_S(s' | s, a)`` and is scored with
the same state-agnostic forward recursion as the single-outcome model.
"""

from .kernel import joint_transition, joint_weights
from .model import JointModel, PreparedJointModel
from .state_space import JointStateSpace
from .use_kernel import UseTransition

__all__ = [
    "JointStateSpace",
    "UseTransition",
    "joint_transition",
    "joint_weights",
    "JointModel",
    "PreparedJointModel",
]
