"""Physical state and controller/reward memory for the AllegroKuka task."""

from dataclasses import dataclass
from typing import Dict

import torch

from .rotations import mm, so3_exp, so3_log

NUM_ARM = 7
NUM_JOINTS = ACTION_DIM = 23
STATE_DIM = 2 * NUM_JOINTS + 18
DYNAMICS_DIM = STATE_DIM - 3 + 3  # 6D rotation and three object scales
DELTA_DIM = 2 * NUM_JOINTS + 12

MEMORY_DIMS = {
    "target": ACTION_DIM,
    "best_tip": 4,
    "best_keypoint": 1,
    "lifted": 1,
    "near_goal_steps": 1,
    "goal_paid": 1,
    "successes": 1,
    "progress": 1,
    "goal_reset": 1,
    "goal_pos": 3,
    "goal_quat": 4,
    "object_init_z": 1,
    "scales": 3,
    "tolerance": 1,
}
MEMORY_KEYS = tuple(MEMORY_DIMS)
MEMORY_SIZES = tuple(MEMORY_DIMS.values())


def pack(q, qd, p, r, v, w):
    return torch.cat((q, qd, p, r.flatten(-2), v, w), -1)


def unpack(x):
    q, qd, p, r, v, w = x.split((NUM_JOINTS, NUM_JOINTS, 3, 9, 3, 3), -1)
    return q, qd, p, r.reshape(*r.shape[:-1], 3, 3), v, w


def dynamics_state(x, memory):
    q, qd, p, r, v, w = unpack(x)
    rotation_6d = r[..., :, :2].transpose(-1, -2).flatten(-2)
    return torch.cat((q, qd, p, rotation_6d, v, w, memory["scales"]), -1)


def integrate(x, delta):
    q, qd, p, r, v, w = unpack(x)
    dq, dqd, dp, dr, dv, dw = delta.split((NUM_JOINTS, NUM_JOINTS, 3, 3, 3, 3), -1)
    return pack(q + dq, qd + dqd, p + dp, mm(r, so3_exp(dr)), v + dv, w + dw)


def difference(x, target):
    q, qd, p, r, v, w = unpack(x)
    qt, qdt, pt, rt, vt, wt = unpack(target)
    return torch.cat((qt - q, qdt - qd, pt - p, so3_log(mm(r.transpose(-1, -2), rt)), vt - v, wt - w), -1)


def flatten_memory(memory: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([memory[key] for key in MEMORY_KEYS], -1)


def unflatten_memory(tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
    return dict(zip(MEMORY_KEYS, tensor.split(MEMORY_SIZES, -1)))


@dataclass
class ActionBounds:
    lo: torch.Tensor
    hi: torch.Tensor
    arm_step: float
    ema: float


def apply_action(memory, action, bounds: ActionBounds) -> torch.Tensor:
    """Compute absolute finger targets and the integrated arm targets."""
    arm = memory["target"][..., :NUM_ARM] + bounds.arm_step * action[..., :NUM_ARM]
    lo, hi = bounds.lo[NUM_ARM:], bounds.hi[NUM_ARM:]
    fingers = 0.5 * (action[..., NUM_ARM:] + 1.0) * (hi - lo) + lo
    fingers = bounds.ema * fingers + (1.0 - bounds.ema) * memory["target"][..., NUM_ARM:]
    return torch.clamp(torch.cat((arm, fingers), -1), bounds.lo, bounds.hi)
