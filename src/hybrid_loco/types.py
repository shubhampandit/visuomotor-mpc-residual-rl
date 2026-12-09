"""Domain types and protocols for hybrid optimal control and visuomotor RL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]
UInt8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class QuadrupedObs:
    """Immutable proprioceptive + egocentric depth observation snapshot."""

    base_pos: FloatArray       # (3,) [x, y, z]
    base_vel: FloatArray       # (3,) [vx, vy, vz]
    base_pitch: float          # radians (+nose down)
    base_pitch_rate: float     # rad/s
    joint_pos: FloatArray      # (8,) [fl_h, fl_k, fr_h, fr_k, rl_h, rl_k, rr_h, rr_k]
    joint_vel: FloatArray      # (8,)
    foot_contacts: FloatArray  # (4,) [fl, fr, rl, rr] binary/force indicator
    gait_phase: float          # [0, 1) trotting clock phase
    depth_map: Float32Array | None = None  # (1, 48, 64) normalized [0, 1]
    side_rgb: UInt8Array | None = None     # (H, W, 3) optional debug view


@dataclass(frozen=True)
class MPCOutput:
    """Output torques and ground reaction forces from an optimal control backend."""

    torques: FloatArray        # (8,) N*m
    grf_forces: FloatArray     # (4, 2) [Fx, Fz] per leg
    solve_time_ms: float


@runtime_checkable
class OptimalControlBackend(Protocol):
    """Protocol implemented by both native Centroidal QP-MPC and Linux Crocoddyl backends."""

    def reset(self) -> None:
        """Reset internal gait scheduler or warm-start buffers."""
        ...

    def compute_control(self, obs: QuadrupedObs) -> MPCOutput:
        """Compute nominal joint torques and contact forces for current observation."""
        ...
