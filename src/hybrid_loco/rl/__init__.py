"""Vision-guided Residual PPO modules."""

from hybrid_loco.rl.residual_ppo import (
    DepthActorCritic,
    PPOConfig,
    RolloutBuffer,
    extract_proprio_vector,
    ppo_update,
)
from hybrid_loco.rl.trainer import ControlMode, TrainConfig, evaluate_controller, train_ppo_policy

__all__ = [
    "ControlMode",
    "DepthActorCritic",
    "PPOConfig",
    "RolloutBuffer",
    "TrainConfig",
    "evaluate_controller",
    "extract_proprio_vector",
    "ppo_update",
    "train_ppo_policy",
]
