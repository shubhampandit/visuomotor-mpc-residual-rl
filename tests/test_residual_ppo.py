"""TDD tests for DepthActorCritic, GAE buffer, and PPO update step."""

from __future__ import annotations

import numpy as np
import torch

from hybrid_loco.rl.residual_ppo import (
    DepthActorCritic,
    PPOConfig,
    RolloutBuffer,
    extract_proprio_vector,
    ppo_update,
)
from hybrid_loco.types import QuadrupedObs


def test_extract_proprio_vector_shape_and_depth_actor_critic_grad_flow() -> None:
    """Proprio extraction yields 27-D and PPO update backpropagates into depth CNN + critic."""
    obs = QuadrupedObs(
        base_pos=np.array([0.5, 0.0, 0.29]),
        base_vel=np.array([0.6, 0.0, 0.0]),
        base_pitch=0.02,
        base_pitch_rate=-0.05,
        joint_pos=np.zeros(8),
        joint_vel=np.zeros(8),
        foot_contacts=np.array([1.0, 0.0, 0.0, 1.0]),
        gait_phase=0.25,
        depth_map=np.random.rand(1, 48, 64).astype(np.float32),
    )
    prop = extract_proprio_vector(obs)
    assert prop.shape == (27,)

    cfg = PPOConfig(use_vision=True, update_epochs=2, minibatch_size=8)
    policy = DepthActorCritic(cfg)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    buf = RolloutBuffer(
        num_steps=16,
        proprio_dim=27,
        action_dim=8,
        depth_shape=(1, 48, 64),
        device=torch.device("cpu"),
    )

    for step in range(16):
        p_t = torch.from_numpy(prop).unsqueeze(0)
        d_t = torch.rand(1, 1, 48, 64)
        with torch.no_grad():
            act, lp, _, val = policy.get_action_and_value(p_t, d_t)
        buf.add(p_t, d_t, act, lp, reward=0.5, done=(step == 15), value=val)

    buf.compute_gae(torch.zeros(1), gamma=0.99, gae_lambda=0.95)
    stats = ppo_update(policy, opt, buf, cfg, generator=torch.Generator().manual_seed(0))

    assert np.isfinite(stats["policy_loss"])
    assert np.isfinite(stats["value_loss"])
    assert policy.depth_encoder is not None
    vis_grads = [
        p.grad for p in policy.depth_encoder.parameters() if p.requires_grad and p.grad is not None
    ]
    assert len(vis_grads) > 0
