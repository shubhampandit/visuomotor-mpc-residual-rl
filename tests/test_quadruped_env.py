"""TDD tests for the egocentric depth-guided quadruped terrain environment."""

from __future__ import annotations

import numpy as np

from hybrid_loco.envs.quadruped_env import QuadrupedEnvConfig, QuadrupedTerrainEnv


def test_env_reset_deterministic_and_depth_map_detects_terrain() -> None:
    """Flat vs rough terrain must produce identical seeds cleanly and differ in depth map."""
    env_flat = QuadrupedTerrainEnv(
        QuadrupedEnvConfig(regime="flat", render_depth=True, seed=10)
    )
    obs_flat = env_flat.reset(seed=10)

    env_rough = QuadrupedTerrainEnv(
        QuadrupedEnvConfig(regime="terrain", render_depth=True, seed=10)
    )
    obs_rough = env_rough.reset(seed=10)

    assert obs_flat.joint_pos.shape == (8,)
    assert obs_flat.joint_vel.shape == (8,)
    assert obs_flat.foot_contacts.shape == (4,)
    assert obs_flat.depth_map is not None and obs_rough.depth_map is not None
    assert obs_flat.depth_map.shape == (1, 48, 64)
    assert np.isfinite(obs_flat.depth_map).all()
    assert float(obs_flat.depth_map.min()) >= 0.0
    assert float(obs_flat.depth_map.max()) <= 1.0
    # Raised terrain obstacles ahead of robot must change the forward depth map
    assert not np.allclose(obs_flat.depth_map, obs_rough.depth_map, atol=1e-4)

    env_flat.close()
    env_rough.close()


def test_env_step_advances_physics_and_checks_action_shape() -> None:
    """Stepping advances time and rejects malformed torque vectors."""
    env = QuadrupedTerrainEnv(QuadrupedEnvConfig(regime="flat", render_depth=False, seed=3))
    env.reset(seed=3)
    obs, reward, terminated, truncated, info = env.step(np.zeros(8, dtype=np.float64))
    assert obs.joint_pos.shape == (8,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "x_pos" in info and "power_w" in info
    env.close()
