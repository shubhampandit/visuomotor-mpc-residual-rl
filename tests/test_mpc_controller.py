"""TDD tests for analytical leg kinematics and Centroidal QP-MPC controller."""

from __future__ import annotations

import numpy as np

from hybrid_loco.control.centroidal_mpc import CentroidalMPC, MPCConfig
from hybrid_loco.envs.quadruped_env import QuadrupedEnvConfig, QuadrupedTerrainEnv


def test_leg_jacobian_matches_finite_differences() -> None:
    """Sagittal 2-link leg Jacobian must match central finite differences."""
    mpc = CentroidalMPC(MPCConfig())
    hip, knee = 0.55, -1.10
    jac = mpc.leg_jacobian(hip, knee)

    eps = 1e-6
    p_hx_p = mpc.leg_fk(hip + eps, knee)
    p_hx_m = mpc.leg_fk(hip - eps, knee)
    p_kx_p = mpc.leg_fk(hip, knee + eps)
    p_kx_m = mpc.leg_fk(hip, knee - eps)

    jac_fd = np.column_stack([(p_hx_p - p_hx_m) / (2 * eps), (p_kx_p - p_kx_m) / (2 * eps)])
    np.testing.assert_allclose(jac, jac_fd, atol=1e-5)


def test_centroidal_mpc_trots_forward_on_flat_ground() -> None:
    """Pure analytical Centroidal MPC must walk >= 1.2 m forward without falling on flat ground."""
    env = QuadrupedTerrainEnv(
        QuadrupedEnvConfig(regime="flat", render_depth=False, max_steps=350, seed=0)
    )
    obs = env.reset(seed=0)
    mpc = CentroidalMPC(MPCConfig(target_vx=0.65, dt=env.config.control_dt))
    mpc.reset()

    for _ in range(350):
        out = mpc.compute_control(obs)
        assert out.torques.shape == (8,)
        assert np.isfinite(out.torques).all()
        obs, _, terminated, truncated, _ = env.step(out.torques)
        if terminated or truncated:
            break

    assert float(obs.base_pos[0]) >= 1.2, f"Expected forward progress >= 1.2 m, got {obs.base_pos[0]:.3f}"
    assert float(obs.base_pos[2]) >= 0.18, f"Robot collapsed: z={obs.base_pos[2]:.3f}"
    env.close()
