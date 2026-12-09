"""Unified PPO training and 4-way controller evaluation for hybrid locomotion."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import imageio.v2 as imageio
import numpy as np
import torch

from hybrid_loco.control.centroidal_mpc import CentroidalMPC, MPCConfig
from hybrid_loco.envs.quadruped_env import QuadrupedEnvConfig, QuadrupedTerrainEnv, Regime
from hybrid_loco.rl.residual_ppo import (
    DepthActorCritic,
    PPOConfig,
    RolloutBuffer,
    extract_proprio_vector,
    ppo_update,
)
from hybrid_loco.types import FloatArray

ControlMode = Literal["pure_mpc", "pure_ppo", "hybrid_blind", "hybrid_vision"]


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for PPO policy training."""

    mode: ControlMode = "hybrid_vision"
    regime: Regime = "terrain"
    target_vx: float = 0.75
    residual_torque_scale: float = 10.0
    pure_ppo_torque_scale: float = 24.0
    num_updates: int = 80
    steps_per_rollout: int = 2048
    minibatch_size: int = 128
    update_epochs: int = 6
    max_steps: int = 350
    lr: float = 3e-4
    seed: int = 42


def _mode_uses_vision(mode: ControlMode) -> bool:
    return mode in ("pure_ppo", "hybrid_vision")


def _mode_uses_mpc(mode: ControlMode) -> bool:
    return mode in ("pure_mpc", "hybrid_blind", "hybrid_vision")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_torques(
    mode: ControlMode,
    mpc: CentroidalMPC | None,
    obs: Any,
    rl_action: np.ndarray | None,
    residual_scale: float,
    pure_scale: float,
) -> FloatArray:
    if mode == "pure_mpc":
        assert mpc is not None
        return mpc.compute_control(obs).torques
    assert rl_action is not None
    rl_clipped = np.clip(rl_action.astype(np.float64), -1.0, 1.0)
    if mode == "pure_ppo":
        return rl_clipped * pure_scale
    assert mpc is not None
    mpc_tau = mpc.compute_control(obs).torques
    return np.clip(mpc_tau + rl_clipped * residual_scale, -28.0, 28.0)


def train_ppo_policy(cfg: TrainConfig, out_dir: Path) -> dict[str, Any]:
    """Train ``pure_ppo``, ``hybrid_blind``, or ``hybrid_vision`` via PPO."""
    if cfg.mode == "pure_mpc":
        raise ValueError("pure_mpc does not require PPO training.")

    _set_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_vision = _mode_uses_vision(cfg.mode)
    use_mpc = _mode_uses_mpc(cfg.mode)

    env = QuadrupedTerrainEnv(
        QuadrupedEnvConfig(
            regime=cfg.regime,
            render_depth=use_vision,
            render_side_rgb=False,
            max_steps=cfg.max_steps,
            seed=cfg.seed,
        )
    )
    mpc = (
        CentroidalMPC(MPCConfig(target_vx=cfg.target_vx, dt=env.config.control_dt))
        if use_mpc
        else None
    )

    ppo_cfg = PPOConfig(
        use_vision=use_vision,
        lr=cfg.lr,
        update_epochs=cfg.update_epochs,
        minibatch_size=cfg.minibatch_size,
    )
    policy = DepthActorCritic(ppo_cfg).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    ppo_gen = torch.Generator(device=device).manual_seed(cfg.seed)

    depth_shape = (1, env.config.depth_height, env.config.depth_width) if use_vision else None
    ep_seed = cfg.seed
    obs = env.reset(seed=ep_seed)
    if mpc is not None:
        mpc.reset()

    reward_history: list[float] = []
    dist_history: list[float] = []
    best_score = -float("inf")

    ep_return = 0.0
    try:
        for update_idx in range(1, cfg.num_updates + 1):
            buffer = RolloutBuffer(
                num_steps=cfg.steps_per_rollout,
                proprio_dim=ppo_cfg.proprio_dim,
                action_dim=ppo_cfg.action_dim,
                depth_shape=depth_shape,
                device=device,
            )
            finished_returns: list[float] = []
            finished_dists: list[float] = []

            policy.eval()
            for _ in range(cfg.steps_per_rollout):
                prop_t = torch.from_numpy(extract_proprio_vector(obs)).unsqueeze(0).to(device)
                depth_t = (
                    torch.from_numpy(obs.depth_map).unsqueeze(0).to(device)
                    if use_vision and obs.depth_map is not None
                    else None
                )
                with torch.no_grad():
                    act_t, lp_t, _, val_t = policy.get_action_and_value(prop_t, depth_t)

                torques = _compute_torques(
                    mode=cfg.mode,
                    mpc=mpc,
                    obs=obs,
                    rl_action=act_t.squeeze(0).cpu().numpy(),
                    residual_scale=cfg.residual_torque_scale,
                    pure_scale=cfg.pure_ppo_torque_scale,
                )
                next_obs, reward, terminated, truncated, info = env.step(torques)
                done = terminated or truncated
                buffer.add(prop_t, depth_t, act_t, lp_t, reward, done, val_t)
                ep_return += reward

                if done:
                    finished_returns.append(ep_return)
                    finished_dists.append(float(info["x_pos"]))
                    ep_return = 0.0
                    ep_seed += 1
                    obs = env.reset(seed=ep_seed)
                    if mpc is not None:
                        mpc.reset()
                else:
                    obs = next_obs

            # Bootstrap value at end of rollout
            prop_last = torch.from_numpy(extract_proprio_vector(obs)).unsqueeze(0).to(device)
            depth_last = (
                torch.from_numpy(obs.depth_map).unsqueeze(0).to(device)
                if use_vision and obs.depth_map is not None
                else None
            )
            with torch.no_grad():
                _, last_val = policy.forward(prop_last, depth_last)
            buffer.compute_gae(last_val, gamma=ppo_cfg.gamma, gae_lambda=ppo_cfg.gae_lambda)

            policy.train()
            update_stats = ppo_update(policy, optimizer, buffer, ppo_cfg, generator=ppo_gen)

            mean_ret = float(np.mean(finished_returns)) if finished_returns else ep_return
            mean_dist = float(np.mean(finished_dists)) if finished_dists else float(obs.base_pos[0])
            reward_history.append(mean_ret)
            dist_history.append(mean_dist)

            if mean_ret > best_score:
                best_score = mean_ret
                torch.save(
                    {
                        "model_state": policy.state_dict(),
                        "ppo_cfg": ppo_cfg.__dict__,
                        "train_cfg": cfg.__dict__,
                    },
                    out_dir / "best_policy.pt",
                )

            if update_idx == 1 or update_idx % 10 == 0 or update_idx == cfg.num_updates:
                print(
                    f"[{cfg.mode}] Update {update_idx:03d}/{cfg.num_updates:03d} | "
                    f"mean_ret={mean_ret:.2f} | mean_dist={mean_dist:.2f}m | "
                    f"pg={update_stats['policy_loss']:.4f}",
                    flush=True,
                )
    finally:
        env.close()

    return {
        "mode": cfg.mode,
        "regime": cfg.regime,
        "best_return": best_score,
        "reward_history": reward_history,
        "dist_history": dist_history,
    }


def evaluate_controller(
    mode: ControlMode,
    regime: Regime,
    ckpt_path: Path | None,
    num_episodes: int = 10,
    max_steps: int = 350,
    base_seed: int = 1000,
    target_vx: float = 0.75,
    residual_torque_scale: float = 10.0,
    pure_ppo_torque_scale: float = 24.0,
    save_video_path: Path | None = None,
) -> dict[str, float]:
    """Evaluate a controller across ``num_episodes`` and return locomotion metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_vision = _mode_uses_vision(mode)
    use_mpc = _mode_uses_mpc(mode)

    policy: DepthActorCritic | None = None
    if mode != "pure_mpc":
        if ckpt_path is None:
            raise ValueError(f"ckpt_path is required for mode={mode!r}.")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        ppo_cfg = PPOConfig(**ckpt["ppo_cfg"])
        policy = DepthActorCritic(ppo_cfg).to(device)
        policy.load_state_dict(ckpt["model_state"])
        policy.eval()

    env = QuadrupedTerrainEnv(
        QuadrupedEnvConfig(
            regime=regime,
            render_depth=use_vision,
            render_side_rgb=(save_video_path is not None),
            max_steps=max_steps,
            seed=base_seed,
        )
    )
    mpc = (
        CentroidalMPC(MPCConfig(target_vx=target_vx, dt=env.config.control_dt))
        if use_mpc
        else None
    )

    distances: list[float] = []
    survived = 0
    vx_samples: list[float] = []
    cots: list[float] = []
    latencies_ms: list[float] = []
    video_frames: list[Any] = []

    try:
        for idx in range(num_episodes):
            obs = env.reset(seed=base_seed + idx)
            if mpc is not None:
                mpc.reset()

            fallen = False
            total_energy = 0.0
            for _ in range(max_steps):
                t0 = time.perf_counter()
                rl_act: np.ndarray | None = None
                if policy is not None:
                    prop_t = torch.from_numpy(extract_proprio_vector(obs)).unsqueeze(0).to(device)
                    depth_t = (
                        torch.from_numpy(obs.depth_map).unsqueeze(0).to(device)
                        if use_vision and obs.depth_map is not None
                        else None
                    )
                    with torch.no_grad():
                        mean_t, _ = policy.forward(prop_t, depth_t)
                    rl_act = mean_t.squeeze(0).cpu().numpy()

                torques = _compute_torques(
                    mode=mode,
                    mpc=mpc,
                    obs=obs,
                    rl_action=rl_act,
                    residual_scale=residual_torque_scale,
                    pure_scale=pure_ppo_torque_scale,
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                if save_video_path is not None and idx == 0 and obs.side_rgb is not None:
                    video_frames.append(obs.side_rgb)

                obs, _, terminated, truncated, info = env.step(torques)
                vx_samples.append(float(info["vx"]))
                total_energy += float(info["power_w"]) * env.config.control_dt
                if terminated:
                    fallen = True
                    break
                if truncated:
                    break

            dist = max(0.05, float(obs.base_pos[0]))
            distances.append(float(obs.base_pos[0]))
            if not fallen:
                survived += 1
            # Dimensionless Cost of Transport = E / (m * g * distance)
            cots.append(total_energy / (9.42 * 9.81 * dist))
    finally:
        env.close()

    if save_video_path is not None and video_frames:
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(save_video_path), video_frames, fps=50)

    vx_arr = np.asarray(vx_samples, dtype=np.float64)
    return {
        "mean_distance_m": float(np.mean(distances)),
        "survival_rate": survived / max(1, num_episodes),
        "mean_vx": float(np.mean(vx_arr)) if vx_arr.size else 0.0,
        "vx_rmse": float(np.sqrt(np.mean((vx_arr - target_vx) ** 2))) if vx_arr.size else 0.0,
        "cost_of_transport": float(np.mean(cots)),
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }
