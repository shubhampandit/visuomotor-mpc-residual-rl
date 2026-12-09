"""Egocentric depth-conditioned Residual PPO actor-critic for hybrid locomotion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from hybrid_loco.types import QuadrupedObs


def extract_proprio_vector(obs: QuadrupedObs) -> NDArray[np.float32]:
    """Convert ``QuadrupedObs`` into a normalized 27-D proprioceptive feature vector."""
    phase_rad = 2.0 * math.pi * obs.gait_phase
    vec = np.concatenate(
        [
            np.array(
                [
                    obs.base_pos[2],
                    obs.base_vel[0],
                    obs.base_vel[2],
                    obs.base_pitch,
                    obs.base_pitch_rate,
                    math.sin(phase_rad),
                    math.cos(phase_rad),
                ],
                dtype=np.float32,
            ),
            obs.joint_pos.astype(np.float32),
            obs.joint_vel.astype(np.float32) * 0.1,
            obs.foot_contacts.astype(np.float32),
        ],
        axis=0,
    )
    return vec


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for PPO training."""

    proprio_dim: int = 27
    action_dim: int = 8
    depth_height: int = 48
    depth_width: int = 64
    use_vision: bool = True
    hidden_dim: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    lr: float = 3e-4
    update_epochs: int = 6
    minibatch_size: int = 128
    max_grad_norm: float = 0.5


class DepthEncoder(nn.Module):
    """Lightweight CNN encoding ``(B, 1, 48, 64)`` forward depth maps into ``(B, 64)``."""

    def __init__(self, height: int = 48, width: int = 64, out_dim: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
        )
        h_out = math.ceil(math.ceil(math.ceil(height / 2) / 2) / 2)
        w_out = math.ceil(math.ceil(math.ceil(width / 2) / 2) / 2)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * h_out * w_out, out_dim),
            nn.LayerNorm(out_dim),
            nn.ELU(),
        )

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """Encode depth batch ``(B, 1, H, W)`` into ``(B, out_dim)``."""
        out: torch.Tensor = self.proj(self.conv(depth))
        return out


class DepthActorCritic(nn.Module):
    """Gaussian actor-critic conditioned on proprioception and optional egocentric depth."""

    def __init__(self, config: PPOConfig) -> None:
        super().__init__()
        self.cfg = config
        vision_dim = 64 if config.use_vision else 0
        self.depth_encoder = (
            DepthEncoder(config.depth_height, config.depth_width, out_dim=64)
            if config.use_vision
            else None
        )
        in_dim = config.proprio_dim + vision_dim

        self.actor_net = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.ELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ELU(),
            nn.Linear(config.hidden_dim, config.action_dim),
        )
        # Initialize output layer near zero so hybrid policy starts close to nominal MPC
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor_net[-1].bias)

        self.critic_net = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.ELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ELU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((config.action_dim,), -1.2))

    def _encode_features(
        self,
        proprio: torch.Tensor,
        depth: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.depth_encoder is not None:
            if depth is None:
                raise ValueError("depth tensor is required when use_vision=True.")
            vis = self.depth_encoder(depth)
            return torch.cat([proprio, vis], dim=-1)
        return proprio

    def forward(
        self,
        proprio: torch.Tensor,
        depth: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return bounded action mean ``tanh(mu)`` in ``[-1, 1]`` and state value."""
        feats = self._encode_features(proprio, depth)
        mean = torch.tanh(self.actor_net(feats))
        value: torch.Tensor = self.critic_net(feats).squeeze(-1)
        return mean, value

    def get_action_and_value(
        self,
        proprio: torch.Tensor,
        depth: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or evaluate) action, log-prob, entropy, and value."""
        mean, value = self.forward(proprio, depth)
        log_std = torch.clamp(self.log_std, -3.5, 0.5).expand_as(mean)
        std = torch.exp(log_std)
        if action is None:
            action = mean + std * torch.randn_like(mean)
        var = std * std
        log_prob = (
            -0.5 * ((action - mean) ** 2 / var + 2.0 * log_std + math.log(2.0 * math.pi))
        ).sum(dim=-1)
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum(dim=-1)
        return action, log_prob, entropy, value


class RolloutBuffer:
    """Fixed-capacity trajectory storage with GAE(lambda) advantage computation."""

    def __init__(
        self,
        num_steps: int,
        proprio_dim: int,
        action_dim: int,
        depth_shape: tuple[int, int, int] | None,
        device: torch.device,
    ) -> None:
        self.num_steps = num_steps
        self.device = device
        self.proprio = torch.zeros((num_steps, proprio_dim), dtype=torch.float32, device=device)
        self.depth = (
            torch.zeros((num_steps, *depth_shape), dtype=torch.float32, device=device)
            if depth_shape is not None
            else None
        )
        self.actions = torch.zeros((num_steps, action_dim), dtype=torch.float32, device=device)
        self.log_probs = torch.zeros(num_steps, dtype=torch.float32, device=device)
        self.rewards = torch.zeros(num_steps, dtype=torch.float32, device=device)
        self.dones = torch.zeros(num_steps, dtype=torch.float32, device=device)
        self.values = torch.zeros(num_steps, dtype=torch.float32, device=device)
        self.advantages = torch.zeros(num_steps, dtype=torch.float32, device=device)
        self.returns = torch.zeros(num_steps, dtype=torch.float32, device=device)
        self._ptr = 0

    def add(
        self,
        proprio: torch.Tensor,
        depth: torch.Tensor | None,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: float,
        done: bool,
        value: torch.Tensor,
    ) -> None:
        """Append one transition to the rollout buffer."""
        if self._ptr >= self.num_steps:
            raise IndexError("RolloutBuffer is full.")
        self.proprio[self._ptr] = proprio.squeeze(0)
        if self.depth is not None and depth is not None:
            self.depth[self._ptr] = depth.squeeze(0)
        self.actions[self._ptr] = action.squeeze(0)
        self.log_probs[self._ptr] = log_prob.squeeze(0)
        self.rewards[self._ptr] = reward
        self.dones[self._ptr] = 1.0 if done else 0.0
        self.values[self._ptr] = value.squeeze(0)
        self._ptr += 1

    def compute_gae(self, last_value: torch.Tensor, gamma: float, gae_lambda: float) -> None:
        """Compute Generalized Advantage Estimation and discounted returns."""
        last_gae = torch.zeros((), dtype=torch.float32, device=self.device)
        next_val = last_value.squeeze(0)
        for t in reversed(range(self._ptr)):
            non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_val * non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            self.advantages[t] = last_gae
            next_val = self.values[t]
        self.returns[: self._ptr] = self.advantages[: self._ptr] + self.values[: self._ptr]


def ppo_update(
    policy: DepthActorCritic,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    config: PPOConfig,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Run clipped PPO policy + value updates over the collected rollout buffer."""
    n = buffer._ptr
    adv = buffer.advantages[:n]
    adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

    pg_losses: list[float] = []
    v_losses: list[float] = []
    ent_losses: list[float] = []

    for _ in range(config.update_epochs):
        perm = torch.randperm(n, device=buffer.device, generator=generator)
        for start in range(0, n, config.minibatch_size):
            mb_idx = perm[start : start + config.minibatch_size]
            mb_prop = buffer.proprio[mb_idx]
            mb_depth = buffer.depth[mb_idx] if buffer.depth is not None else None
            mb_act = buffer.actions[mb_idx]
            mb_old_lp = buffer.log_probs[mb_idx]
            mb_adv = adv_norm[mb_idx]
            mb_ret = buffer.returns[mb_idx]

            _, new_lp, entropy, new_val = policy.get_action_and_value(
                mb_prop, mb_depth, action=mb_act
            )
            ratio = torch.exp(new_lp - mb_old_lp)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * mb_adv
            pg_loss = -torch.min(surr1, surr2).mean()
            v_loss = F.mse_loss(new_val, mb_ret)
            ent_loss = entropy.mean()

            total_loss = pg_loss + config.vf_coef * v_loss - config.ent_coef * ent_loss
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(total_loss)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()

            pg_losses.append(float(pg_loss.item()))
            v_losses.append(float(v_loss.item()))
            ent_losses.append(float(ent_loss.item()))

    return {
        "policy_loss": float(np.mean(pg_losses)),
        "value_loss": float(np.mean(v_losses)),
        "entropy": float(np.mean(ent_losses)),
    }
