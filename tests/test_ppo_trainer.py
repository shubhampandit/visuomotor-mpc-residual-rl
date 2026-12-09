"""TDD tests for hybrid/pure PPO training and 4-way locomotion evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hybrid_loco.rl.trainer import TrainConfig, evaluate_controller, train_ppo_policy


def test_train_ppo_hybrid_vision_and_evaluate(tmp_path: Path) -> None:
    """Two quick PPO updates must produce finite metrics and valid checkpoint + eval dict."""
    cfg = TrainConfig(
        mode="hybrid_vision",
        regime="terrain",
        num_updates=2,
        steps_per_rollout=128,
        minibatch_size=64,
        update_epochs=2,
        max_steps=100,
        seed=7,
    )
    result = train_ppo_policy(cfg=cfg, out_dir=tmp_path / "run_hv")
    assert (tmp_path / "run_hv" / "best_policy.pt").exists()
    assert len(result["reward_history"]) == 2
    assert np.isfinite(result["reward_history"]).all()

    metrics = evaluate_controller(
        mode="hybrid_vision",
        regime="terrain",
        ckpt_path=tmp_path / "run_hv" / "best_policy.pt",
        num_episodes=2,
        max_steps=100,
        base_seed=50,
    )
    for key in (
        "mean_distance_m",
        "survival_rate",
        "mean_vx",
        "vx_rmse",
        "cost_of_transport",
        "mean_latency_ms",
    ):
        assert key in metrics
        assert np.isfinite(metrics[key])


def test_evaluate_pure_mpc_baseline() -> None:
    """Pure MPC evaluation works with ckpt_path=None and tracks positive forward progress."""
    metrics = evaluate_controller(
        mode="pure_mpc",
        regime="flat",
        ckpt_path=None,
        num_episodes=2,
        max_steps=150,
        base_seed=10,
    )
    assert metrics["mean_distance_m"] > 0.3
    assert metrics["survival_rate"] == 1.0
