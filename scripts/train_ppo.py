"""CLI to run 4-way locomotion ablation: Pure MPC vs Pure PPO vs Blind Hybrid vs Vision Hybrid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from hybrid_loco.envs.quadruped_env import Regime
from hybrid_loco.rl.trainer import ControlMode, TrainConfig, evaluate_controller, train_ppo_policy


def save_ablation_plot(results: dict[str, Any], out_path: Path) -> None:
    """Plot training curves and cross-regime traversal distance + survival comparison."""
    modes: list[ControlMode] = ["pure_mpc", "pure_ppo", "hybrid_blind", "hybrid_vision"]
    labels = ["Pure MPC", "Pure PPO", "Blind Hybrid", "Vision Hybrid"]
    regimes: list[Regime] = ["flat", "terrain", "hard_ood"]
    colors = ["#4c72b0", "#dd8452", "#8172b3", "#55a868"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    for mode, label, color in zip(modes[1:], labels[1:], colors[1:]):
        if mode in results["training"]:
            axes[0].plot(results["training"][mode]["dist_history"], label=label, color=color, linewidth=1.8)
    axes[0].set_title("Learning Curve on Procedural Terrain")
    axes[0].set_xlabel("PPO Update")
    axes[0].set_ylabel("Mean Episode Distance (m)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    x = np.arange(len(regimes))
    width = 0.2
    for i, (mode, label, color) in enumerate(zip(modes, labels, colors)):
        vals = [results["evaluation"][mode][reg]["mean_distance_m"] for reg in regimes]
        axes[1].bar(x + (i - 1.5) * width, vals, width, label=label, color=color)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Flat", "Rough Terrain", "Hard OOD (Ice+Load)"])
    axes[1].set_ylabel("Mean Distance Traveled (m)")
    axes[1].set_title("Cross-Regime Generalization Benchmark")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    """Train requested modes and run cross-regime evaluation."""
    parser = argparse.ArgumentParser(description="Train & benchmark hybrid locomotion controllers.")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/ablation_v1"))
    parser.add_argument("--num-updates", type=int, default=80)
    parser.add_argument("--steps-per-rollout", type=int, default=2048)
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-videos", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"training": {}, "evaluation": {}}

    learned_modes: list[ControlMode] = ["pure_ppo", "hybrid_blind", "hybrid_vision"]
    ckpts: dict[ControlMode, Path | None] = {"pure_mpc": None}

    for mode in learned_modes:
        run_dir = args.out_dir / mode
        train_res = train_ppo_policy(
            TrainConfig(
                mode=mode,
                regime="terrain",
                num_updates=args.num_updates,
                steps_per_rollout=args.steps_per_rollout,
                seed=args.seed,
            ),
            out_dir=run_dir,
        )
        results["training"][mode] = train_res
        ckpts[mode] = run_dir / "best_policy.pt"

    all_modes: list[ControlMode] = ["pure_mpc", "pure_ppo", "hybrid_blind", "hybrid_vision"]
    regimes: list[Regime] = ["flat", "terrain", "hard_ood"]

    for mode in all_modes:
        results["evaluation"][mode] = {}
        for reg in regimes:
            vid_path = (
                args.out_dir / f"{mode}_{reg}.mp4"
                if args.save_videos and reg == "hard_ood" and mode in ("pure_mpc", "hybrid_vision")
                else None
            )
            metrics = evaluate_controller(
                mode=mode,
                regime=reg,
                ckpt_path=ckpts[mode],
                num_episodes=args.eval_episodes,
                base_seed=2000,
                save_video_path=vid_path,
            )
            results["evaluation"][mode][reg] = metrics
            print(f"EVAL [{mode:14s} | {reg:8s}] -> {metrics}", flush=True)

    (args.out_dir / "loco_ablation_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    save_ablation_plot(results, args.out_dir / "loco_ablation_summary.png")


if __name__ == "__main__":
    main()
