"""Self-contained Kaggle GPU runner for 4-way Vision-Guided MPC + Residual PPO ablation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")


def _install_runtime_deps() -> None:
    pkgs = ["mujoco>=3.2.0", "osqp>=0.6.7", "imageio[ffmpeg]>=2.34.0"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _locate_src_root() -> Path:
    candidates = [
        Path("/kaggle/input/visuomotor-mpc-residual-rl-src/src"),
        Path("/kaggle/input/datasets"),
    ]
    for cand in candidates:
        if (cand / "hybrid_loco").is_dir():
            return cand
    for hit in Path("/kaggle/input").rglob("hybrid_loco"):
        if hit.is_dir():
            return hit.parent
    raise FileNotFoundError("Could not locate hybrid_loco package under /kaggle/input")


def main() -> None:
    """Install deps and execute full 4-way locomotion ablation on Kaggle P100."""
    _install_runtime_deps()
    src_root = _locate_src_root()
    sys.path.insert(0, str(src_root))

    scripts_dir = src_root.parent / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import train_ppo as tp  # type: ignore[import-not-found]

    work_dir = Path("/kaggle/working")
    argv_backup = sys.argv
    sys.argv = [
        "train_ppo.py",
        "--out-dir",
        str(work_dir / "loco_ablation_v1"),
        "--num-updates",
        "100",
        "--steps-per-rollout",
        "2048",
        "--eval-episodes",
        "15",
        "--save-videos",
    ]
    try:
        tp.main()
    finally:
        sys.argv = argv_backup


if __name__ == "__main__":
    main()
