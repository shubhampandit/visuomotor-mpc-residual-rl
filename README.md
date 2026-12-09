# Visuomotor Hybrid Control: Egocentric Depth-Guided Centroidal QP-MPC + Residual PPO

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo%204.1-orange.svg)](https://mujoco.org/)
[![MPC](https://img.shields.io/badge/Control-Centroidal%20QP--MPC%20(OSQP)-green.svg)](https://osqp.org/)

A legged locomotion research codebase combining **analytical Centroidal Quadratic-Program Model Predictive Control (QP-MPC)** with an **egocentric forward-depth Residual PPO** policy in **MuJoCo** for terrain-aware traversal under unseen step obstacles, low-friction ice patches, and unknown payload disturbances.

![Quadruped Terrain & Egocentric Forward Depth Camera](docs/mpc_terrain_preview.png)

---

## Key Empirical Results (Kaggle Tesla P100, 204,800 Steps / RL Policy, 15 Eval Episodes / Regime)

| Controller | Regime | Distance (m) | Survival | $v_x$ RMSE | Cost of Transport | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Pure MPC` | Flat | `1.48` | `100%` | `0.340` | **`0.81`** | `2.27 ms` |
| `Pure PPO` | Flat | `0.54` | `100%` | `0.668` | `3.12` | `1.01 ms` |
| `Blind Hybrid` | Flat | `2.91` | `100%` | **`0.204`** | `1.47` | `2.90 ms` |
| **`Vision Hybrid`** | **Flat** | **`3.15`** | **`100%`** | `0.261` | `1.24` | `3.36 ms` |
| `Pure MPC` | Rough Terrain | `1.13` | `100%` | `0.453` | **`1.06`** | `2.27 ms` |
| `Pure PPO` | Rough Terrain | `0.59` | `80%` | `0.654` | `2.62` | `1.01 ms` |
| **`Blind Hybrid`** | **Rough Terrain** | **`2.49`** | **`100%`** | **`0.232`** | `1.51` | `2.85 ms` |
| `Vision Hybrid` | Rough Terrain | `1.59` | `100%` | `0.490` | `1.98` | `3.29 ms` |
| `Pure MPC` | Hard OOD (Ice + Payload) | `1.08` | `86.7%` | **`0.458`** | **`0.85`** | `3.18 ms` |
| `Pure PPO` | Hard OOD (Ice + Payload) | `0.46` | `80%` | `0.644` | `3.70` | `1.03 ms` |
| **`Blind Hybrid`** | **Hard OOD (Ice + Payload)** | **`1.46`** | **`100%`** | `0.472` | `2.08` | `2.86 ms` |
| **`Vision Hybrid`** | **Hard OOD (Ice + Payload)** | `1.34` | **`100%`** | `0.492` | `2.33` | `4.57 ms` |

![Cross-Regime Locomotion Learning Curves & Ablation](docs/loco_ablation_summary.png)

*Hard-OOD rollout video (`Vision Hybrid` achieving 100% survival over ice + raised steps + payload):* [docs/hybrid_vision_hard_ood.mp4](docs/hybrid_vision_hard_ood.mp4).

---

## Architecture

1. **8-DOF Quadruped Terrain & Depth Environment (`src/hybrid_loco/envs/quadruped_env.py`)**
   * 100 Hz torque-controlled sagittal quadruped with an onboard forward-looking depth camera (`head_depth_cam`, `48×64` normalized metric depth).
   * Three evaluation regimes: `flat` ($\mu = 0.85$), `terrain` (procedural raised step-blocks), and `hard_ood` (taller blocks, $\mu \in [0.20, 0.55]$ ice patches, and $+1\text{–}3\text{ kg}$ unknown trunk payload).
2. **Analytical Centroidal QP-MPC (`src/hybrid_loco/control/centroidal_mpc.py`)**
   * Diagonal trotting gait scheduler solving a strictly convex `OSQP` program for stance Ground Reaction Forces $(F_x, F_z)$ subject to friction cones, mapped via analytical leg Jacobians ($\tau = -J^T F$) paired with Raibert swing-leg tracking.
3. **Depth-Conditioned Residual PPO (`src/hybrid_loco/rl/residual_ppo.py`, `src/hybrid_loco/rl/trainer.py`)**
   * 3-layer Depth CNN + 27-D proprioceptive MLP Actor-Critic trained with clipped PPO and GAE($\lambda$), executing at `2.85–4.57 ms`/step (**>215 Hz**).

## Quickstart

```powershell
.\.venv\Scripts\Activate.ps1

# Run unit & controller tests, strict mypy, and ruff
pytest
mypy src tests
ruff check src tests scripts kaggle_kernel

# Run local 4-way sanity benchmark
python scripts/train_ppo.py --num-updates 4 --steps-per-rollout 512 --eval-episodes 2

# Launch full 4-way ablation on Kaggle P100
python scripts/launch_kaggle.py --machine-shape NvidiaTeslaP100 --slug hybrid-loco-ppo-v3
```

## Technical Report
See the compiled 2-page IEEE technical report at [paper/Hybrid_Locomotion_Report.pdf](paper/Hybrid_Locomotion_Report.pdf) (source: [paper/main.tex](paper/main.tex)).
