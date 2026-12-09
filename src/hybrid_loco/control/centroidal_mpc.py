"""Analytical Centroidal QP-MPC + Raibert swing controller for sagittal quadruped locomotion."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse

from hybrid_loco.types import FloatArray, MPCOutput, QuadrupedObs


@dataclass(frozen=True)
class MPCConfig:
    """Physical and tuning parameters for the nominal Centroidal QP-MPC."""

    mass_kg: float = 9.42
    inertia_yy: float = 0.25
    gravity: float = 9.81
    l1: float = 0.18
    l2: float = 0.18
    hip_x_offset: float = 0.18
    dt: float = 0.01
    target_vx: float = 0.65
    target_z: float = 0.31
    duty_factor: float = 0.55
    swing_clearance_z: float = 0.075
    nominal_mu: float = 0.80
    fz_min: float = 8.0
    fz_max: float = 130.0
    kp_z: float = 260.0
    kd_z: float = 34.0
    kp_vx: float = 28.0
    kp_pitch: float = 55.0
    kd_pitch: float = 8.0
    kp_swing: float = 12.0
    kd_swing: float = 0.35
    max_torque: float = 28.0


class CentroidalMPC:
    """Trotting gait Centroidal QP-MPC (stance GRF optimization + Raibert swing tracking)."""

    def __init__(self, config: MPCConfig | None = None) -> None:
        self._cfg = config or MPCConfig()
        # Diagonal trot offsets: FL(0), FR(1), RL(2), RR(3)
        self._phase_offsets = (0.0, 0.5, 0.5, 0.0)
        self._hip_x_signs = (1.0, 1.0, -1.0, -1.0)

    def reset(self) -> None:
        """Reset stateless MPC buffers."""

    def leg_fk(self, hip: float, knee: float) -> FloatArray:
        """Compute 2D foot position ``[x, z]`` relative to hip in sagittal frame."""
        l1, l2 = self._cfg.l1, self._cfg.l2
        q12 = hip + knee
        x = -l1 * np.sin(hip) - l2 * np.sin(q12)
        z = -l1 * np.cos(hip) - l2 * np.cos(q12)
        return np.array([x, z], dtype=np.float64)

    def leg_jacobian(self, hip: float, knee: float) -> FloatArray:
        """Compute analytical ``(2, 2)`` translational Jacobian ``d[x, z]/d[hip, knee]``."""
        l1, l2 = self._cfg.l1, self._cfg.l2
        q12 = hip + knee
        dx_dh = -l1 * np.cos(hip) - l2 * np.cos(q12)
        dx_dk = -l2 * np.cos(q12)
        dz_dh = l1 * np.sin(hip) + l2 * np.sin(q12)
        dz_dk = l2 * np.sin(q12)
        return np.array([[dx_dh, dx_dk], [dz_dh, dz_dk]], dtype=np.float64)

    def _leg_ik(self, target_x: float, target_z: float) -> tuple[float, float]:
        """Analytical 2-link sagittal inverse kinematics for crouched knee-backward config."""
        l1, l2 = self._cfg.l1, self._cfg.l2
        r2 = float(target_x * target_x + target_z * target_z)
        max_r = (l1 + l2) * 0.97
        min_r = 0.08
        r = float(np.clip(np.sqrt(r2), min_r, max_r))
        cos_k = np.clip((r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.99, 0.99)
        # Negative knee angle bends calf forward (consistent with crouch init knee=-1.16)
        knee = -float(np.arccos(cos_k))
        alpha = float(np.arctan2(-target_x, -target_z))
        beta = float(np.arctan2(l2 * np.sin(-knee), l1 + l2 * np.cos(-knee)))
        hip = float(np.clip(alpha + beta, -1.4, 1.4))
        knee = float(np.clip(knee, -2.45, -0.25))
        return hip, knee

    def _solve_stance_grf_qp(
        self,
        obs: QuadrupedObs,
        stance_flags: list[bool],
        foot_rel_pos: list[FloatArray],
    ) -> FloatArray:
        """Solve strictly convex OSQP program for 2D ground reaction forces [Fx, Fz] per leg."""
        cfg = self._cfg
        # Desired centroidal wrench: [Fx_tot, Fz_tot, tau_pitch_tot]
        fx_des = cfg.kp_vx * (cfg.target_vx - float(obs.base_vel[0]))
        fz_des = (
            cfg.mass_kg * cfg.gravity
            + cfg.kp_z * (cfg.target_z - float(obs.base_pos[2]))
            - cfg.kd_z * float(obs.base_vel[2])
        )
        # Note: +pitch is nose down; positive torque around +Y pitches nose down, so oppose pitch
        tau_des = -cfg.kp_pitch * obs.base_pitch - cfg.kd_pitch * obs.base_pitch_rate

        b_des = np.array([fx_des, fz_des, tau_des], dtype=np.float64)
        w_wrench = np.diag([4.0, 14.0, 6.0])

        # Build 3x8 centroidal grasp matrix A_c mapping [Fx_i, Fz_i]_{i=0..3} -> [Fx, Fz, My]
        # Torque around CoM Y-axis from force F=[Fx, Fz] at r=[rx, rz]: (r x F)_y = rz*Fx - rx*Fz
        a_c = np.zeros((3, 8), dtype=np.float64)
        for leg_idx in range(4):
            if not stance_flags[leg_idx]:
                continue
            rx = self._hip_x_signs[leg_idx] * cfg.hip_x_offset + float(foot_rel_pos[leg_idx][0])
            rz = float(foot_rel_pos[leg_idx][1])
            c = 2 * leg_idx
            a_c[0, c] = 1.0
            a_c[1, c + 1] = 1.0
            a_c[2, c] = rz
            a_c[2, c + 1] = -rx

        reg = np.diag([0.25, 0.005] * 4)
        p_mat = sparse.csc_matrix(a_c.T @ w_wrench @ a_c + reg)
        q_vec = -(a_c.T @ w_wrench @ b_des)

        # Constraints: friction cone -mu*Fz <= Fx <= mu*Fz, and Fz bounds per stance leg
        rows: list[FloatArray] = []
        l_bounds: list[float] = []
        u_bounds: list[float] = []

        for leg_idx in range(4):
            c = 2 * leg_idx
            if not stance_flags[leg_idx]:
                for k in (0, 1):
                    r_zero = np.zeros(8, dtype=np.float64)
                    r_zero[c + k] = 1.0
                    rows.append(r_zero)
                    l_bounds.append(0.0)
                    u_bounds.append(0.0)
                continue

            # Fx - mu * Fz <= 0  and  Fx + mu * Fz >= 0
            r_cone1 = np.zeros(8, dtype=np.float64)
            r_cone1[c] = 1.0
            r_cone1[c + 1] = -cfg.nominal_mu
            rows.append(r_cone1)
            l_bounds.append(-np.inf)
            u_bounds.append(0.0)

            r_cone2 = np.zeros(8, dtype=np.float64)
            r_cone2[c] = 1.0
            r_cone2[c + 1] = cfg.nominal_mu
            rows.append(r_cone2)
            l_bounds.append(0.0)
            u_bounds.append(np.inf)

            # fz_min <= Fz <= fz_max
            r_fz = np.zeros(8, dtype=np.float64)
            r_fz[c + 1] = 1.0
            rows.append(r_fz)
            l_bounds.append(cfg.fz_min)
            u_bounds.append(cfg.fz_max)

        a_qp = sparse.csc_matrix(np.vstack(rows))
        solver = osqp.OSQP()
        solver.setup(
            P=p_mat,
            q=q_vec,
            A=a_qp,
            l=np.asarray(l_bounds, dtype=np.float64),
            u=np.asarray(u_bounds, dtype=np.float64),
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-4,
        )
        res = solver.solve()
        if res.info.status_val in (1, 2) and res.x is not None:
            return np.asarray(res.x, dtype=np.float64).reshape(4, 2)

        # Fallback equal weight sharing across stance legs
        n_stance = max(1, sum(stance_flags))
        fallback = np.zeros((4, 2), dtype=np.float64)
        for leg_idx, is_stance in enumerate(stance_flags):
            if is_stance:
                fallback[leg_idx, 1] = cfg.mass_kg * cfg.gravity / n_stance
        return fallback

    def compute_control(self, obs: QuadrupedObs) -> MPCOutput:
        """Compute 8-D joint torques from Centroidal QP-MPC + Raibert swing tracking."""
        t0 = time.perf_counter()
        cfg = self._cfg

        stance_flags: list[bool] = []
        swing_phases: list[float] = []
        foot_rel_pos: list[FloatArray] = []
        jacs: list[FloatArray] = []

        for leg_idx in range(4):
            leg_phase = (obs.gait_phase + self._phase_offsets[leg_idx]) % 1.0
            is_stance = leg_phase < cfg.duty_factor
            stance_flags.append(is_stance)
            sw_p = 0.0 if is_stance else (leg_phase - cfg.duty_factor) / (1.0 - cfg.duty_factor)
            swing_phases.append(float(np.clip(sw_p, 0.0, 1.0)))

            hip_q = float(obs.joint_pos[2 * leg_idx])
            knee_q = float(obs.joint_pos[2 * leg_idx + 1])
            foot_rel_pos.append(self.leg_fk(hip_q, knee_q))
            jacs.append(self.leg_jacobian(hip_q, knee_q))

        grfs = self._solve_stance_grf_qp(obs, stance_flags, foot_rel_pos)
        torques = np.zeros(8, dtype=np.float64)

        stance_dur = cfg.duty_factor / 2.4
        vx_curr = float(obs.base_vel[0])
        x_step_half = 0.5 * cfg.target_vx * stance_dur + 0.08 * (vx_curr - cfg.target_vx)
        x_step_half = float(np.clip(x_step_half, -0.11, 0.13))

        for leg_idx in range(4):
            hip_q = float(obs.joint_pos[2 * leg_idx])
            knee_q = float(obs.joint_pos[2 * leg_idx + 1])
            hip_dq = float(obs.joint_vel[2 * leg_idx])
            knee_dq = float(obs.joint_vel[2 * leg_idx + 1])

            if stance_flags[leg_idx]:
                # Body applies -GRF onto ground => tau_stance = -J^T * F_grf_on_body (with mild damping)
                tau_leg = -jacs[leg_idx].T @ grfs[leg_idx] - 0.5 * np.array(
                    [hip_dq, knee_dq], dtype=np.float64
                )
            else:
                s = swing_phases[leg_idx]
                x_des = -x_step_half + (2.0 * x_step_half) * s
                # Cycloid-like lift curve peaking at s=0.5
                z_des = -cfg.target_z + cfg.swing_clearance_z * float(np.sin(np.pi * s))
                h_des, k_des = self._leg_ik(x_des, z_des)
                tau_leg = np.array(
                    [
                        cfg.kp_swing * (h_des - hip_q) - cfg.kd_swing * hip_dq,
                        cfg.kp_swing * (k_des - knee_q) - cfg.kd_swing * knee_dq,
                    ],
                    dtype=np.float64,
                )

            torques[2 * leg_idx : 2 * leg_idx + 2] = np.clip(
                tau_leg, -cfg.max_torque, cfg.max_torque
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MPCOutput(torques=torques, grf_forces=grfs, solve_time_ms=elapsed_ms)
