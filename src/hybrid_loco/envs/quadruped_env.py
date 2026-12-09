"""MuJoCo 8-DOF sagittal quadruped environment with egocentric depth camera & terrain obstacles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import mujoco
import numpy as np

from hybrid_loco.types import Float32Array, FloatArray, QuadrupedObs, UInt8Array

Regime = Literal["flat", "terrain", "hard_ood"]

_NUM_OBSTACLES = 12

_MJCF_TEMPLATE = """
<mujoco model="sagittal_quadruped">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="320" offheight="240"/>
    <map znear="0.08" zfar="3.5"/>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.28 0.28 0.28"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.82 0.85"
             rgb2="0.68 0.70 0.74" width="256" height="256"/>
    <material name="floor_mat" texture="grid" texrepeat="24 6" specular="0.1" shininess="0.2"/>
    <material name="body_mat" rgba="0.18 0.26 0.38 1"/>
    <material name="thigh_mat" rgba="0.88 0.44 0.16 1"/>
    <material name="calf_mat" rgba="0.24 0.34 0.46 1"/>
    <material name="foot_mat" rgba="0.12 0.12 0.14 1"/>
    <material name="block_mat" rgba="0.72 0.28 0.22 1"/>
    <material name="ice_mat" rgba="0.55 0.82 0.95 1"/>
  </asset>

  <worldbody>
    <light name="sun" pos="2.0 -3.0 4.0" dir="-0.2 0.4 -1.0" diffuse="0.85 0.85 0.85" castshadow="true"/>
    <camera name="side_cam" pos="1.5 -1.85 0.72" xyaxes="1 0 0 0 0.3 0.95" fovy="45"/>

    <!-- Ground plane -->
    <geom name="ground" type="plane" pos="4 0 0" size="12 3 0.1" material="floor_mat"
          friction="0.85 0.01 0.001" condim="3"/>

    <!-- Procedural Terrain Mocap Step-Blocks -->
    {OBSTACLE_BODIES}

    <!-- Sagittal Quadruped (origin at 0 0 0 so slide joints equal world x, z) -->
    <body name="trunk" pos="0 0 0">
      <joint name="root_x" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="root_z" type="slide" axis="0 0 1" damping="0.0"/>
      <joint name="root_pitch" type="hinge" axis="0 1 0" damping="0.0"/>
      <geom name="trunk_geom" type="box" size="0.22 0.08 0.045" material="body_mat" mass="6.0"/>
      <geom name="head_sensor" type="box" size="0.025 0.03 0.02" pos="0.21 0 0.04" rgba="0.1 0.8 0.7 1" mass="0.1"/>
      <camera name="head_depth_cam" pos="0.245 0 0.05" xyaxes="0 -1 0 0.48 0 0.88" fovy="65"/>
      <camera name="track_cam" mode="trackcom" pos="0.4 -1.65 0.45" xyaxes="1 0 0 0 0.25 0.97" fovy="45"/>

      <!-- Front-Left Leg -->
      <body name="fl_thigh" pos="0.18 0.095 0">
        <joint name="fl_hip" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.2"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.020" material="thigh_mat" mass="0.45"/>
        <body name="fl_calf" pos="0 0 -0.18">
          <joint name="fl_knee" type="hinge" axis="0 1 0" range="-2.5 -0.25" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.016" material="calf_mat" mass="0.30"/>
          <geom name="fl_foot" type="sphere" pos="0 0 -0.18" size="0.022" material="foot_mat"
                mass="0.08" friction="0.9 0.01 0.001"/>
          <site name="fl_foot_site" pos="0 0 -0.18" size="0.01" rgba="0 1 0 0"/>
        </body>
      </body>

      <!-- Front-Right Leg -->
      <body name="fr_thigh" pos="0.18 -0.095 0">
        <joint name="fr_hip" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.2"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.020" material="thigh_mat" mass="0.45"/>
        <body name="fr_calf" pos="0 0 -0.18">
          <joint name="fr_knee" type="hinge" axis="0 1 0" range="-2.5 -0.25" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.016" material="calf_mat" mass="0.30"/>
          <geom name="fr_foot" type="sphere" pos="0 0 -0.18" size="0.022" material="foot_mat"
                mass="0.08" friction="0.9 0.01 0.001"/>
          <site name="fr_foot_site" pos="0 0 -0.18" size="0.01" rgba="0 1 0 0"/>
        </body>
      </body>

      <!-- Rear-Left Leg -->
      <body name="rl_thigh" pos="-0.18 0.095 0">
        <joint name="rl_hip" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.2"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.020" material="thigh_mat" mass="0.45"/>
        <body name="rl_calf" pos="0 0 -0.18">
          <joint name="rl_knee" type="hinge" axis="0 1 0" range="-2.5 -0.25" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.016" material="calf_mat" mass="0.30"/>
          <geom name="rl_foot" type="sphere" pos="0 0 -0.18" size="0.022" material="foot_mat"
                mass="0.08" friction="0.9 0.01 0.001"/>
          <site name="rl_foot_site" pos="0 0 -0.18" size="0.01" rgba="0 1 0 0"/>
        </body>
      </body>

      <!-- Rear-Right Leg -->
      <body name="rr_thigh" pos="-0.18 -0.095 0">
        <joint name="rr_hip" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.2"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.020" material="thigh_mat" mass="0.45"/>
        <body name="rr_calf" pos="0 0 -0.18">
          <joint name="rr_knee" type="hinge" axis="0 1 0" range="-2.5 -0.25" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.18" size="0.016" material="calf_mat" mass="0.30"/>
          <geom name="rr_foot" type="sphere" pos="0 0 -0.18" size="0.022" material="foot_mat"
                mass="0.08" friction="0.9 0.01 0.001"/>
          <site name="rr_foot_site" pos="0 0 -0.18" size="0.01" rgba="0 1 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="m_fl_hip"  joint="fl_hip"  gear="1" ctrlrange="-30 30"/>
    <motor name="m_fl_knee" joint="fl_knee" gear="1" ctrlrange="-30 30"/>
    <motor name="m_fr_hip"  joint="fr_hip"  gear="1" ctrlrange="-30 30"/>
    <motor name="m_fr_knee" joint="fr_knee" gear="1" ctrlrange="-30 30"/>
    <motor name="m_rl_hip"  joint="rl_hip"  gear="1" ctrlrange="-30 30"/>
    <motor name="m_rl_knee" joint="rl_knee" gear="1" ctrlrange="-30 30"/>
    <motor name="m_rr_hip"  joint="rr_hip"  gear="1" ctrlrange="-30 30"/>
    <motor name="m_rr_knee" joint="rr_knee" gear="1" ctrlrange="-30 30"/>
  </actuator>
</mujoco>
"""


def _build_mjcf() -> str:
    blocks = []
    for idx in range(_NUM_OBSTACLES):
        blocks.append(
            f'<body name="obs_{idx}" mocap="true" pos="0 0 -1.0">'
            f'<geom name="obs_geom_{idx}" type="box" size="0.10 0.25 0.03" '
            f'material="block_mat" friction="0.85 0.01 0.001" condim="3"/>'
            f"</body>"
        )
    return _MJCF_TEMPLATE.replace("{OBSTACLE_BODIES}", "\n    ".join(blocks))


@dataclass(frozen=True)
class QuadrupedEnvConfig:
    """Configuration for ``QuadrupedTerrainEnv``."""

    regime: Regime = "flat"
    control_dt: float = 0.01  # 100 Hz control loop (5 substeps at 0.002 s)
    max_steps: int = 400
    depth_height: int = 48
    depth_width: int = 64
    render_depth: bool = True
    render_side_rgb: bool = False
    gait_freq_hz: float = 2.4
    max_torque: float = 28.0
    max_depth_m: float = 2.5
    seed: int = 0


class QuadrupedTerrainEnv:
    """8-DOF sagittal quadruped environment with egocentric depth & terrain/friction shifts."""

    leg_joint_names: tuple[str, ...] = (
        "fl_hip",
        "fl_knee",
        "fr_hip",
        "fr_knee",
        "rl_hip",
        "rl_knee",
        "rr_hip",
        "rr_knee",
    )
    foot_geom_names: tuple[str, ...] = ("fl_foot", "fr_foot", "rl_foot", "rr_foot")

    def __init__(self, config: QuadrupedEnvConfig | None = None) -> None:
        self._cfg = config or QuadrupedEnvConfig()
        self._model = mujoco.MjModel.from_xml_string(_build_mjcf())
        self._data = mujoco.MjData(self._model)
        self._rng = np.random.default_rng(self._cfg.seed)

        self._substeps = max(1, round(self._cfg.control_dt / self._model.opt.timestep))
        self._step_count = 0
        self._gait_phase = 0.0

        # Cache MuJoCo IDs
        self._trunk_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self._default_trunk_mass = float(self._model.body_mass[self._trunk_body_id])
        self._ground_geom_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, "ground")

        self._root_x_qpos = int(
            self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "root_x")]
        )
        self._root_z_qpos = int(
            self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "root_z")]
        )
        self._root_p_qpos = int(
            self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "root_pitch")]
        )
        self._root_x_dof = int(
            self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "root_x")]
        )
        self._root_z_dof = int(
            self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "root_z")]
        )
        self._root_p_dof = int(
            self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "root_pitch")]
        )

        self._leg_qpos_idx = np.asarray(
            [
                int(self._model.jnt_qposadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                for n in self.leg_joint_names
            ],
            dtype=np.int64,
        )
        self._leg_dof_idx = np.asarray(
            [
                int(self._model.jnt_dofadr[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                for n in self.leg_joint_names
            ],
            dtype=np.int64,
        )
        self._foot_geom_ids = {
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, name): idx
            for idx, name in enumerate(self.foot_geom_names)
        }
        self._obs_mocap_ids = [
            int(self._model.body_mocapid[mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}")])
            for i in range(_NUM_OBSTACLES)
        ]
        self._obs_geom_ids = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_geom_{i}")
            for i in range(_NUM_OBSTACLES)
        ]

        self._depth_renderer: mujoco.Renderer | None = None
        if self._cfg.render_depth:
            self._depth_renderer = mujoco.Renderer(
                self._model,
                height=self._cfg.depth_height,
                width=self._cfg.depth_width,
            )
            self._depth_renderer.enable_depth_rendering()

        self._rgb_renderer: mujoco.Renderer | None = None
        if self._cfg.render_side_rgb:
            self._rgb_renderer = mujoco.Renderer(self._model, height=240, width=320)

    @property
    def config(self) -> QuadrupedEnvConfig:
        """Return immutable environment config."""
        return self._cfg

    @property
    def model(self) -> mujoco.MjModel:
        """Expose underlying MuJoCo model."""
        return self._model

    def _configure_regime(self) -> None:
        if self._cfg.regime == "flat":
            self._model.body_mass[self._trunk_body_id] = self._default_trunk_mass
            self._model.geom_friction[self._ground_geom_id, 0] = 0.85
            for m_id in self._obs_mocap_ids:
                self._data.mocap_pos[m_id] = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            return

        # Terrain & Hard-OOD regimes: procedural steps/bumps + optional friction/payload shifts
        x_cursor = 0.55
        for idx, m_id in enumerate(self._obs_mocap_ids):
            gap = float(self._rng.uniform(0.38, 0.70))
            x_cursor += gap
            half_h = float(
                self._rng.uniform(0.020, 0.040)
                if self._cfg.regime == "terrain"
                else self._rng.uniform(0.026, 0.048)
            )
            half_len = float(self._rng.uniform(0.07, 0.14))
            self._model.geom_size[self._obs_geom_ids[idx]] = np.array([half_len, 0.25, half_h])
            self._data.mocap_pos[m_id] = np.array([x_cursor, 0.0, half_h], dtype=np.float64)
            if self._cfg.regime == "hard_ood":
                self._model.geom_friction[self._obs_geom_ids[idx], 0] = float(
                    self._rng.uniform(0.20, 0.55)
                )
            else:
                self._model.geom_friction[self._obs_geom_ids[idx], 0] = 0.80

        if self._cfg.regime == "hard_ood":
            payload = float(self._rng.uniform(1.0, 3.0))
            self._model.body_mass[self._trunk_body_id] = self._default_trunk_mass + payload
            self._model.geom_friction[self._ground_geom_id, 0] = float(
                self._rng.uniform(0.22, 0.45)
            )
        else:
            self._model.body_mass[self._trunk_body_id] = self._default_trunk_mass
            self._model.geom_friction[self._ground_geom_id, 0] = 0.85

    def reset(self, seed: int | None = None) -> QuadrupedObs:
        """Reset quadruped to crouched ready stance and regenerate terrain for the episode."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self._model, self._data)
        self._step_count = 0
        self._gait_phase = 0.0

        # Crouched pose: hip=+0.58, knee=-1.16 -> foot at z_rel = -0.301 m
        # Set root_z = 0.323 (0.301 + 0.022 foot radius) so feet rest gently on z=0
        self._data.qpos[self._root_x_qpos] = 0.0
        self._data.qpos[self._root_z_qpos] = 0.323
        self._data.qpos[self._root_p_qpos] = 0.0
        q_crouch = np.array([0.58, -1.16, 0.58, -1.16, 0.58, -1.16, 0.58, -1.16], dtype=np.float64)
        self._data.qpos[self._leg_qpos_idx] = q_crouch

        self._configure_regime()
        mujoco.mj_forward(self._model, self._data)
        return self._get_observation()

    def _compute_foot_contacts(self) -> FloatArray:
        contacts = np.zeros(4, dtype=np.float64)
        for c_idx in range(self._data.ncon):
            con = self._data.contact[c_idx]
            if con.geom1 in self._foot_geom_ids:
                contacts[self._foot_geom_ids[con.geom1]] = 1.0
            if con.geom2 in self._foot_geom_ids:
                contacts[self._foot_geom_ids[con.geom2]] = 1.0
        return contacts

    def _render_depth_map(self) -> Float32Array | None:
        if self._depth_renderer is None:
            return None
        self._depth_renderer.update_scene(self._data, camera="head_depth_cam")
        depth = np.asarray(self._depth_renderer.render(), dtype=np.float32)
        normed = np.clip(depth / np.float32(self._cfg.max_depth_m), 0.0, 1.0).astype(np.float32)
        return normed[None, :, :].copy()

    def _render_side_rgb(self) -> UInt8Array | None:
        if self._rgb_renderer is None:
            return None
        self._rgb_renderer.update_scene(self._data, camera="track_cam")
        return np.asarray(self._rgb_renderer.render(), dtype=np.uint8).copy()

    def _get_observation(self) -> QuadrupedObs:
        base_pos = np.array(
            [
                float(self._data.qpos[self._root_x_qpos]),
                0.0,
                float(self._data.qpos[self._root_z_qpos]),
            ],
            dtype=np.float64,
        )
        base_vel = np.array(
            [
                float(self._data.qvel[self._root_x_dof]),
                0.0,
                float(self._data.qvel[self._root_z_dof]),
            ],
            dtype=np.float64,
        )
        return QuadrupedObs(
            base_pos=base_pos,
            base_vel=base_vel,
            base_pitch=float(self._data.qpos[self._root_p_qpos]),
            base_pitch_rate=float(self._data.qvel[self._root_p_dof]),
            joint_pos=np.asarray(self._data.qpos[self._leg_qpos_idx], dtype=np.float64).copy(),
            joint_vel=np.asarray(self._data.qvel[self._leg_dof_idx], dtype=np.float64).copy(),
            foot_contacts=self._compute_foot_contacts(),
            gait_phase=self._gait_phase,
            depth_map=self._render_depth_map(),
            side_rgb=self._render_side_rgb(),
        )

    def step(
        self,
        torques: FloatArray,
    ) -> tuple[QuadrupedObs, float, bool, bool, dict[str, Any]]:
        """Advance physics by ``control_dt`` under 8-D joint torque command."""
        tau = np.asarray(torques, dtype=np.float64)
        if tau.shape != (8,):
            raise ValueError(f"Expected torques of shape (8,), got {tau.shape}.")

        tau_clipped = np.clip(tau, -self._cfg.max_torque, self._cfg.max_torque)
        self._data.ctrl[:] = tau_clipped

        x_prev = float(self._data.qpos[self._root_x_qpos])
        for _ in range(self._substeps):
            mujoco.mj_step(self._model, self._data)

        self._step_count += 1
        self._gait_phase = (
            self._gait_phase + self._cfg.gait_freq_hz * self._cfg.control_dt
        ) % 1.0

        obs = self._get_observation()
        fallen = obs.base_pos[2] < 0.14 or abs(obs.base_pitch) > 1.05
        truncated = self._step_count >= self._cfg.max_steps

        dx = float(obs.base_pos[0] - x_prev)
        vx = float(obs.base_vel[0])
        power_w = float(np.sum(np.abs(tau_clipped * obs.joint_vel)))
        vel_track = float(np.exp(-((vx - 0.75) ** 2) / 0.25))
        alive_bonus = 0.5 if not fallen else 0.0
        reward = (
            alive_bonus
            + 1.5 * vel_track
            + 15.0 * dx
            - 0.25 * abs(obs.base_pitch)
            - 0.0002 * power_w
            - (5.0 if fallen else 0.0)
        )
        info: dict[str, Any] = {
            "x_pos": float(obs.base_pos[0]),
            "vx": float(obs.base_vel[0]),
            "z_pos": float(obs.base_pos[2]),
            "pitch": float(obs.base_pitch),
            "power_w": power_w,
            "fallen": fallen,
            "step": self._step_count,
        }
        return obs, float(reward), bool(fallen), bool(truncated), info

    def close(self) -> None:
        """Release offscreen MuJoCo renderers."""
        if self._depth_renderer is not None:
            self._depth_renderer.close()
            self._depth_renderer = None
        if self._rgb_renderer is not None:
            self._rgb_renderer.close()
            self._rgb_renderer = None
