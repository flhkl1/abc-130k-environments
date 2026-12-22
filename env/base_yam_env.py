"""Shared MuJoCo Gymnasium base class for ABC-130K bimanual i2rt YAM tasks.

Provides:
- `CALIBRATED_YAM_CONFIG`: Gate-1 system-identified 30.00 Hz YAM dynamics parameters.
- `BaseYAMEnv`: exact 14D ABC-130K state/action interface, pure FK helper,
  Bucket 1 motor/delay domain randomization, `mj_setConst` inertial-constant
  synchronization, gripper contact detection, and clean subclass hooks for
  task observations, Bucket 2 object randomization, geometric evaluators,
  rewards, and predicate self-tests.
"""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from env.abc_bottles_env import (
    GRIPPER_ACTUATOR_NAMES,
    GRIPPER_MAX_OPEN,
    LEFT_ARM_ACTUATOR_NAMES,
    LEFT_ARM_JOINT_NAMES,
    LEFT_FINGER_JOINT_NAMES,
    RIGHT_ARM_ACTUATOR_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    RIGHT_FINGER_JOINT_NAMES,
    TABLE_SURFACE_Z,
    SimPhysicsConfig,
)

# Gate-1 calibrated controller & timing parameter vector theta* (exact 30.00 Hz).
CALIBRATED_YAM_CONFIG: SimPhysicsConfig = SimPhysicsConfig(
    physics_dt=1.0 / 600.0,
    control_decimation=20,
    arm_kp=(44.38402236979905,) * 3 + (8.219888244428635,) * 3,
    arm_kv=(2.8341968478435255,) * 3 + (1.1682389374247015,) * 3,
    arm_gravcomp=0.9443376493945956,
    action_delay_steps=0.17744787337190066,
    action_lpf_alpha=0.6654644052524523,
)


def make_calibrated_config(*, randomize: bool = False, **overrides: Any) -> SimPhysicsConfig:
    """Return a fresh copy of `CALIBRATED_YAM_CONFIG` with optional overrides."""
    return dataclasses.replace(CALIBRATED_YAM_CONFIG, randomize=randomize, **overrides)


class BaseYAMEnv(gym.Env, ABC):
    """Abstract base Gymnasium environment for bimanual i2rt YAM tabletop tasks.

    Exact 14D state and action layout (matching ABC-130K `states_actions.bin`):
        [left_j1..6, left_grip, right_j1..6, right_grip]
    where arm joints are in radians and grippers are normalized in [0, 1]
    (0 = closed, 1 = fully open at `GRIPPER_MAX_OPEN = 0.0475` m per finger).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        xml_path: str | Path,
        config: SimPhysicsConfig | None = None,
        reward_mode: Literal["dense", "sparse"] = "dense",
        max_episode_steps: int | None = None,
        render_mode: str | None = None,
        render_camera: str = "top",
        render_width: int = 224,
        render_height: int = 224,
    ) -> None:
        super().__init__()
        if reward_mode not in ("dense", "sparse"):
            raise ValueError(f"reward_mode must be 'dense' or 'sparse', got {reward_mode!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}")

        self.config: SimPhysicsConfig = (
            dataclasses.replace(config) if config is not None else make_calibrated_config()
        )
        self.xml_path: Path = Path(xml_path)
        self.reward_mode: Literal["dense", "sparse"] = reward_mode
        self.max_episode_steps: int | None = max_episode_steps
        self.render_mode: str | None = render_mode
        self.render_camera: str = render_camera
        self.render_width: int = render_width
        self.render_height: int = render_height

        self.model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self._fk_data: mujoco.MjData = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None

        self._home_key_id: int = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if self._home_key_id < 0:
            raise RuntimeError(f"XML model {self.xml_path} is missing required 'home' keyframe")

        # Resolve bimanual YAM joints, actuators, sites, and body subtrees
        self._left_arm_jnt_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in LEFT_ARM_JOINT_NAMES],
            dtype=np.int32,
        )
        self._right_arm_jnt_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in RIGHT_ARM_JOINT_NAMES],
            dtype=np.int32,
        )
        self._left_finger_jnt_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in LEFT_FINGER_JOINT_NAMES],
            dtype=np.int32,
        )
        self._right_finger_jnt_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in RIGHT_FINGER_JOINT_NAMES],
            dtype=np.int32,
        )

        self._left_arm_qpos_adr = self.model.jnt_qposadr[self._left_arm_jnt_ids]
        self._right_arm_qpos_adr = self.model.jnt_qposadr[self._right_arm_jnt_ids]
        self._left_finger_qpos_adr = self.model.jnt_qposadr[self._left_finger_jnt_ids]
        self._right_finger_qpos_adr = self.model.jnt_qposadr[self._right_finger_jnt_ids]

        self._left_arm_dof_adr = self.model.jnt_dofadr[self._left_arm_jnt_ids]
        self._right_arm_dof_adr = self.model.jnt_dofadr[self._right_arm_jnt_ids]
        self._left_finger_dof_adr = self.model.jnt_dofadr[self._left_finger_jnt_ids]
        self._right_finger_dof_adr = self.model.jnt_dofadr[self._right_finger_jnt_ids]

        self._left_arm_act_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in LEFT_ARM_ACTUATOR_NAMES],
            dtype=np.int32,
        )
        self._right_arm_act_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in RIGHT_ARM_ACTUATOR_NAMES],
            dtype=np.int32,
        )
        self._gripper_act_ids = np.array(
            [self._require_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in GRIPPER_ACTUATOR_NAMES],
            dtype=np.int32,
        )

        self._left_grasp_site_id = self._require_id(mujoco.mjtObj.mjOBJ_SITE, "left_grasp_site")
        self._right_grasp_site_id = self._require_id(mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site")

        self._arm_body_ids: list[int] = self._collect_subtree_bodies(["left_arm", "right_arm"])
        self._left_lf_body_ids: set[int] = set(
            self._collect_subtree_bodies(["left_link_left_finger"])
        )
        self._left_rf_body_ids: set[int] = set(
            self._collect_subtree_bodies(["left_link_right_finger"])
        )
        self._right_lf_body_ids: set[int] = set(
            self._collect_subtree_bodies(["right_link_left_finger"])
        )
        self._right_rf_body_ids: set[int] = set(
            self._collect_subtree_bodies(["right_link_right_finger"])
        )

        # Reset to home keyframe once so subclass geometry inspection sees home pose
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)
        mujoco.mj_forward(self.model, self.data)

        # Subclass hook: resolve task-specific body/joint/site/geom handles
        self._setup_task_handles()

        # Apply physics config and snapshot baseline model parameters for DR reset
        self._xml_body_gravcomp = self.model.body_gravcomp.copy()
        self._apply_physics_config(self.config)
        self._snapshot_configured_model_params()

        # Define Gymnasium action & observation spaces
        action_low = np.concatenate(
            [
                self.model.jnt_range[self._left_arm_jnt_ids, 0],
                np.array([0.0]),
                self.model.jnt_range[self._right_arm_jnt_ids, 0],
                np.array([0.0]),
            ]
        ).astype(np.float64)
        action_high = np.concatenate(
            [
                self.model.jnt_range[self._left_arm_jnt_ids, 1],
                np.array([1.0]),
                self.model.jnt_range[self._right_arm_jnt_ids, 1],
                np.array([1.0]),
            ]
        ).astype(np.float64)
        self.action_space = spaces.Box(low=action_low, high=action_high, dtype=np.float64)

        obs_spaces: dict[str, spaces.Space] = {
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float64),
            "qvel": spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float64),
            "tcp_left_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
            "tcp_right_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
        }
        obs_spaces.update(self._get_task_obs_space())
        self.observation_space = spaces.Dict(obs_spaces)

        # Runtime state
        self._effective_delay_steps: float = float(self.config.action_delay_steps)
        self._action_buffer: deque[np.ndarray] = deque(maxlen=2)
        self._lpf_state: np.ndarray = np.zeros(14, dtype=np.float64)
        self._step_count: int = 0
        self._last_randomization: dict[str, Any] = {}

        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)
        mujoco.mj_forward(self.model, self.data)
        self._init_control_buffers(self.get_arm_state(), self._effective_delay_steps)

    # ------------------------------------------------------------------
    # Model inspection & physics setup helpers
    # ------------------------------------------------------------------

    def _require_id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        obj_id = mujoco.mj_name2id(self.model, obj_type, name)
        if obj_id < 0:
            raise RuntimeError(
                f"Required MuJoCo object not found in {self.xml_path.name}: {name!r} ({obj_type})"
            )
        return int(obj_id)

    def _collect_subtree_bodies(self, root_names: list[str]) -> list[int]:
        roots = {self._require_id(mujoco.mjtObj.mjOBJ_BODY, n) for n in root_names}
        members: set[int] = set(roots)
        for body_id in range(self.model.nbody):
            cur = body_id
            while cur > 0:
                if cur in roots:
                    members.add(body_id)
                    break
                cur = int(self.model.body_parentid[cur])
        return sorted(members)

    def _collect_body_geom_ids(self, body_ids: set[int] | list[int]) -> np.ndarray:
        bid_set = set(body_ids)
        return np.array(
            [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in bid_set],
            dtype=np.int32,
        )

    def _apply_physics_config(self, cfg: SimPhysicsConfig) -> None:
        self.model.opt.timestep = float(cfg.physics_dt)

        if cfg.arm_kp is not None:
            for j in range(6):
                kp = float(cfg.arm_kp[j])
                for act_id in (self._left_arm_act_ids[j], self._right_arm_act_ids[j]):
                    self.model.actuator_gainprm[act_id, 0] = kp
                    self.model.actuator_biasprm[act_id, 1] = -kp

        if cfg.arm_kv is not None:
            for j in range(6):
                kv = float(cfg.arm_kv[j])
                for act_id in (self._left_arm_act_ids[j], self._right_arm_act_ids[j]):
                    self.model.actuator_biasprm[act_id, 2] = -kv

        if cfg.gripper_kp is not None:
            gkp = float(cfg.gripper_kp)
            for act_id in self._gripper_act_ids:
                self.model.actuator_gainprm[act_id, 0] = gkp
                self.model.actuator_biasprm[act_id, 1] = -gkp

        if cfg.gripper_kv is not None:
            gkv = float(cfg.gripper_kv)
            for act_id in self._gripper_act_ids:
                self.model.actuator_biasprm[act_id, 2] = -gkv

        if cfg.arm_frictionloss is not None:
            for j in range(6):
                fl = float(cfg.arm_frictionloss[j])
                self.model.dof_frictionloss[self._left_arm_dof_adr[j]] = fl
                self.model.dof_frictionloss[self._right_arm_dof_adr[j]] = fl

        if cfg.arm_damping is not None:
            for j in range(6):
                damp = float(cfg.arm_damping[j])
                self.model.dof_damping[self._left_arm_dof_adr[j]] = damp
                self.model.dof_damping[self._right_arm_dof_adr[j]] = damp

        gravcomp_scale = float(cfg.arm_gravcomp)
        for bid in self._arm_body_ids:
            self.model.body_gravcomp[bid] = self._xml_body_gravcomp[bid] * gravcomp_scale

    def _snapshot_configured_model_params(self) -> None:
        self._base_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._base_actuator_biasprm = self.model.actuator_biasprm.copy()
        self._base_body_mass = self.model.body_mass.copy()
        self._base_body_inertia = self.model.body_inertia.copy()
        self._base_geom_friction = self.model.geom_friction.copy()

    def _restore_configured_model_params(self) -> None:
        self.model.actuator_gainprm[:] = self._base_actuator_gainprm
        self.model.actuator_biasprm[:] = self._base_actuator_biasprm
        self.model.body_mass[:] = self._base_body_mass
        self.model.body_inertia[:] = self._base_body_inertia
        self.model.geom_friction[:] = self._base_geom_friction
        mujoco.mj_setConst(self.model, self._fk_data)

    # ------------------------------------------------------------------
    # Action / state / quaternion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _grip_norm_to_meters(grip_norm: float) -> float:
        return float(np.clip(grip_norm, 0.0, 1.0) * GRIPPER_MAX_OPEN)

    @staticmethod
    def _grip_meters_to_norm(grip_m: float) -> float:
        return float(np.clip(grip_m / GRIPPER_MAX_OPEN, 0.0, 1.0))

    @classmethod
    def _action_to_ctrl(cls, action_14d: np.ndarray) -> np.ndarray:
        ctrl = np.empty(14, dtype=np.float64)
        ctrl[0:6] = action_14d[0:6]
        ctrl[6] = cls._grip_norm_to_meters(action_14d[6])
        ctrl[7:13] = action_14d[7:13]
        ctrl[13] = cls._grip_norm_to_meters(action_14d[13])
        return ctrl

    @staticmethod
    def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Hamilton product of two (w, x, y, z) quaternions."""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _yaw_quat(yaw_rad: float) -> np.ndarray:
        return np.array(
            [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64
        )

    def _apply_world_yaw_to_freejoint(self, qpos_adr: int, yaw_rad: float) -> None:
        base_quat = self.data.qpos[qpos_adr + 3 : qpos_adr + 7].copy()
        norm = float(np.linalg.norm(base_quat))
        base_quat = base_quat / max(norm, 1e-12)
        new_quat = self._quat_mul(self._yaw_quat(yaw_rad), base_quat)
        new_quat /= max(float(np.linalg.norm(new_quat)), 1e-12)
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = new_quat

    def _set_arm_qpos(self, data: mujoco.MjData, state_14d: np.ndarray) -> None:
        q = np.asarray(state_14d, dtype=np.float64)
        if q.shape != (14,):
            raise ValueError(f"Expected 14D arm state, got shape {q.shape}")
        data.qpos[self._left_arm_qpos_adr] = q[0:6]
        left_g_m = self._grip_norm_to_meters(q[6])
        data.qpos[self._left_finger_qpos_adr[0]] = left_g_m
        data.qpos[self._left_finger_qpos_adr[1]] = -left_g_m

        data.qpos[self._right_arm_qpos_adr] = q[7:13]
        right_g_m = self._grip_norm_to_meters(q[13])
        data.qpos[self._right_finger_qpos_adr[0]] = right_g_m
        data.qpos[self._right_finger_qpos_adr[1]] = -right_g_m

    def _init_control_buffers(self, init_state_14d: np.ndarray, delay_steps: float) -> None:
        init_cmd = np.asarray(init_state_14d, dtype=np.float64).copy()
        init_cmd[6] = np.clip(init_cmd[6], 0.0, 1.0)
        init_cmd[13] = np.clip(init_cmd[13], 0.0, 1.0)
        d_ceil = int(math.ceil(max(0.0, delay_steps)))
        buf_len = max(d_ceil + 1, 2)
        self._action_buffer = deque([init_cmd.copy() for _ in range(buf_len)], maxlen=buf_len)
        self._lpf_state = init_cmd.copy()

    def _apply_delay_and_lpf(self, action_14d: np.ndarray) -> np.ndarray:
        cmd = np.asarray(action_14d, dtype=np.float64).copy()
        if cmd.shape != (14,):
            raise ValueError(f"Expected 14D action, got shape {cmd.shape}")
        cmd[6] = np.clip(cmd[6], 0.0, 1.0)
        cmd[13] = np.clip(cmd[13], 0.0, 1.0)

        self._action_buffer.append(cmd)
        d = self._effective_delay_steps
        if d <= 0.0:
            delayed = self._action_buffer[-1]
        else:
            d_floor = int(math.floor(d))
            frac = d - d_floor
            d_ceil = d_floor + (1 if frac > 0.0 else 0)
            if frac == 0.0:
                delayed = self._action_buffer[-1 - d_floor]
            else:
                delayed = (1.0 - frac) * self._action_buffer[-1 - d_floor] + (
                    frac * self._action_buffer[-1 - d_ceil]
                )

        alpha = float(self.config.action_lpf_alpha)
        if alpha >= 1.0:
            filtered = delayed.copy()
        else:
            filtered = alpha * delayed + (1.0 - alpha) * self._lpf_state
        self._lpf_state = filtered.copy()
        return filtered

    # ------------------------------------------------------------------
    # Domain randomization (Bucket 1 motor + Bucket 2 task hook)
    # ------------------------------------------------------------------

    def _scale_bodies_mass_and_friction(
        self,
        rng: np.random.Generator,
        body_ids_by_name: dict[str, int],
        geom_ids: np.ndarray,
        *,
        mass_range: tuple[float, float] = (0.7, 1.3),
        friction_range: tuple[float, float] = (0.7, 1.3),
    ) -> dict[str, Any]:
        mass_scales: dict[str, float] = {}
        for name, bid in body_ids_by_name.items():
            ms = float(rng.uniform(mass_range[0], mass_range[1]))
            self.model.body_mass[bid] = self._base_body_mass[bid] * ms
            self.model.body_inertia[bid] = self._base_body_inertia[bid] * ms
            mass_scales[name] = ms

        fric_scale = float(rng.uniform(friction_range[0], friction_range[1]))
        for gid in geom_ids:
            self.model.geom_friction[gid, 0] = self._base_geom_friction[gid, 0] * fric_scale

        mujoco.mj_setConst(self.model, self._fk_data)
        return {"mass_scales": mass_scales, "friction_scale": fric_scale}

    def _apply_motor_randomization(self, rng: np.random.Generator) -> dict[str, Any]:
        """Bucket 1 motor & latency DR calibrated around theta*."""
        kp_scales = rng.uniform(0.85, 1.15, size=self.model.nu)
        kv_scales = rng.uniform(0.85, 1.15, size=self.model.nu)
        for act_id in range(self.model.nu):
            kp = self._base_actuator_gainprm[act_id, 0] * kp_scales[act_id]
            kv = -self._base_actuator_biasprm[act_id, 2] * kv_scales[act_id]
            self.model.actuator_gainprm[act_id, 0] = kp
            self.model.actuator_biasprm[act_id, 1] = -kp
            self.model.actuator_biasprm[act_id, 2] = -kv

        base_delay = float(self.config.action_delay_steps)
        if base_delay <= 0.0:
            self._effective_delay_steps = float(rng.uniform(0.0, 1.0))
        else:
            self._effective_delay_steps = float(max(0.0, base_delay + rng.uniform(-0.5, 0.5)))

        return {
            "kp_scales": kp_scales.tolist(),
            "kv_scales": kv_scales.tolist(),
            "effective_delay_steps": self._effective_delay_steps,
        }

    def _apply_randomization(self) -> dict[str, Any]:
        rng = self.np_random
        record: dict[str, Any] = {}
        record.update(self._apply_motor_randomization(rng))
        task_dr = self._apply_task_randomization(rng)
        if task_dr:
            record["task"] = task_dr
        # Always resync derived inertial constants after any mass/inertia DR
        mujoco.mj_setConst(self.model, self._fk_data)
        return record

    # ------------------------------------------------------------------
    # Public kinematics, state, and contact API
    # ------------------------------------------------------------------

    def get_arm_state(self) -> np.ndarray:
        """Return exact 14D ABC-130K joint & normalized gripper state."""
        state = np.empty(14, dtype=np.float64)
        state[0:6] = self.data.qpos[self._left_arm_qpos_adr]
        state[6] = self._grip_meters_to_norm(self.data.qpos[self._left_finger_qpos_adr[0]])
        state[7:13] = self.data.qpos[self._right_arm_qpos_adr]
        state[13] = self._grip_meters_to_norm(self.data.qpos[self._right_finger_qpos_adr[0]])
        return state

    def get_arm_qvel(self) -> np.ndarray:
        """Return 14D joint & normalized gripper velocities."""
        vel = np.empty(14, dtype=np.float64)
        vel[0:6] = self.data.qvel[self._left_arm_dof_adr]
        vel[6] = self.data.qvel[self._left_finger_dof_adr[0]] / GRIPPER_MAX_OPEN
        vel[7:13] = self.data.qvel[self._right_arm_dof_adr]
        vel[13] = self.data.qvel[self._right_finger_dof_adr[0]] / GRIPPER_MAX_OPEN
        return vel

    def get_tcp_poses(self) -> dict[str, np.ndarray]:
        """Return current world poses of left_grasp_site and right_grasp_site."""
        return {
            "left_pos": self.data.site_xpos[self._left_grasp_site_id].copy(),
            "left_mat": self.data.site_xmat[self._left_grasp_site_id].reshape(3, 3).copy(),
            "right_pos": self.data.site_xpos[self._right_grasp_site_id].copy(),
            "right_mat": self.data.site_xmat[self._right_grasp_site_id].reshape(3, 3).copy(),
        }

    def compute_fk_tcp(self, q_14d: np.ndarray) -> dict[str, np.ndarray]:
        """Pure forward kinematics using a scratch MjData (does not mutate env.data)."""
        mujoco.mj_resetData(self.model, self._fk_data)
        self._set_arm_qpos(self._fk_data, q_14d)
        mujoco.mj_kinematics(self.model, self._fk_data)
        return {
            "left_pos": self._fk_data.site_xpos[self._left_grasp_site_id].copy(),
            "left_mat": self._fk_data.site_xmat[self._left_grasp_site_id].reshape(3, 3).copy(),
            "right_pos": self._fk_data.site_xpos[self._right_grasp_site_id].copy(),
            "right_mat": self._fk_data.site_xmat[self._right_grasp_site_id].reshape(3, 3).copy(),
        }

    def get_gripper_object_contacts(self, body_id_to_name: dict[int, str]) -> dict[str, Any]:
        """Detect active contacts between left/right gripper fingers and target bodies."""
        left_lf: set[str] = set()
        left_rf: set[str] = set()
        right_lf: set[str] = set()
        right_rf: set[str] = set()
        num_contacts = 0

        for idx in range(int(self.data.ncon)):
            con = self.data.contact[idx]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])

            obj_name: str | None = None
            other_body = -1
            if b1 in body_id_to_name:
                obj_name = body_id_to_name[b1]
                other_body = b2
            elif b2 in body_id_to_name:
                obj_name = body_id_to_name[b2]
                other_body = b1
            else:
                continue

            matched = False
            if other_body in self._left_lf_body_ids:
                left_lf.add(obj_name)
                matched = True
            elif other_body in self._left_rf_body_ids:
                left_rf.add(obj_name)
                matched = True
            elif other_body in self._right_lf_body_ids:
                right_lf.add(obj_name)
                matched = True
            elif other_body in self._right_rf_body_ids:
                right_rf.add(obj_name)
                matched = True

            if matched:
                num_contacts += 1

        return {
            "left": sorted(left_lf | left_rf),
            "right": sorted(right_lf | right_rf),
            "left_both_fingers": sorted(left_lf & left_rf),
            "right_both_fingers": sorted(right_lf & right_rf),
            "num_contacts": num_contacts,
        }

    # ------------------------------------------------------------------
    # Observation assembly
    # ------------------------------------------------------------------

    def _get_obs(self) -> dict[str, np.ndarray]:
        tcp = self.get_tcp_poses()
        obs: dict[str, np.ndarray] = {
            "state": self.get_arm_state(),
            "qvel": self.get_arm_qvel(),
            "tcp_left_pos": tcp["left_pos"],
            "tcp_right_pos": tcp["right_pos"],
        }
        obs.update(self._get_task_obs())
        return obs

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)

        self._restore_configured_model_params()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)

        self._effective_delay_steps = float(self.config.action_delay_steps)
        if self.config.randomize:
            self._last_randomization = self._apply_randomization()
        else:
            self._last_randomization = {}

        if (
            options is not None
            and "init_arm_state" in options
            and options["init_arm_state"] is not None
        ):
            init_arm_state = np.asarray(options["init_arm_state"], dtype=np.float64)
            self._set_arm_qpos(self.data, init_arm_state)
        else:
            init_arm_state = self.get_arm_state()

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self._action_to_ctrl(init_arm_state)
        self._init_control_buffers(init_arm_state, self._effective_delay_steps)
        self._step_count = 0

        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        task_eval = self.evaluate_task()
        info: dict[str, Any] = {
            "task_eval": task_eval,
            "success": bool(task_eval["success"]),
            "progress": float(task_eval["progress"]),
            "tcp_poses": self.get_tcp_poses(),
            "sim_time": float(self.data.time),
            "control_dt": self.config.control_dt,
            "control_hz": self.config.control_hz,
            "randomization": self._last_randomization,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        applied_cmd = self._apply_delay_and_lpf(action)
        self.data.ctrl[:] = self._action_to_ctrl(applied_cmd)
        mujoco.mj_step(self.model, self.data, nstep=self.config.control_decimation)
        self._step_count += 1

        obs = self._get_obs()
        task_eval = self.evaluate_task()
        reward = float(self._compute_reward(task_eval))
        terminated = bool(task_eval["success"])
        truncated = bool(
            self.max_episode_steps is not None and self._step_count >= self.max_episode_steps
        )
        info: dict[str, Any] = {
            "task_eval": task_eval,
            "success": bool(task_eval["success"]),
            "progress": float(task_eval["progress"]),
            "tcp_poses": self.get_tcp_poses(),
            "applied_action": applied_cmd,
            "sim_time": float(self.data.time),
            "step_count": self._step_count,
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        self._renderer.update_scene(self.data, camera=self.render_camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def _setup_task_handles(self) -> None:
        """Resolve task-specific MuJoCo IDs and static geometry parameters."""

    @abstractmethod
    def _get_task_obs_space(self) -> dict[str, spaces.Space]:
        """Return task-specific observation space entries."""

    @abstractmethod
    def _get_task_obs(self) -> dict[str, np.ndarray]:
        """Return task-specific observation arrays."""

    @abstractmethod
    def evaluate_task(self) -> dict[str, Any]:
        """Return geometric evaluation dict with at least `success` and `progress`."""

    @abstractmethod
    def _compute_reward(self, task_eval: dict[str, Any]) -> float:
        """Compute scalar reward given `evaluate_task()` output."""

    def _apply_task_randomization(self, rng: np.random.Generator) -> dict[str, Any]:
        """Optional Bucket 2 object/layout randomization hook."""
        return {}

    @abstractmethod
    def run_predicate_self_test(self) -> dict[str, bool]:
        """Run deterministic geometric self-tests verifying the task success predicate."""


__all__ = [
    "BaseYAMEnv",
    "CALIBRATED_YAM_CONFIG",
    "GRIPPER_MAX_OPEN",
    "TABLE_SURFACE_Z",
    "SimPhysicsConfig",
    "make_calibrated_config",
]
