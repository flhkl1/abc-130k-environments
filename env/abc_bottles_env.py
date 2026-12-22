"""Gymnasium environment wrapping the ABC-130K bimanual i2rt YAM bottles-in-bin scene.

Exact 14D state and action layout (matching ABC-130K `states_actions.bin`):
    [left_j1, left_j2, left_j3, left_j4, left_j5, left_j6, left_grip,
     right_j1, right_j2, right_j3, right_j4, right_j5, right_j6, right_grip]

where arm joints are in radians and gripper values are normalized in [0, 1]
(0 = closed, 1 = fully open at 0.0475 m per finger).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

GRIPPER_MAX_OPEN: float = 0.0475

DEFAULT_XML_PATH: Path = Path(__file__).resolve().parent / "models" / "yam_bottles_scene.xml"

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"left_joint{i}" for i in range(1, 7))
RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"right_joint{i}" for i in range(1, 7))
LEFT_FINGER_JOINT_NAMES: tuple[str, str] = ("left_left_finger", "left_right_finger")
RIGHT_FINGER_JOINT_NAMES: tuple[str, str] = ("right_left_finger", "right_right_finger")

LEFT_ARM_ACTUATOR_NAMES: tuple[str, ...] = tuple(f"left_joint{i}" for i in range(1, 7))
RIGHT_ARM_ACTUATOR_NAMES: tuple[str, ...] = tuple(f"right_joint{i}" for i in range(1, 7))
GRIPPER_ACTUATOR_NAMES: tuple[str, str] = ("left_gripper", "right_gripper")

BOTTLE_BODY_NAMES: tuple[str, ...] = ("bottle_1", "bottle_2", "bottle_3", "bottle_4")
BIN_BODY_NAME: str = "bin_container"
TABLE_SURFACE_Z: float = 0.75


@dataclass
class SimPhysicsConfig:
    """Configurable physics, control, and domain randomization parameters."""

    physics_dt: float = 0.002
    control_decimation: int = 17
    arm_kp: tuple[float, ...] | None = None
    arm_kv: tuple[float, ...] | None = None
    gripper_kp: float | None = None
    gripper_kv: float | None = None
    arm_frictionloss: tuple[float, ...] | None = None
    arm_damping: tuple[float, ...] | None = None
    arm_gravcomp: float = 1.0
    action_delay_steps: float = 0.0
    action_lpf_alpha: float = 1.0
    randomize: bool = False

    def __post_init__(self) -> None:
        if self.physics_dt <= 0.0:
            raise ValueError(f"physics_dt must be positive, got {self.physics_dt}")
        if self.control_decimation < 1:
            raise ValueError(f"control_decimation must be >= 1, got {self.control_decimation}")
        for field_name in ("arm_kp", "arm_kv", "arm_frictionloss", "arm_damping"):
            val = getattr(self, field_name)
            if val is not None:
                if len(val) != 6:
                    raise ValueError(f"{field_name} must have length 6, got {len(val)}")
                setattr(self, field_name, tuple(float(v) for v in val))
        if self.action_delay_steps < 0.0:
            raise ValueError(f"action_delay_steps must be >= 0, got {self.action_delay_steps}")
        if not (0.0 < self.action_lpf_alpha <= 1.0):
            raise ValueError(f"action_lpf_alpha must be in (0, 1], got {self.action_lpf_alpha}")

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.control_decimation

    @property
    def control_hz(self) -> float:
        return 1.0 / self.control_dt


class ABCBottlesEnv(gym.Env):
    """Bimanual YAM bottles-in-bin MuJoCo Gymnasium environment.

    Supports exact trajectory replay initialization (`options={"init_arm_state": q_14d}`),
    SysID parameter sweeps via `SimPhysicsConfig`, pure forward kinematics via
    `compute_fk_tcp()`, task evaluation via `evaluate_bottles_in_bin()`, gripper contact
    detection via `get_gripper_bottle_contacts()`, and dense/sparse RL rewards.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        config: SimPhysicsConfig | None = None,
        xml_path: str | Path | None = None,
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

        self.config: SimPhysicsConfig = config if config is not None else SimPhysicsConfig()
        self.xml_path: Path = Path(xml_path) if xml_path is not None else DEFAULT_XML_PATH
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
            raise RuntimeError("XML model is missing required 'home' keyframe")

        # Resolve joint, actuator, body, and site IDs cleanly by name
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

        self._bottle_body_ids: dict[str, int] = {
            name: self._require_id(mujoco.mjtObj.mjOBJ_BODY, name) for name in BOTTLE_BODY_NAMES
        }
        self._bottle_body_id_to_name: dict[int, str] = {
            bid: name for name, bid in self._bottle_body_ids.items()
        }
        self._bottle_jnt_qpos_adr: dict[str, int] = {
            name: int(
                self.model.jnt_qposadr[
                    self._require_id(mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
                ]
            )
            for name in BOTTLE_BODY_NAMES
        }
        self._bin_body_id: int = self._require_id(mujoco.mjtObj.mjOBJ_BODY, BIN_BODY_NAME)
        self._bin_jnt_qpos_adr: int = int(
            self.model.jnt_qposadr[self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "bin_joint")]
        )

        # Build body-subtree sets for arm gravcomp and finger contact checks
        self._arm_body_ids: list[int] = self._collect_subtree_bodies(
            ["left_arm", "right_arm"]
        )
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

        # Bottle geom IDs (for mass/friction randomization)
        bottle_bid_set = set(self._bottle_body_ids.values())
        self._bottle_geom_ids: np.ndarray = np.array(
            [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in bottle_bid_set],
            dtype=np.int32,
        )

        # Compute bin interior geometry directly from compiled model geoms
        self._bin_floor_z, self._bin_rim_z, self._bin_inner_radius = self._extract_bin_geometry()

        # Save raw XML defaults, then apply SimPhysicsConfig overrides, then snapshot baseline
        self._xml_body_gravcomp = self.model.body_gravcomp.copy()
        self._apply_physics_config(self.config)
        self._snapshot_configured_model_params()

        # Define Gymnasium action and observation spaces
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

        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float64),
                "qvel": spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float64),
                "tcp_left_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
                "tcp_right_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
                "bottles_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(4, 3), dtype=np.float64),
                "bin_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
            }
        )

        # Runtime state initialized properly in reset()
        self._effective_delay_steps: float = float(self.config.action_delay_steps)
        self._action_buffer: deque[np.ndarray] = deque(maxlen=2)
        self._lpf_state: np.ndarray = np.zeros(14, dtype=np.float64)
        self._step_count: int = 0
        self._last_randomization: dict[str, Any] = {}

        # Initialize data to home keyframe so getters work even before explicit reset()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)
        mujoco.mj_forward(self.model, self.data)
        self._init_control_buffers(self.get_arm_state(), self._effective_delay_steps)

    # ------------------------------------------------------------------
    # Model inspection & physics setup helpers
    # ------------------------------------------------------------------

    def _require_id(self, obj_type: mujoco.mjtObj, name: str) -> int:
        obj_id = mujoco.mj_name2id(self.model, obj_type, name)
        if obj_id < 0:
            raise RuntimeError(f"Required MuJoCo object not found: {name!r} ({obj_type})")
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

    def _extract_bin_geometry(self) -> tuple[float, float, float]:
        """Extract (floor_z_local, rim_z_local, inner_radius) from bin_container geoms."""
        bottom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "bin_bottom")
        # Cylinder size = [radius, half_height, 0]
        floor_z = float(self.model.geom_pos[bottom_id, 2] + self.model.geom_size[bottom_id, 1])

        wall_rim_zs: list[float] = []
        wall_inner_radii: list[float] = []
        for g in range(self.model.ngeom):
            if int(self.model.geom_bodyid[g]) != self._bin_body_id or g == bottom_id:
                continue
            pos = self.model.geom_pos[g]
            size = self.model.geom_size[g]
            wall_rim_zs.append(float(pos[2] + size[2]))
            wall_inner_radii.append(float(math.hypot(pos[0], pos[1]) - size[0]))

        if not wall_rim_zs:
            raise RuntimeError("bin_container has no wall geoms")

        rim_z = max(wall_rim_zs)
        inner_radius = min(wall_inner_radii)
        return floor_z, rim_z, inner_radius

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
    # Action / state conversion helpers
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
    # Domain randomization
    # ------------------------------------------------------------------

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

    def _apply_randomization(self) -> dict[str, Any]:
        rng = self.np_random
        record: dict[str, Any] = {}

        # 1. Bin XY perturbation
        bin_adr = self._bin_jnt_qpos_adr
        bin_dxy = rng.uniform(-0.03, 0.03, size=2)
        self.data.qpos[bin_adr : bin_adr + 2] += bin_dxy
        bin_xy = self.data.qpos[bin_adr : bin_adr + 2].copy()
        record["bin_dxy"] = bin_dxy.tolist()

        # 2. Bottle XY & yaw perturbation (rejecting overlap with bin)
        bottle_perturb: dict[str, list[float]] = {}
        for name in BOTTLE_BODY_NAMES:
            adr = self._bottle_jnt_qpos_adr[name]
            base_xy = self.data.qpos[adr : adr + 2].copy()
            new_xy = base_xy.copy()
            for _ in range(20):
                cand = base_xy + rng.uniform(-0.04, 0.04, size=2)
                cand[0] = float(np.clip(cand[0], 0.36, 0.84))
                cand[1] = float(np.clip(cand[1], -0.58, 0.58))
                if np.linalg.norm(cand - bin_xy) > self._bin_inner_radius + 0.09:
                    new_xy = cand
                    break
            self.data.qpos[adr : adr + 2] = new_xy

            yaw = float(rng.uniform(-math.pi, math.pi))
            q_yaw = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)
            base_quat = self.data.qpos[adr + 3 : adr + 7].copy()
            base_quat /= max(float(np.linalg.norm(base_quat)), 1e-12)
            self.data.qpos[adr + 3 : adr + 7] = self._quat_mul(q_yaw, base_quat)
            bottle_perturb[name] = [float(new_xy[0]), float(new_xy[1]), yaw]
        record["bottles_xy_yaw"] = bottle_perturb

        # 3. Bottle mass and friction scaling
        mass_scales: dict[str, float] = {}
        for name, bid in self._bottle_body_ids.items():
            ms = float(rng.uniform(0.7, 1.3))
            self.model.body_mass[bid] = self._base_body_mass[bid] * ms
            self.model.body_inertia[bid] = self._base_body_inertia[bid] * ms
            mass_scales[name] = ms
        # Recompute MuJoCo derived inertial constants (body_invweight0, etc.)
        # so implicitfast contact solves do not diverge after mass/inertia DR.
        mujoco.mj_setConst(self.model, self._fk_data)
        record["bottle_mass_scale"] = mass_scales

        fric_scale = float(rng.uniform(0.7, 1.3))
        for gid in self._bottle_geom_ids:
            self.model.geom_friction[gid, 0] = self._base_geom_friction[gid, 0] * fric_scale
        record["bottle_friction_scale"] = fric_scale

        # 4. PD gain jitter (±15% on arms & grippers)
        kp_scales = rng.uniform(0.85, 1.15, size=self.model.nu)
        kv_scales = rng.uniform(0.85, 1.15, size=self.model.nu)
        for act_id in range(self.model.nu):
            kp = self._base_actuator_gainprm[act_id, 0] * kp_scales[act_id]
            kv = -self._base_actuator_biasprm[act_id, 2] * kv_scales[act_id]
            self.model.actuator_gainprm[act_id, 0] = kp
            self.model.actuator_biasprm[act_id, 1] = -kp
            self.model.actuator_biasprm[act_id, 2] = -kv
        record["kp_scales"] = kp_scales.tolist()
        record["kv_scales"] = kv_scales.tolist()

        # 5. Control delay jitter
        base_delay = float(self.config.action_delay_steps)
        if base_delay <= 0.0:
            self._effective_delay_steps = float(rng.uniform(0.0, 1.0))
        else:
            self._effective_delay_steps = float(max(0.0, base_delay + rng.uniform(-0.5, 0.5)))
        record["effective_delay_steps"] = self._effective_delay_steps

        return record

    # ------------------------------------------------------------------
    # Public kinematics, state, contact, and task evaluation API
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

    def evaluate_bottles_in_bin(self) -> dict[str, Any]:
        """Evaluate how many of the 4 bottles have their CoM inside `bin_container`."""
        bin_pos = self.data.xpos[self._bin_body_id]
        bin_mat = self.data.xmat[self._bin_body_id].reshape(3, 3)
        bin_upright = bool(bin_mat[2, 2] > 0.5)

        per_bottle: dict[str, bool] = {}
        bottle_bin_distances: dict[str, float] = {}
        num_in_bin = 0

        for name, bid in self._bottle_body_ids.items():
            com_world = self.data.xipos[bid]
            rel = bin_mat.T @ (com_world - bin_pos)
            radial_dist = float(math.hypot(rel[0], rel[1]))
            bottle_bin_distances[name] = float(np.linalg.norm(com_world - bin_pos))
            in_bin = (
                bin_upright
                and radial_dist <= self._bin_inner_radius
                and (self._bin_floor_z - 0.005) <= float(rel[2]) <= self._bin_rim_z
            )
            per_bottle[name] = in_bin
            if in_bin:
                num_in_bin += 1

        return {
            "num_in_bin": num_in_bin,
            "total_bottles": len(BOTTLE_BODY_NAMES),
            "all_in_bin": num_in_bin == len(BOTTLE_BODY_NAMES),
            "bin_upright": bin_upright,
            "per_bottle": per_bottle,
            "bottle_bin_distances": bottle_bin_distances,
        }

    def get_gripper_bottle_contacts(self) -> dict[str, Any]:
        """Detect active contacts between left/right gripper fingers and bottles."""
        left_lf_bottles: set[str] = set()
        left_rf_bottles: set[str] = set()
        right_lf_bottles: set[str] = set()
        right_rf_bottles: set[str] = set()
        num_contacts = 0

        for idx in range(int(self.data.ncon)):
            con = self.data.contact[idx]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])

            bottle_name: str | None = None
            other_body: int = -1
            if b1 in self._bottle_body_id_to_name:
                bottle_name = self._bottle_body_id_to_name[b1]
                other_body = b2
            elif b2 in self._bottle_body_id_to_name:
                bottle_name = self._bottle_body_id_to_name[b2]
                other_body = b1
            else:
                continue

            matched = False
            if other_body in self._left_lf_body_ids:
                left_lf_bottles.add(bottle_name)
                matched = True
            elif other_body in self._left_rf_body_ids:
                left_rf_bottles.add(bottle_name)
                matched = True
            elif other_body in self._right_lf_body_ids:
                right_lf_bottles.add(bottle_name)
                matched = True
            elif other_body in self._right_rf_body_ids:
                right_rf_bottles.add(bottle_name)
                matched = True

            if matched:
                num_contacts += 1

        left_any = sorted(left_lf_bottles | left_rf_bottles)
        right_any = sorted(right_lf_bottles | right_rf_bottles)
        left_pinch = sorted(left_lf_bottles & left_rf_bottles)
        right_pinch = sorted(right_lf_bottles & right_rf_bottles)

        return {
            "left": left_any,
            "right": right_any,
            "left_both_fingers": left_pinch,
            "right_both_fingers": right_pinch,
            "num_contacts": num_contacts,
        }

    # ------------------------------------------------------------------
    # Observation and reward helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> dict[str, np.ndarray]:
        tcp = self.get_tcp_poses()
        bottles_pos = np.stack(
            [self.data.xipos[self._bottle_body_ids[name]].copy() for name in BOTTLE_BODY_NAMES],
            axis=0,
        )
        return {
            "state": self.get_arm_state(),
            "qvel": self.get_arm_qvel(),
            "tcp_left_pos": tcp["left_pos"],
            "tcp_right_pos": tcp["right_pos"],
            "bottles_pos": bottles_pos,
            "bin_pos": self.data.xpos[self._bin_body_id].copy(),
        }

    def _compute_reward(
        self, bin_eval: dict[str, Any], contacts: dict[str, Any]
    ) -> float:
        num_in_bin = int(bin_eval["num_in_bin"])
        if self.reward_mode == "sparse":
            return float(num_in_bin) / float(len(BOTTLE_BODY_NAMES))

        # Dense shaped reward
        tcp = self.get_tcp_poses()
        bin_xy = self.data.xpos[self._bin_body_id][:2]

        unplaced_dists: list[float] = []
        transport_sum = 0.0
        for name, bid in self._bottle_body_ids.items():
            bpos = self.data.xipos[bid]
            dist_bin_xy = float(np.linalg.norm(bpos[:2] - bin_xy))
            transport_sum += 1.0 - math.tanh(3.0 * dist_bin_xy)
            if not bin_eval["per_bottle"][name]:
                d_left = float(np.linalg.norm(tcp["left_pos"] - bpos))
                d_right = float(np.linalg.norm(tcp["right_pos"] - bpos))
                unplaced_dists.append(min(d_left, d_right))

        reach_reward = (
            0.25 * (1.0 - math.tanh(5.0 * min(unplaced_dists))) if unplaced_dists else 0.25
        )
        transport_reward = 0.5 * (transport_sum / float(len(BOTTLE_BODY_NAMES)))

        pinched = set(contacts["left_both_fingers"]) | set(contacts["right_both_fingers"])
        touched = set(contacts["left"]) | set(contacts["right"])
        grasp_reward = 0.0
        if pinched:
            grasp_reward += 0.25
            max_lift = max(
                float(self.data.xipos[self._bottle_body_ids[b]][2] - TABLE_SURFACE_Z - 0.03)
                for b in pinched
            )
            grasp_reward += 0.25 * float(np.clip(max_lift / 0.15, 0.0, 1.0))
        elif touched:
            grasp_reward += 0.10

        placement_reward = float(num_in_bin) + (2.0 if bin_eval["all_in_bin"] else 0.0)
        return float(reach_reward + grasp_reward + transport_reward + placement_reward)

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

        if options is not None and "init_arm_state" in options and options["init_arm_state"] is not None:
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
        bin_eval = self.evaluate_bottles_in_bin()
        contacts = self.get_gripper_bottle_contacts()
        info: dict[str, Any] = {
            "bin_eval": bin_eval,
            "contacts": contacts,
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
        bin_eval = self.evaluate_bottles_in_bin()
        contacts = self.get_gripper_bottle_contacts()
        reward = self._compute_reward(bin_eval, contacts)
        terminated = bool(bin_eval["all_in_bin"])
        truncated = bool(
            self.max_episode_steps is not None and self._step_count >= self.max_episode_steps
        )
        info: dict[str, Any] = {
            "bin_eval": bin_eval,
            "contacts": contacts,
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
