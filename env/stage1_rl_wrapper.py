"""Stage-1 single-bottle pick-and-bin RL Gymnasium wrapper around ABCBottlesEnv.

Isolates `bottle_1 -> bin_container` using the 7-DoF left arm (6 joint deltas +
normalized gripper target) while holding the right arm at a collision-free open
home pose and placing bottles 2-4 cleanly out of the left-arm workspace.

Uses the exact SysID-calibrated physics configuration (theta*) from Gate 1
(`results/validation_metrics.json`) and preserves 100% of `ABCBottlesEnv`'s
control semantics (action delay, first-order LPF, PD gains, gravity compensation,
and Bucket 1 + Bucket 2 domain randomization).
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from env.abc_bottles_env import ABCBottlesEnv, SimPhysicsConfig, TABLE_SURFACE_Z

# Exact calibrated theta* parameters from results/validation_metrics.json
CALIBRATED_PHYSICS_DT: float = 1.0 / 600.0
CALIBRATED_CONTROL_DECIMATION: int = 20
CALIBRATED_ARM_KP: tuple[float, ...] = (
    44.38402236979905,
    44.38402236979905,
    44.38402236979905,
    8.219888244428635,
    8.219888244428635,
    8.219888244428635,
)
CALIBRATED_ARM_KV: tuple[float, ...] = (
    2.8341968478435255,
    2.8341968478435255,
    2.8341968478435255,
    1.1682389374247015,
    1.1682389374247015,
    1.1682389374247015,
)
CALIBRATED_ARM_GRAVCOMP: float = 0.9443376493945956
CALIBRATED_ACTION_DELAY_STEPS: float = 0.17744787337190066
CALIBRATED_ACTION_LPF_ALPHA: float = 0.6654644052524523

# Clean tabletop ready pose for left arm (gripper open) & collision-free open home pose for right arm
LEFT_READY_POSE: np.ndarray = np.array(
    [-0.20, 0.50, 1.00, -0.70, -0.30, -0.30, 1.0], dtype=np.float64
)
RIGHT_HOLD_POSE: np.ndarray = np.array(
    [0.0, 1.047, 1.047, 0.0, 0.0, 0.0, 1.0], dtype=np.float64
)

# Stowed poses for bottles 2-4 on the right side of the table (non-overlapping, out of left-arm workspace)
STOWED_OTHER_BOTTLES: dict[str, tuple[list[float], list[float]]] = {
    "bottle_2": ([0.46, -0.46, 0.78], [0.70710678, 0.70710678, 0.0, 0.0]),
    "bottle_3": ([0.60, -0.46, 0.78], [0.70710678, 0.70710678, 0.0, 0.0]),
    "bottle_4": ([0.74, -0.46, 0.78], [0.70710678, 0.70710678, 0.0, 0.0]),
}

JOINT_DELTA_SCALE_RAD: float = 0.08
LIFT_SUCCESS_Z_M: float = 0.85
BOTTLE_REST_Z_M: float = 0.78
RELEASE_TERMINAL_BONUS: float = 15.0
SMOOTHNESS_PENALTY_COEF: float = 0.01


def make_calibrated_physics_config(
    randomize: bool = False,
    **overrides: Any,
) -> SimPhysicsConfig:
    """Construct the exact Gate-1 calibrated theta* SimPhysicsConfig with optional overrides."""
    kwargs: dict[str, Any] = {
        "physics_dt": CALIBRATED_PHYSICS_DT,
        "control_decimation": CALIBRATED_CONTROL_DECIMATION,
        "arm_kp": CALIBRATED_ARM_KP,
        "arm_kv": CALIBRATED_ARM_KV,
        "arm_gravcomp": CALIBRATED_ARM_GRAVCOMP,
        "action_delay_steps": CALIBRATED_ACTION_DELAY_STEPS,
        "action_lpf_alpha": CALIBRATED_ACTION_LPF_ALPHA,
        "randomize": randomize,
    }
    kwargs.update(overrides)
    return SimPhysicsConfig(**kwargs)


class Stage1BottlesRLEnv(gym.Env):
    """Stage-1 single-bottle (`bottle_1 -> bin_container`) RL environment.

    Action space: Box(-1.0, 1.0, shape=(7,), dtype=float32)
        - a[0:6] * 0.08 rad added to integrated left-arm joint target (clipped to joint limits)
        - a[6] linearly mapped from [-1, 1] -> [0, 1] normalized gripper opening
    Observation space: Box(-inf, inf, shape=(38,), dtype=float32)
        - left_q(7), left_dq(7), prev_action(7), tcp_left_pos(3), bottle1_pos(3),
          bin_pos(3), tcp_to_bottle1(3), bottle1_to_bin(3), pinched_flag(1), touched_flag(1)
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        randomize: bool = False,
        max_episode_steps: int = 150,
        physics_config: SimPhysicsConfig | None = None,
        integrator: int | None = None,
        bottle_friction_override: float | None = None,
        sync_const_after_dr: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.randomize: bool = bool(randomize)
        self.max_episode_steps: int = int(max_episode_steps)
        self.integrator: int | None = integrator
        self.bottle_friction_override: float | None = bottle_friction_override
        self.sync_const_after_dr: bool = bool(sync_const_after_dr)
        self.render_mode: str | None = render_mode

        cfg = (
            physics_config
            if physics_config is not None
            else make_calibrated_physics_config(randomize=self.randomize)
        )
        self.base_env = ABCBottlesEnv(
            config=cfg,
            reward_mode="dense",
            max_episode_steps=None,
            render_mode=render_mode,
        )
        if self.integrator is not None:
            self.base_env.model.opt.integrator = int(self.integrator)

        self._left_jnt_low: np.ndarray = self.base_env.model.jnt_range[
            self.base_env._left_arm_jnt_ids, 0
        ].astype(np.float64)
        self._left_jnt_high: np.ndarray = self.base_env.model.jnt_range[
            self.base_env._left_arm_jnt_ids, 1
        ].astype(np.float64)
        self._bottle1_body_id: int = self.base_env._bottle_body_ids["bottle_1"]

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(38,), dtype=np.float32
        )

        # Runtime episode state
        self._left_target_q: np.ndarray = LEFT_READY_POSE[:6].copy()
        self._prev_action: np.ndarray = np.zeros(7, dtype=np.float32)
        self._step_count: int = 0
        self._init_bottle1_z: float = BOTTLE_REST_Z_M
        self._ever_pinched: bool = False
        self._ever_lifted: bool = False
        self._max_bottle_lift_m: float = 0.0
        self._min_bottle_to_bin_xy: float = float("inf")

    @property
    def model(self) -> mujoco.MjModel:
        return self.base_env.model

    @property
    def data(self) -> mujoco.MjData:
        return self.base_env.data

    def _stow_non_target_bottles(self) -> None:
        for bname, (pos, quat) in STOWED_OTHER_BOTTLES.items():
            adr = self.base_env._bottle_jnt_qpos_adr[bname]
            self.base_env.data.qpos[adr : adr + 3] = pos
            self.base_env.data.qpos[adr + 3 : adr + 7] = quat

    def _apply_bottle_friction_override(self) -> None:
        if self.bottle_friction_override is None:
            return
        mu = float(self.bottle_friction_override)
        # Lower both bottle geoms and left-finger high-priority contact pads so MuJoCo's
        # priority=2 finger pad does not override the low-friction negative control.
        for gid in self.base_env._bottle_geom_ids:
            self.base_env.model.geom_friction[gid, 0] = mu
            self.base_env.model.geom_friction[gid, 1] = min(
                float(self.base_env.model.geom_friction[gid, 1]), 0.005 * mu
            )
            self.base_env.model.geom_friction[gid, 2] = min(
                float(self.base_env.model.geom_friction[gid, 2]), 0.001 * mu
            )
        left_finger_bodies = (
            self.base_env._left_lf_body_ids | self.base_env._left_rf_body_ids
        )
        for gid in range(self.base_env.model.ngeom):
            if int(self.base_env.model.geom_bodyid[gid]) in left_finger_bodies:
                self.base_env.model.geom_friction[gid, 0] = mu
                self.base_env.model.geom_friction[gid, 1] = min(
                    float(self.base_env.model.geom_friction[gid, 1]), 0.005 * mu
                )
                self.base_env.model.geom_friction[gid, 2] = min(
                    float(self.base_env.model.geom_friction[gid, 2]), 0.001 * mu
                )

    def _build_obs(
        self,
        base_obs: dict[str, np.ndarray],
        pinched: bool,
        touched: bool,
    ) -> np.ndarray:
        left_q = base_obs["state"][0:7]
        left_dq = base_obs["qvel"][0:7]
        tcp_left_pos = base_obs["tcp_left_pos"]
        bottle1_pos = base_obs["bottles_pos"][0]
        bin_pos = base_obs["bin_pos"]
        tcp_to_bottle1 = bottle1_pos - tcp_left_pos
        bottle1_to_bin = bin_pos - bottle1_pos

        obs = np.concatenate(
            [
                left_q,
                left_dq,
                self._prev_action.astype(np.float64),
                tcp_left_pos,
                bottle1_pos,
                bin_pos,
                tcp_to_bottle1,
                bottle1_to_bin,
                np.array([1.0 if pinched else 0.0, 1.0 if touched else 0.0], dtype=np.float64),
            ]
        ).astype(np.float32)
        return obs

    def _compute_shaped_reward(
        self,
        action: np.ndarray,
        prev_action: np.ndarray,
        tcp_left_pos: np.ndarray,
        bottle1_pos: np.ndarray,
        bin_pos: np.ndarray,
        in_bin: bool,
        pinched: bool,
        touched: bool,
        released_success: bool,
    ) -> tuple[float, dict[str, float]]:
        dist_tcp_b1 = float(np.linalg.norm(bottle1_pos - tcp_left_pos))
        dist_b1_bin_xy = float(np.linalg.norm(bottle1_pos[:2] - bin_pos[:2]))
        lift_height = max(0.0, float(bottle1_pos[2]) - BOTTLE_REST_Z_M)

        # Bounded dense components totaling <= 0.20/step so +15.0 terminal release bonus
        # strictly dominates holding the bottle indefinitely at gamma=0.99.
        r_reach = 0.04 * (1.0 - math.tanh(4.0 * dist_tcp_b1))

        if pinched:
            r_grasp = 0.04
        elif touched:
            r_grasp = 0.01
        else:
            r_grasp = 0.0

        r_lift = (
            0.05 * float(np.clip(lift_height / 0.18, 0.0, 1.0)) if pinched else 0.0
        )

        if pinched and float(bottle1_pos[2]) > (TABLE_SURFACE_Z + 0.07):
            r_transport = 0.07 * (1.0 - math.tanh(3.5 * dist_b1_bin_xy))
        elif in_bin:
            r_transport = 0.05
        else:
            r_transport = 0.0

        r_release_bonus = RELEASE_TERMINAL_BONUS if released_success else 0.0
        r_smoothness = -SMOOTHNESS_PENALTY_COEF * float(
            np.sum((action - prev_action) ** 2)
        )

        total = float(
            r_reach + r_grasp + r_lift + r_transport + r_release_bonus + r_smoothness
        )
        components = {
            "r_reach": float(r_reach),
            "r_grasp": float(r_grasp),
            "r_lift": float(r_lift),
            "r_transport": float(r_transport),
            "r_release_bonus": float(r_release_bonus),
            "r_smoothness": float(r_smoothness),
        }
        return total, components

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        init_arm_state = np.concatenate([LEFT_READY_POSE, RIGHT_HOLD_POSE])
        reset_opts = dict(options) if options is not None else {}
        reset_opts.setdefault("init_arm_state", init_arm_state)

        _, base_info = self.base_env.reset(seed=seed, options=reset_opts)

        # Gate-2 physics fix: ABCBottlesEnv._apply_randomization() modifies body_mass &
        # body_inertia without calling mj_setConst(), leaving body_invweight0 stale and
        # triggering implicitfast effective-metric instability on ~40% of DR grasps.
        # Calling mj_setConst on the scratch _fk_data refreshes model invariants without
        # disturbing env.data.qpos.
        if self.sync_const_after_dr and self.base_env.config.randomize:
            mujoco.mj_setConst(self.base_env.model, self.base_env._fk_data)

        self._apply_bottle_friction_override()

        self._stow_non_target_bottles()
        self.base_env.data.qvel[:] = 0.0
        mujoco.mj_forward(self.base_env.model, self.base_env.data)

        self._left_target_q = LEFT_READY_POSE[:6].copy()
        self._prev_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self._step_count = 0

        base_obs = self.base_env._get_obs()
        bin_eval = self.base_env.evaluate_bottles_in_bin()
        contacts = self.base_env.get_gripper_bottle_contacts()

        bottle1_pos = base_obs["bottles_pos"][0]
        bin_pos = base_obs["bin_pos"]
        self._init_bottle1_z = float(bottle1_pos[2])
        self._ever_pinched = False
        self._ever_lifted = False
        self._max_bottle_lift_m = 0.0
        self._min_bottle_to_bin_xy = float(np.linalg.norm(bottle1_pos[:2] - bin_pos[:2]))

        pinched = "bottle_1" in contacts["left_both_fingers"]
        touched = "bottle_1" in contacts["left"]
        obs = self._build_obs(base_obs, pinched=pinched, touched=touched)
        info: dict[str, Any] = {
            "in_bin": bool(bin_eval["per_bottle"]["bottle_1"]),
            "released_success": False,
            "pinched": pinched,
            "touched": touched,
            "ever_pinched": self._ever_pinched,
            "ever_lifted": self._ever_lifted,
            "max_bottle_lift_m": self._max_bottle_lift_m,
            "min_bottle_to_bin_xy": self._min_bottle_to_bin_xy,
            "randomization": base_info.get("randomization", {}),
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32)
        if act.shape != (7,):
            raise ValueError(f"Expected 7D action, got shape {act.shape}")
        act_clipped = np.clip(act, -1.0, 1.0)

        # Integrate left-arm 6-DoF joint target with 0.08 rad delta scale + joint limits
        delta_q = act_clipped[:6].astype(np.float64) * JOINT_DELTA_SCALE_RAD
        self._left_target_q = np.clip(
            self._left_target_q + delta_q, self._left_jnt_low, self._left_jnt_high
        )
        left_grip_norm = float(0.5 * (float(act_clipped[6]) + 1.0))

        action_14d = np.empty(14, dtype=np.float64)
        action_14d[0:6] = self._left_target_q
        action_14d[6] = left_grip_norm
        action_14d[7:14] = RIGHT_HOLD_POSE

        base_obs, _, _, _, base_info = self.base_env.step(action_14d)
        self._step_count += 1

        bin_eval = base_info["bin_eval"]
        contacts = base_info["contacts"]
        in_bin = bool(bin_eval["per_bottle"]["bottle_1"])
        pinched = "bottle_1" in contacts["left_both_fingers"]
        touched = "bottle_1" in contacts["left"]
        released_success = bool(in_bin and (not pinched) and (not touched))

        bottle1_pos = base_obs["bottles_pos"][0]
        bin_pos = base_obs["bin_pos"]
        tcp_left_pos = base_obs["tcp_left_pos"]

        if pinched:
            self._ever_pinched = True
            if float(bottle1_pos[2]) > LIFT_SUCCESS_Z_M:
                self._ever_lifted = True

        lift_m = max(0.0, float(bottle1_pos[2]) - self._init_bottle1_z)
        if lift_m > self._max_bottle_lift_m:
            self._max_bottle_lift_m = lift_m

        dist_b1_bin_xy = float(np.linalg.norm(bottle1_pos[:2] - bin_pos[:2]))
        if dist_b1_bin_xy < self._min_bottle_to_bin_xy:
            self._min_bottle_to_bin_xy = dist_b1_bin_xy

        reward, reward_components = self._compute_shaped_reward(
            action=act_clipped,
            prev_action=self._prev_action,
            tcp_left_pos=tcp_left_pos,
            bottle1_pos=bottle1_pos,
            bin_pos=bin_pos,
            in_bin=in_bin,
            pinched=pinched,
            touched=touched,
            released_success=released_success,
        )

        self._prev_action = act_clipped.copy()

        # Early termination on strictly-defined binary released_success
        terminated = bool(released_success)
        truncated = bool((not terminated) and (self._step_count >= self.max_episode_steps))

        obs = self._build_obs(base_obs, pinched=pinched, touched=touched)
        info: dict[str, Any] = {
            "in_bin": in_bin,
            "success": in_bin,
            "released_success": released_success,
            "pinched": pinched,
            "touched": touched,
            "ever_pinched": self._ever_pinched,
            "ever_lifted": self._ever_lifted,
            "max_bottle_lift_m": self._max_bottle_lift_m,
            "min_bottle_to_bin_xy": self._min_bottle_to_bin_xy,
            "reward_components": reward_components,
            "step_count": self._step_count,
            "sim_time": float(base_info["sim_time"]),
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()
