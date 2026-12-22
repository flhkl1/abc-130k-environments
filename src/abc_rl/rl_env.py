"""Gymnasium RL environment wrapping `abc_sim` MuJoCo scenes with YAM IK and OmniReset."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from abc_rl import ABC_REPO_ROOT  # noqa: F401
import abc_sim
from abc_rl.kinematics import (
    TABLE_Z,
    WORKSPACE_MAX,
    WORKSPACE_MIN,
    ArmSide,
    YAMKinematics,
    top_down_rotmat,
)
from abc_rl.task_adapters import BaseTaskAdapter, TargetState, make_task_adapter

OBS_DIM = 45
ACTION_DIM = 6  # [dx, dy, dz, d_pitch, d_spin, grip_cmd]


class ABCRLEnv(gym.Env):
    """Trajectory-aligned MuJoCo RL environment for ABC-130K bimanual manipulation tasks.

    - Action space: 6D continuous bounded task-space delta control for the active arm,
      mapped via exact YAM damped-least-squares Jacobian IK to 14D 30 Hz joint commands
      executed on `abc_sim`'s calibrated MuJoCo YAM actuators.
    - Observation space: 38D fixed-size canonical privileged state (suitable for fast CPU/GPU
      teacher RL, mirroring Stage 1 of OmniReset & RMA).
    - Evaluation: always runs strictly with `omnireset_prob=0.0` and reports the unmodified
      official `abc_sim.task_eval` success & progress metrics.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        task_name: str,
        *,
        eval_mode: bool = False,
        benchmark_tier: str = "standard",
        omnireset_prob: float = 0.55,
        action_repeat: int = 3,  # 3 * 30 Hz = 10 Hz RL policy rate
        max_episode_steps: int | None = None,
        record_trajectory: bool = False,
        render_cameras: bool = False,
        camera_height: int = 240,
        camera_width: int = 320,
    ) -> None:
        super().__init__()
        self.task_name = task_name
        self.eval_mode = bool(eval_mode)
        self.benchmark_tier = benchmark_tier
        self.omnireset_prob = 0.0 if self.eval_mode else float(omnireset_prob)
        self.action_repeat = int(action_repeat)
        self.record_trajectory = bool(record_trajectory)
        self.render_cameras = bool(render_cameras)

        self.adapter: BaseTaskAdapter = make_task_adapter(task_name, benchmark_tier=benchmark_tier)
        self.max_episode_steps = (
            int(max_episode_steps) if max_episode_steps is not None else self.adapter.default_max_steps
        )

        physics_overrides = (
            {"physics_dt": 0.001, "control_decimation": 34}
            if task_name == "sort_nuts_and_bolts"
            else {}
        )
        self.sim = abc_sim.make_env(
            task=task_name,
            render_cameras=self.render_cameras,
            camera_backend="mujoco",
            camera_height=camera_height,
            camera_width=camera_width,
            max_episode_steps=self.max_episode_steps * self.action_repeat + 50,
            terminate_on_success=False,
            **physics_overrides,
        )
        self.adapter.prepare_sim(self.sim)
        self.kin = YAMKinematics(self.sim.model, self.sim.get_init_q())

        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

        self._rng = np.random.default_rng(0)
        self._step_count = 0
        self._arm_ee_targets: dict[ArmSide, np.ndarray] = {}
        self._arm_pitch: dict[ArmSide, float] = {"left": self.adapter.default_pitch, "right": self.adapter.default_pitch}
        self._arm_spin: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}
        self._arm_grip: dict[ArmSide, float] = {"left": 1.0, "right": 1.0}
        self._prev_ee_pos: dict[ArmSide, np.ndarray] = {}
        self._last_target: TargetState | None = None
        self._last_eval_info: dict[str, Any] = {}
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._grasp_hold_steps = 0
        self._max_progress = 0.0
        self._ever_success = False
        self._success_step: int | None = None
        self._reset_mode = 0

        # Per-episode 30 Hz telemetry buffers (populated when record_trajectory=True)
        self.traj_states_14d: list[np.ndarray] = []
        self.traj_actions_14d: list[np.ndarray] = []
        self.traj_qvel_norm: list[float] = []
        self.traj_ctrl_sat_frac: list[float] = []
        self.traj_frames: list[np.ndarray] = []

    def set_omnireset_prob(self, prob: float) -> None:
        """Update OmniReset sampling probability (no-op in strict eval_mode)."""
        self.omnireset_prob = 0.0 if self.eval_mode else float(np.clip(prob, 0.0, 1.0))

    def _sync_kinematics_if_reloaded(self) -> None:
        if self.kin.model is not self.sim.model:
            self.kin = YAMKinematics(self.sim.model, self.sim.get_init_q())

    def _init_arm_targets_from_sim(self) -> None:
        for side in ("left", "right"):
            p, _ = self.kin.get_pinch_pose(self.sim.data, side)
            self._arm_ee_targets[side] = p.copy()
            self._prev_ee_pos[side] = p.copy()
            self._arm_pitch[side] = self.adapter.default_pitch
            self._arm_spin[side] = 0.0
            self._arm_grip[side] = self.kin.get_gripper_open(self.sim.data, side)

    def _is_object_grasped(self, side: ArmSide, obj_body_id: int) -> bool:
        """Check MuJoCo contacts between both fingers of `side` and the target object's subtree."""
        model, data = self.sim.model, self.sim.data
        left_hit = False
        right_hit = False
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1 = int(model.geom_bodyid[con.geom1])
            b2 = int(model.geom_bodyid[con.geom2])
            name1 = model.body(b1).name
            name2 = model.body(b2).name

            def _in_obj(bid: int) -> bool:
                cur = bid
                while cur > 0:
                    if cur == obj_body_id:
                        return True
                    cur = int(model.body_parentid[cur])
                return False

            if _in_obj(b1):
                if name2.startswith(f"{side}_lf") or name2 == f"{side}_link_left_finger":
                    left_hit = True
                if name2.startswith(f"{side}_rf") or name2 == f"{side}_link_right_finger":
                    right_hit = True
            elif _in_obj(b2):
                if name1.startswith(f"{side}_lf") or name1 == f"{side}_link_left_finger":
                    left_hit = True
                if name1.startswith(f"{side}_rf") or name1 == f"{side}_link_right_finger":
                    right_hit = True
            if left_hit and right_hit:
                return True
        return False

    def _build_obs(self, tgt: TargetState, is_grasped: bool) -> np.ndarray:
        side = tgt.arm
        ee_pos, _ = self.kin.get_pinch_pose(self.sim.data, side)
        ee_vel = (ee_pos - self._prev_ee_pos.get(side, ee_pos)) / (self.action_repeat / 30.0)
        grip_open = self.kin.get_gripper_open(self.sim.data, side)

        table_ref = np.array([0.55, 0.0, TABLE_Z], dtype=np.float64)
        grasp_pt = tgt.obj_pos + np.array([0.0, 0.0, tgt.grasp_z_offset], dtype=np.float64)
        d_spin = tgt.desired_spin - self._arm_spin[side]
        xy_obj_goal = float(np.linalg.norm(tgt.obj_pos[:2] - tgt.goal_pos[:2]))

        obs = np.concatenate(
            [
                ee_pos - table_ref,                                             # 0:3
                np.clip(ee_vel, -2.0, 2.0),                                     # 3:6
                np.array([self._arm_pitch[side], self._arm_spin[side], grip_open]),  # 6:9
                np.array([1.0 if side == "left" else -1.0]),                    # 9:10
                grasp_pt - ee_pos,                                              # 10:13
                tgt.obj_pos - table_ref,                                        # 13:16
                tgt.obj_axis,                                                   # 16:19
                np.clip(tgt.obj_vel, -2.0, 2.0),                                # 19:22
                tgt.goal_pos - tgt.obj_pos,                                     # 22:25
                tgt.goal_pos - ee_pos,                                          # 25:28
                np.array([np.cos(d_spin), np.sin(d_spin), tgt.desired_pitch - self._arm_pitch[side]]),  # 28:31
                np.array([
                    1.0 if is_grasped else 0.0,
                    float(np.clip((tgt.obj_pos[2] - TABLE_Z) * 4.0, -1.0, 2.0)),
                    1.0 if xy_obj_goal < tgt.drop_xy_radius else 0.0,
                ]),                                                             # 31:34
                np.array([
                    tgt.completed_count / max(1, tgt.total_count),
                    (tgt.total_count - tgt.completed_count) / max(1, tgt.total_count),
                    1.0 if tgt.is_handoff else 0.0,
                    1.0 - (self._step_count / max(1, self.max_episode_steps)),
                ]),                                                             # 34:38
                self._prev_action,                                              # 38:44 (Markovian action memory!)
                np.array([min(1.0, self._grasp_hold_steps / 10.0)]),            # 44:45 (contact/grasp duration!)
            ],
            axis=0,
        ).astype(np.float32)
        return np.clip(obs, -10.0, 10.0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Always reset arms cleanly to standard home pose before randomizing scene!
        self.sim.forget_arm_state()
        sim_seed = int(self._rng.integers(0, 2**31 - 1)) if seed is None else int(seed)
        if self.adapter.uses_custom_reset:
            _, reset_info = self.sim.reset(seed=sim_seed, randomize=False)
        else:
            req = self.adapter.reset_request(self._rng, eval_mode=self.eval_mode)
            _, reset_info = self.sim.reset(seed=sim_seed, randomize=True, options={"randomization": req})
        self._sync_kinematics_if_reloaded()

        # Mirror right finger constraints cleanly at frame 0
        for side in ("left", "right"):
            arm_idx = self.kin.arms[side]
            self.sim.data.qpos[arm_idx.finger_right_qpos] = -self.sim.data.qpos[arm_idx.finger_left_qpos]
        mujoco.mj_forward(self.sim.model, self.sim.data)

        self.adapter.post_reset_configure(self.sim, self._rng, eval_mode=self.eval_mode)
        self._init_arm_targets_from_sim()

        # OmniReset diverse initial state distribution (strictly training only!)
        self._reset_mode = 0
        if not self.eval_mode and self.omnireset_prob > 0.0 and self._rng.random() < self.omnireset_prob:
            mode = 1 if self._rng.random() < 0.55 else 2
            res = self.adapter.apply_omnireset(self.sim, self.kin, self._rng, mode=mode)
            if res is not None:
                arm, ee_pos, pitch, spin, grip = res
                self._arm_ee_targets[arm] = ee_pos.copy()
                self._prev_ee_pos[arm] = ee_pos.copy()
                self._arm_pitch[arm] = pitch
                self._arm_spin[arm] = spin
                self._arm_grip[arm] = grip
                self._reset_mode = mode

        self._step_count = 0
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float64)
        self._grasp_hold_steps = 0
        self._max_progress = 0.0
        self._ever_success = False
        self._success_step = None
        self.traj_states_14d = []
        self.traj_actions_14d = []
        self.traj_qvel_norm = []
        self.traj_ctrl_sat_frac = []
        self.traj_frames = []

        ev = self.sim.evaluate_task()
        self._last_eval_info = ev.to_info(squeeze=True) if ev is not None else {}
        self._last_target = self.adapter.get_target_state(self.sim, self._last_eval_info)
        is_grasped = self._is_object_grasped(self._last_target.arm, self._last_target.obj_body_id)

        obs = self._build_obs(self._last_target, is_grasped)
        info = {
            "reset_mode": self._reset_mode,
            "task_success": bool(self._last_eval_info.get("success", False)),
            "task_progress": float(self._last_eval_info.get("reward", 0.0)),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        assert self._last_target is not None
        tgt = self._last_target
        side = tgt.arm
        other_side: ArmSide = "right" if side == "left" else "left"

        # Save previous EE pos for velocity obs
        ee_before, _ = self.kin.get_pinch_pose(self.sim.data, side)
        self._prev_ee_pos[side] = ee_before.copy()

        # Keep EE target tethered near actual EE so IK never runs away against obstacles
        base_ee = 0.65 * ee_before + 0.35 * self._arm_ee_targets[side]
        new_ee = base_ee + np.array([0.040, 0.040, 0.038], dtype=np.float64) * action[:3]
        # Safe tabletop floor clamp (z >= 0.758 prevents table-slam instability!)
        low_bound = WORKSPACE_MIN.copy()
        low_bound[2] = TABLE_Z + 0.008
        if side == "left":
            low_bound[1] = -0.18
            high_bound = WORKSPACE_MAX.copy()
            high_bound[1] = 0.56
        else:
            low_bound[1] = -0.56
            high_bound = WORKSPACE_MAX.copy()
            high_bound[1] = 0.18
        new_ee = np.clip(new_ee, low_bound, high_bound)

        new_pitch = float(np.clip(self._arm_pitch[side] + 0.28 * action[3], -1.35, -0.05))
        new_spin = float(np.clip(self._arm_spin[side] + 0.35 * action[4], -1.65, 1.65))
        # Steep differentiable sigmoid gripper: clamps firmly (<0.02) for action[5] < -0.5, open (>0.98) for > +0.5
        new_grip = float(1.0 / (1.0 + np.exp(-8.0 * action[5])))

        self._arm_ee_targets[side] = new_ee
        self._arm_pitch[side] = new_pitch
        self._arm_spin[side] = new_spin
        self._arm_grip[side] = new_grip

        # Solve damped-least-squares YAM IK for active arm
        arm_idx = self.kin.arms[side]
        other_idx = self.kin.arms[other_side]
        q_cur = self.kin.get_arm_q(self.sim.data, side)
        q_other_cur = self.kin.get_arm_q(self.sim.data, other_side)
        rot_des = top_down_rotmat(pitch_tilt=new_pitch, wrist_spin=new_spin)
        rot_w = 0.28 if tgt.is_mug_flip else 0.16
        q_tgt, ik_err = self.kin.solve_ik(
            side,
            new_ee,
            rot_des,
            q_init=q_cur,
            max_iters=14,
            rot_weight=rot_w,
        )

        # Gently move inactive arm back toward safe home pose so it never blocks workspace
        q_other_tgt = q_other_cur + np.clip(other_idx.init_q - q_other_cur, -0.12, 0.12)

        # Execute `action_repeat` interpolated 30 Hz YAM substeps!
        cmd = np.zeros(14, dtype=np.float32)
        for sub in range(1, self.action_repeat + 1):
            alpha = sub / self.action_repeat
            cmd[arm_idx.policy_slice] = (1.0 - alpha) * q_cur + alpha * q_tgt
            cmd[arm_idx.gripper_policy_idx] = new_grip
            cmd[other_idx.policy_slice] = (1.0 - alpha) * q_other_cur + alpha * q_other_tgt
            cmd[other_idx.gripper_policy_idx] = 1.0

            _, _, _, _, _ = self.sim.step(cmd, render_obs=False)
            if self.record_trajectory:
                self.traj_states_14d.append(self.sim.get_state().copy())
                self.traj_actions_14d.append(cmd.copy())
                arm_dofs = np.concatenate([arm_idx.dof_adr, other_idx.dof_adr])
                self.traj_qvel_norm.append(float(np.linalg.norm(self.sim.data.qvel[arm_dofs])))
                # Check actuator force saturation fraction
                forces = np.abs(self.sim.data.actuator_force[:14])
                limits = np.maximum(np.abs(self.sim.model.actuator_forcerange[:14, 1]), 1e-6)
                self.traj_ctrl_sat_frac.append(float(np.mean(forces >= 0.95 * limits)))

        if self.render_cameras and self.record_trajectory:
            self.traj_frames.append(self.render())

        self._step_count += 1
        ev = self.sim.evaluate_task()
        self._last_eval_info = ev.to_info(squeeze=True) if ev is not None else {}
        official_progress = float(self._last_eval_info.get("reward", 0.0))
        official_success = bool(self._last_eval_info.get("success", False))

        self._max_progress = max(self._max_progress, official_progress)
        if official_success and not self._ever_success:
            self._ever_success = True
            self._success_step = self._step_count

        # Update target state & compute dense shaped reward
        new_tgt = self.adapter.get_target_state(self.sim, self._last_eval_info)
        is_grasped = self._is_object_grasped(new_tgt.arm, new_tgt.obj_body_id)
        grip_open = self.kin.get_gripper_open(self.sim.data, new_tgt.arm)
        self._prev_action = action.copy()
        if is_grasped or (grip_open < 0.65 and new_tgt.obj_pos[2] > TABLE_Z + 0.025):
            self._grasp_hold_steps += 1
        else:
            self._grasp_hold_steps = 0

        # Keep prev_ee_pos synced if arm switched
        if new_tgt.arm != side:
            p_new_arm, _ = self.kin.get_pinch_pose(self.sim.data, new_tgt.arm)
            self._arm_ee_targets[new_tgt.arm] = p_new_arm.copy()
            self._prev_ee_pos[new_tgt.arm] = p_new_arm.copy()

        steps_remaining = max(0, self.max_episode_steps - self._step_count)
        reward, reward_terms = self.adapter.compute_reward(
            self.sim,
            self.kin,
            new_tgt,
            self._last_eval_info,
            action,
            is_grasped=is_grasped,
            grip_open=grip_open,
            cur_spin=self._arm_spin[new_tgt.arm],
            steps_remaining=steps_remaining,
        )
        self._last_target = new_tgt

        terminated = bool(official_success)
        truncated = bool(self._step_count >= self.max_episode_steps and not terminated)

        obs = self._build_obs(new_tgt, is_grasped)
        info = {
            "task_success": official_success,
            "ever_success": self._ever_success,
            "task_progress": official_progress,
            "max_progress": self._max_progress,
            "success_step": self._success_step,
            "episode_step": self._step_count,
            "ik_err_m": float(ik_err),
            "is_grasped": is_grasped,
            "reset_mode": self._reset_mode,
            "completed_count": new_tgt.completed_count,
            "total_count": new_tgt.total_count,
            "num_wrong_bin": int(self._last_eval_info.get("num_wrong_bin", 0)),
            **reward_terms,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray:
        """Render a composite top + left-wrist + right-wrist RGB frame (H, W, 3) uint8."""
        if not self.render_cameras:
            renderer = mujoco.Renderer(self.sim.model, height=240, width=320)
            renderer.update_scene(self.sim.data, camera="top")
            top = renderer.render()
            renderer.close()
            return top

        frames = {}
        for cam in ("top", "left", "right"):
            self.sim.renderer.update_scene(self.sim.data, camera=cam)
            frames[cam] = self.sim.renderer.render().copy()
        # Composite: big top view on top, left + right wrist cameras side-by-side below?
        # Even cleaner: horizontal strip [left_wrist | top | right_wrist]
        return np.concatenate([frames["left"], frames["top"], frames["right"]], axis=1)

    def close(self) -> None:
        self.sim.close()
