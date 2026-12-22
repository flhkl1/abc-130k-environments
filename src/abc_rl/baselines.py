"""Baseline policies operating through the exact same 6D ABCRLEnv action interface.

Provides:
  1. `RandomPolicy` — uniform random actions (lower-bound sanity check).
  2. `ScriptedExpertPolicy` — state-machine task-space controller using ONLY the
     38D ABCRLEnv observation vector (verifies interface solvability & provides an
     analytical speed/smoothness reference alongside trained RL policies).
"""

from __future__ import annotations

import numpy as np


class RandomPolicy:
    """Uniform random action baseline."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        return self.rng.uniform(-1.0, 1.0, size=(6,)).astype(np.float32), None


class ScriptedExpertPolicy:
    """Observation-only finite-state manipulation controller for all 5 tasks.

    Reads ONLY the 38D `ABCRLEnv` observation vector (zero private env access!) and
    outputs bounded 6D actions `[-1, 1]^6`. Useful both as a reference baseline in
    evaluation tables and for optional behavioral-cloning warmstart / sanity checks.
    """

    def __init__(self, task_name: str) -> None:
        self.task_name = task_name
        self.is_mug = task_name == "turn_mug_right_side_up"
        self.phase = "hover"
        self.hold_steps = 0

    def reset(self) -> None:
        self.phase = "hover"
        self.hold_steps = 0

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        ee_rel = obs[0:3]          # ee_pos - [0.55, 0, 0.75]
        cur_pitch = obs[6]
        cur_spin = obs[7]
        grip_open = obs[8]
        obj_minus_ee = obs[10:13]  # grasp_pt - ee_pos
        obj_rel = obs[13:16]       # obj_pos - [0.55, 0, 0.75]
        obj_axis = obs[16:19]
        goal_minus_obj = obs[22:25]
        goal_minus_ee = obs[25:28]
        cos_ds, sin_ds, d_pitch_des = obs[28:31]
        is_grasped = obs[31] > 0.5
        d_spin_des = float(np.arctan2(sin_ds, cos_ds))

        act = np.zeros(6, dtype=np.float64)

        if self.is_mug:
            up_z = float(obj_axis[2])
            if up_z >= 0.88:
                # Mug is upright! Gently lower & release
                if obj_rel[2] > 0.085:
                    target_delta = np.array([0.0, 0.0, -0.035])
                    grip_cmd = -1.0
                else:
                    target_delta = np.array([0.0, 0.0, 0.03]) if grip_open > 0.7 else np.zeros(3)
                    grip_cmd = 1.0
                act[:3] = np.clip(target_delta / 0.04, -1.0, 1.0)
                act[3] = np.clip((-0.10 - cur_pitch) / 0.28, -1.0, 1.0)
                act[4] = np.clip(-cur_spin / 0.35, -1.0, 1.0)
                act[5] = grip_cmd
                self.phase = "hover"
                return act.astype(np.float32), None

            # 90-deg flip state machine (repeats automatically until up_z >= 0.88)
            if self.phase == "hover":
                tgt_delta = obj_minus_ee + np.array([0.0, 0.0, 0.11])
                pitch_tgt = -1.25
                grip_cmd = 1.0
                if np.linalg.norm(tgt_delta[:2]) < 0.03 and abs(tgt_delta[2]) < 0.03 and abs(cur_pitch - pitch_tgt) < 0.15:
                    self.phase = "descend"
            elif self.phase == "descend":
                tgt_delta = obj_minus_ee
                pitch_tgt = -1.25
                grip_cmd = 1.0
                if np.linalg.norm(obj_minus_ee) < 0.025:
                    self.phase = "grasp"
                    self.hold_steps = 0
            elif self.phase == "grasp":
                tgt_delta = obj_minus_ee
                pitch_tgt = -1.25
                grip_cmd = -1.0
                self.hold_steps += 1
                if self.hold_steps >= 5:
                    self.phase = "lift"
            elif self.phase == "lift":
                tgt_delta = np.array([0.0, 0.0, 0.22 - ee_rel[2]])
                pitch_tgt = -1.25
                grip_cmd = -1.0
                if ee_rel[2] > 0.18:
                    self.phase = "flip"
            elif self.phase == "flip":
                tgt_delta = np.array([0.0, 0.0, 0.22 - ee_rel[2]])
                pitch_tgt = -0.08
                grip_cmd = -1.0
                if abs(cur_pitch - pitch_tgt) < 0.12:
                    self.phase = "lower"
            elif self.phase == "lower":
                tgt_delta = np.array([0.0, 0.0, 0.065 - ee_rel[2]])
                pitch_tgt = -0.08
                grip_cmd = -1.0
                if ee_rel[2] < 0.085:
                    self.phase = "release"
                    self.hold_steps = 0
            else:  # release
                tgt_delta = np.array([0.0, 0.0, 0.03]) if self.hold_steps >= 3 else np.zeros(3)
                pitch_tgt = -0.08
                grip_cmd = 1.0
                self.hold_steps += 1
                if self.hold_steps >= 8:
                    self.phase = "hover"

            act[:3] = np.clip(tgt_delta / 0.04, -1.0, 1.0)
            act[3] = np.clip((pitch_tgt - cur_pitch) / 0.28, -1.0, 1.0)
            act[4] = np.clip(-cur_spin / 0.35, -1.0, 1.0)
            act[5] = grip_cmd
            return act.astype(np.float32), None

        # Pick-and-place / sorting / sweep state machine
        lift_z_rel = 0.27 if self.task_name in ("put_plastic_bottles_in_bin", "sweep_away_paper_scraps_from_table") else 0.20
        if self.phase == "hover":
            tgt_delta = obj_minus_ee + np.array([0.0, 0.0, 0.11])
            grip_cmd = 1.0
            if np.linalg.norm(tgt_delta[:2]) < 0.025 and abs(tgt_delta[2]) < 0.03:
                self.phase = "descend"
        elif self.phase == "descend":
            tgt_delta = obj_minus_ee
            grip_cmd = 1.0
            if np.linalg.norm(obj_minus_ee) < 0.020:
                self.phase = "grasp"
                self.hold_steps = 0
        elif self.phase == "grasp":
            tgt_delta = obj_minus_ee
            grip_cmd = -1.0
            self.hold_steps += 1
            if self.hold_steps >= 5:
                self.phase = "lift"
        elif self.phase == "lift":
            tgt_delta = np.array([0.0, 0.0, lift_z_rel - ee_rel[2]])
            grip_cmd = -1.0
            if ee_rel[2] >= lift_z_rel - 0.03:
                self.phase = "transport"
            elif not is_grasped and obj_rel[2] < 0.03 and self.hold_steps > 12:
                self.phase = "hover"
            self.hold_steps += 1
        elif self.phase == "transport":
            is_handoff = obs[36] > 0.5
            # When handing off or placing into small LEGO bins, align tightly over center and lower cleanly!
            tight_bin = self.task_name == "sort_lego_blocks"
            z_tgt = goal_minus_ee[2] if (is_handoff or (tight_bin and np.linalg.norm(goal_minus_ee[:2]) < 0.03)) else max(goal_minus_ee[2], lift_z_rel - ee_rel[2])
            tgt_delta = np.array([goal_minus_ee[0], goal_minus_ee[1], z_tgt])
            grip_cmd = -1.0
            xy_tol = 0.020 if tight_bin else 0.035
            xy_ok = np.linalg.norm(goal_minus_ee[:2]) < xy_tol
            z_ok = (not is_handoff and not tight_bin) or (abs(goal_minus_ee[2]) < 0.04)
            if xy_ok and z_ok:
                self.phase = "release"
                self.hold_steps = 0
            elif np.linalg.norm(obj_minus_ee) > 0.14:
                # Dropped mid-transit — re-acquire!
                self.phase = "hover"
        else:  # release
            tgt_delta = np.array([goal_minus_ee[0], goal_minus_ee[1], 0.0])
            grip_cmd = 1.0
            self.hold_steps += 1
            if self.hold_steps >= 6:
                self.phase = "hover"

        act[:3] = np.clip(tgt_delta / 0.04, -1.0, 1.0)
        act[3] = np.clip(d_pitch_des / 0.28, -1.0, 1.0)
        act[4] = np.clip(d_spin_des / 0.35, -1.0, 1.0)
        act[5] = grip_cmd
        return act.astype(np.float32), None
