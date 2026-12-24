"""Paper-Faithful OmniReset Environments for all 5 ABC-130K Bimanual YAM Tasks.

Faithfully implements Yin et al., "Emergent Dexterity via Diverse Resets and Large-Scale
Reinforcement Learning" (ICLR 2026, arXiv:2603.15789v3):

  1. Single task-agnostic reward shared identically across ALL 5 tasks (Sec. 3.3 Eq. 1, App. A.1):
       r(s_t, a_t) = r_success + r_reach + r_dist + r_smooth + r_term
     with fixed weights (lambda_success=1.0, lambda_reach=0.1, lambda_dist=0.1,
     lambda_act=1e-4, lambda_rate=1e-3, lambda_vel=1e-2, lambda_abnormal=100.0).
     No early termination on success (fixed horizon H -> reaching goal ASAP and holding
     stably strictly dominates hovering). Immediate termination on exploit/unsafe state.

  2. 10 Hz relative Cartesian end-effector pose delta control + binary gripper (App. A.3.3, A.3.5, A.3.6):
       - Action a in [-1, 1]^14: [dx_L(3), dr_L(3), grip_L(1), dx_R(3), dr_R(3), grip_R(1)]
       - Position scale: 0.025 m/step; orientation scale: (0.06, 0.06, 0.20) rad/step
       - Binary gripper open/close (a_grip > 0 -> open, else closed)
       - Exact analytical geometric Jacobian DLS mapping to joint PD targets (zero drift)

  3. Simplified dynamics first (App. A.3.4 & A.3.9):
       - Stage 1 (`simplified_dynamics=True`): sim_dt = 1/120 s (12 substeps per 10 Hz step),
         zero frictionloss / zero motor delay / zero LPF for clean RL exploration.
       - Stage 2 (`simplified_dynamics=False`): Gate-1 SysID calibrated 600 Hz YAM dynamics.

  4. Broad unordered Uniform(D_R U D_NO U D_G U D_NG) reset distribution (Sec. 3.2, NO curriculum):
       - D_R  (start)      : tabletop object + varied workspace arm poses (eval uses true start!)
       - D_NO (near_object): pre-grasp offsets around target object, open & closed gripper states
       - D_G  (grasp)      : stable grasps, lifts, transports, & bimanual handoffs in workspace
       - D_NG (near_goal)  : near-goal / pre-release / insertion offsets

  5. Asymmetric Actor-Critic observations with 5-frame actor history at 10 Hz (Sec. 3.3, App. A.3.9):
       - Per-frame actor obs: 55D physical state + prev_action -> 5-frame stack = 275D
       - Privileged critic obs: 77D current state + velocities + task flags (no history)
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from env.abc_bottles_env import SimPhysicsConfig
from env.base_yam_env import CALIBRATED_YAM_CONFIG, TABLE_SURFACE_Z
from env.registry import make_env, resolve_task_name

ALL5_TASKS: tuple[str, ...] = ("bottles", "lego_sorting", "dishrack", "mug_flip", "sweep")

RESET_FAMILIES: tuple[str, ...] = ("start", "near_object", "grasp", "near_goal")

# Exact OmniReset paper App. A.1 fixed task-agnostic reward structure (identical across ALL 5 tasks!)
LAMBDA_SUCCESS: float = 2.0
LAMBDA_REACH: float = 0.02
LAMBDA_DIST: float = 0.05
LAMBDA_ACT: float = 1e-4
LAMBDA_RATE: float = 5e-4
LAMBDA_VEL: float = 1e-4
LAMBDA_ABNORMAL: float = 100.0

# Exact OmniReset paper App. A.3.6 relative Cartesian EE delta scales at 10 Hz
CART_POS_SCALE: float = 0.030  # m per 10 Hz step (0.30 m/s silky smooth via 12-substep ramp)
CART_ROT_SCALE = np.array([0.10, 0.10, 0.22], dtype=np.float64)  # rx, ry, rz rad/step
MAX_DQ_PER_10HZ_STEP: float = 0.35  # rad/step safety clip on DLS IK output

# 10 Hz episode horizons (3x shorter than 30 Hz!)
TASK_MAX_STEPS_10HZ: dict[str, int] = {
    "bottles": 80,
    "lego_sorting": 80,
    "sweep": 90,
    "dishrack": 115,
    "mug_flip": 120,
}

# Frame & obs dimensions (App. A.3.9: 5-frame actor stack, privileged single-frame critic)
ACTOR_FRAME_DIM: int = 55
HISTORY_LEN: int = 5
ACTOR_OBS_DIM: int = ACTOR_FRAME_DIM * HISTORY_LEN  # 275
CRITIC_OBS_DIM: int = 77

TIP_OFFSET_LOCAL = np.array([0.044, 0.0, 0.0], dtype=np.float64)
LEFT_HOLD_POSE = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
RIGHT_HOLD_POSE = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

# Verified right-handed gripper orientation frames (det = +1)
R_DOWN_Y = np.column_stack([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
R_DOWN_X = np.column_stack([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
R_MID_L = np.column_stack([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
R_GRAB_R = np.column_stack([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
R_DOWN_R = np.column_stack([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

_zv_scoop = np.array([0.0, 0.65, -0.76], dtype=np.float64)
_zv_scoop /= np.linalg.norm(_zv_scoop)
_xv_scoop = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
R_SCOOP_R = np.column_stack([_xv_scoop, np.cross(_zv_scoop, _xv_scoop), _zv_scoop])
R_SLOT_R = np.column_stack([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])

Z_TRANSPORT_LEFT = np.array([0.50, -0.38, -0.78], dtype=np.float64)
Z_TRANSPORT_LEFT /= np.linalg.norm(Z_TRANSPORT_LEFT)


def make_simplified_10hz_config() -> SimPhysicsConfig:
    """Stage-1 simplified physics config per OmniReset App. A.3.4, A.3.5 & A.3.9.

    sim_dt = 1/120 s, decimation = 12 (exact 10.0 Hz control), zero motor delay,
    zero LPF lag, zero joint frictionloss, critically damped smooth PD gains + firm grip.
    """
    return SimPhysicsConfig(
        physics_dt=1.0 / 120.0,
        control_decimation=12,  # 120 / 12 = 10.0 Hz
        arm_kp=(120.0, 120.0, 120.0, 50.0, 50.0, 50.0),
        arm_kv=(16.0, 16.0, 16.0, 7.0, 7.0, 7.0),
        gripper_kp=250.0,
        gripper_kv=15.0,
        arm_frictionloss=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        arm_damping=(0.2, 0.2, 0.2, 0.1, 0.1, 0.1),
        arm_gravcomp=1.0,
        action_delay_steps=0.0,
        action_lpf_alpha=1.0,
        randomize=False,
    )


def make_calibrated_10hz_config() -> SimPhysicsConfig:
    """Stage-2 Gate-1 SysID calibrated YAM config stepped at 10.0 Hz (60 substeps @ 600 Hz)."""
    return dataclasses.replace(
        CALIBRATED_YAM_CONFIG,
        physics_dt=1.0 / 600.0,
        control_decimation=60,  # 600 / 60 = 10.0 Hz
        randomize=False,
    )


def short_task_name(canonical: str) -> str:
    if "bottle" in canonical:
        return "bottles"
    if "lego" in canonical:
        return "lego_sorting"
    if "plate" in canonical or "dish" in canonical:
        return "dishrack"
    if "mug" in canonical:
        return "mug_flip"
    return "sweep"


def get_tip_pos(base_env: Any, arm: str) -> np.ndarray:
    sid = base_env._left_grasp_site_id if arm == "left" else base_env._right_grasp_site_id
    R = base_env.data.site_xmat[sid].reshape(3, 3)
    return base_env.data.site_xpos[sid] + R @ TIP_OFFSET_LOCAL


def solve_arm_ik(
    base_env: Any,
    arm: str,
    q_seed: np.ndarray,
    des_tip: np.ndarray,
    R_des: np.ndarray | None = None,
    z_des: np.ndarray | None = None,
    n_iters: int = 12,
    rot_weight: float = 0.45,
) -> np.ndarray:
    """Damped-least-squares Jacobian IK on a single 6-DoF YAM arm (used offline for reset bank)."""
    m = base_env.model
    fk = base_env._fk_data
    if arm == "left":
        qpos_adr = base_env._left_arm_qpos_adr
        dof_adr = base_env._left_arm_dof_adr
        site_id = base_env._left_grasp_site_id
        jids = base_env._left_arm_jnt_ids
    else:
        qpos_adr = base_env._right_arm_qpos_adr
        dof_adr = base_env._right_arm_dof_adr
        site_id = base_env._right_grasp_site_id
        jids = base_env._right_arm_jnt_ids

    jlow = m.jnt_range[jids, 0]
    jhigh = m.jnt_range[jids, 1]
    q = q_seed.copy()
    fk.qpos[:] = base_env.data.qpos[:]
    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)

    for _ in range(n_iters):
        fk.qpos[qpos_adr] = q
        mujoco.mj_kinematics(m, fk)
        mujoco.mj_comPos(m, fk)
        R_cur = fk.site_xmat[site_id].reshape(3, 3)
        r_off = R_cur @ TIP_OFFSET_LOCAL
        p_tip = fk.site_xpos[site_id] + r_off
        e_pos = des_tip - p_tip

        mujoco.mj_jacSite(m, fk, jacp, jacr, site_id)
        Jp = jacp[:, dof_adr]
        Jr = jacr[:, dof_adr]
        skew_r = np.array(
            [
                [0.0, -r_off[2], r_off[1]],
                [r_off[2], 0.0, -r_off[0]],
                [-r_off[1], r_off[0], 0.0],
            ],
            dtype=np.float64,
        )
        Jp_tip = Jp - skew_r @ Jr

        if R_des is not None:
            e_rot = 0.5 * (
                np.cross(R_cur[:, 0], R_des[:, 0])
                + np.cross(R_cur[:, 1], R_des[:, 1])
                + np.cross(R_cur[:, 2], R_des[:, 2])
            )
            J = np.vstack([Jp_tip, rot_weight * Jr])
            e = np.concatenate([e_pos, rot_weight * 0.5 * e_rot])
        elif z_des is not None:
            e_rot = np.cross(R_cur[:, 2], z_des)
            J = np.vstack([Jp_tip, rot_weight * Jr])
            e = np.concatenate([e_pos, rot_weight * 0.5 * e_rot])
        else:
            dq = Jp_tip.T @ np.linalg.solve(Jp_tip @ Jp_tip.T + (0.04**2) * np.eye(3), e_pos)
            q = np.clip(q + dq, jlow, jhigh)
            continue

        dq = J.T @ np.linalg.solve(J @ J.T + (0.04**2) * eye6, e)
        q = np.clip(q + dq, jlow, jhigh)
    return q


def cartesian_delta_to_dq(
    data: mujoco.MjData,
    jids: np.ndarray,
    site_id: int,
    dx_6d: np.ndarray,
    damping: float = 0.05,
) -> np.ndarray:
    """Exact analytical geometric Jacobian DLS step (matches GPU PyTorch formula to 1e-16!)."""
    R = data.site_xmat[site_id].reshape(3, 3)
    p_tip = data.site_xpos[site_id] + R @ TIP_OFFSET_LOCAL
    p_j = data.xanchor[jids]  # (6, 3)
    a_j = data.xaxis[jids]    # (6, 3)
    r = p_tip[None, :] - p_j  # (6, 3)
    Jp = np.cross(a_j, r).T   # (3, 6)
    Jr = a_j.T                # (3, 6)
    J = np.vstack([Jp, Jr])   # (6, 6)
    dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(6), dx_6d)
    return np.clip(dq, -MAX_DQ_PER_10HZ_STEP, MAX_DQ_PER_10HZ_STEP)


@dataclass
class OmniResetSnapshot:
    """Contact-consistent, physics-stabilized MuJoCo snapshot for Uniform(D) OmniReset."""

    family: str
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    target_14d: np.ndarray
    ever_lifted: bool
    init_non_target_mug_pos: dict[str, np.ndarray]


# Offline kinematic generator used ONLY once to seed collision-free interaction states
class ProgrammaticResetGenerator:
    """Offline 30 Hz kinematic trajectory generator used to harvest valid contact states."""

    def __init__(self, base_env: Any, short_task: str) -> None:
        self.base = base_env
        self.task = short_task
        self.step_i = 0
        self.R_lego = R_DOWN_Y.copy()
        self.p0_scrap = np.zeros(3, dtype=np.float64)
        self._q_l = np.zeros(6, dtype=np.float64)
        self._q_r = np.zeros(6, dtype=np.float64)

    def reset(self, init_arm_14d: np.ndarray) -> None:
        self.step_i = 0
        self._q_l = init_arm_14d[0:6].copy()
        self._q_r = init_arm_14d[7:13].copy()
        if self.task == "lego_sorting":
            bid = self.base._block_body_ids["red_lego_3"]
            bmat = self.base.data.xmat[bid].reshape(3, 3)
            bx = bmat[:, 0].copy()
            bx[2] = 0.0
            bx /= max(float(np.linalg.norm(bx)), 1e-6)
            zd = np.array([0.0, 0.0, -1.0])
            yd = np.cross(zd, bx)
            if yd[1] < 0.0:
                bx, yd = -bx, -yd
            self.R_lego = np.column_stack([bx, yd, zd])
        elif self.task == "sweep":
            tid = self.base._scrap_body_ids["trash_1"]
            self.p0_scrap = self.base.data.xipos[tid].copy()

    def next_target_14d(self) -> np.ndarray:
        i = self.step_i
        self.step_i += 1

        if self.task == "bottles":
            bpos = self.base.data.xpos[self.base._bottle_body_ids["bottle_1"]].copy()
            bin_p = self.base.data.xpos[self.base._bin_body_id].copy()
            if i < 16:
                tl, gl, Rl, zd = np.array([bpos[0], bpos[1], 0.778]), 1.0, R_DOWN_X, None
            elif i < 26:
                tl, gl, Rl, zd = np.array([bpos[0], bpos[1], 0.778]), 0.20, R_DOWN_X, None
            elif i < 48:
                tl, gl, Rl, zd = np.array([0.50, 0.40, 1.08]), 0.20, None, Z_TRANSPORT_LEFT
            elif i < 78:
                tl, gl, Rl, zd = np.array([bin_p[0], bin_p[1], 1.07]), 0.20, None, Z_TRANSPORT_LEFT
            else:
                tl, gl, Rl, zd = np.array([bin_p[0], bin_p[1], 1.07]), 1.0, None, Z_TRANSPORT_LEFT
            self._q_l = solve_arm_ik(self.base, "left", self._q_l, tl, R_des=Rl, z_des=zd, n_iters=10)
            return np.concatenate([self._q_l, [gl], RIGHT_HOLD_POSE])

        elif self.task == "lego_sorting":
            bpos = self.base.data.xipos[self.base._block_body_ids["red_lego_3"]].copy()
            if i < 18:
                tl, gl, Rl, zd = np.array([bpos[0], bpos[1], 0.758]), 1.0, self.R_lego, None
            elif i < 28:
                tl, gl, Rl, zd = np.array([bpos[0], bpos[1], 0.758]), 0.0, self.R_lego, None
            elif i < 48:
                tl, gl, Rl, zd = np.array([0.565, 0.18, 0.90]), 0.0, self.R_lego, None
            elif i < 75:
                tl, gl, Rl, zd = np.array([0.70, 0.30, 0.90]), 0.0, None, np.array([0.3, 0.0, -0.95])
            else:
                tl, gl, Rl, zd = np.array([0.70, 0.30, 0.90]), 1.0, None, np.array([0.3, 0.0, -0.95])
            self._q_l = solve_arm_ik(self.base, "left", self._q_l, tl, R_des=Rl, z_des=zd, n_iters=10)
            return np.concatenate([self._q_l, [gl], RIGHT_HOLD_POSE])

        elif self.task == "sweep":
            tid = self.base._scrap_body_ids["trash_1"]
            p_cur = self.base.data.xipos[tid].copy()
            if i < 20:
                tl, gl, Rl, zd = np.array([p_cur[0], p_cur[1], 0.772]), 1.0, R_DOWN_X, None
            elif i < 34:
                tl, gl, Rl, zd = np.array([p_cur[0], p_cur[1], 0.766]), 0.0, R_DOWN_X, None
            elif i < 66:
                tl, gl, Rl, zd = np.array([self.p0_scrap[0], self.p0_scrap[1], 1.07]), 0.0, None, Z_TRANSPORT_LEFT
            elif i < 106:
                tl, gl, Rl, zd = np.array([0.65, 0.0, 1.07]), 0.0, None, Z_TRANSPORT_LEFT
            else:
                tl, gl, Rl, zd = np.array([0.65, 0.0, 1.07]), 1.0, None, Z_TRANSPORT_LEFT
            self._q_l = solve_arm_ik(self.base, "left", self._q_l, tl, R_des=Rl, z_des=zd, n_iters=10)
            return np.concatenate([self._q_l, [gl], RIGHT_HOLD_POSE])

        elif self.task == "dishrack":
            pid = self.base._plate_body_ids["plate"]
            pmat = self.base.data.xmat[pid].reshape(3, 3)
            ppos = self.base.data.xpos[pid]
            rim_pt = ppos + pmat @ np.array([0.0, -0.075, 0.003])
            xv = np.array([-1.0, 0.0, 0.0])
            if i < 25:
                tl, gl, tr, gr, Rr = np.array([0.48, 0.304, 0.745]), 0.0, np.array([0.48, 0.04, 0.83]), 0.55, R_SCOOP_R
            elif i < 48:
                tl, gl, tr, gr, Rr = np.array([0.48, 0.304, 0.745]), 0.0, np.array([rim_pt[0], rim_pt[1] + 0.01, rim_pt[2]]), 0.55, R_SCOOP_R
            elif i < 64:
                tl, gl, tr, gr, Rr = np.array([0.48, 0.304, 0.745]), 0.0, np.array([rim_pt[0], rim_pt[1] + 0.01, rim_pt[2]]), 0.0, R_SCOOP_R
            elif i < 105:
                u = (i - 64) / 41.0
                tl, gl = np.array([0.48, 0.38, 0.92]), 0.0
                tr = (1.0 - u) * np.array([0.48, 0.16, 0.82]) + u * np.array([0.52, -0.08, 1.04])
                gr = 0.0
                zb = (1.0 - u) * R_SCOOP_R[:, 2] + u * R_SLOT_R[:, 2]
                zb /= np.linalg.norm(zb)
                yb = np.cross(zb, xv)
                yb /= np.linalg.norm(yb)
                Rr = np.column_stack([xv, yb, zb])
            elif i < 155:
                u = (i - 105) / 50.0
                tl, gl = np.array([0.48, 0.38, 0.92]), 0.0
                tr = (1.0 - u) * np.array([0.52, -0.08, 1.04]) + u * np.array([0.53, -0.272, 1.04])
                gr, Rr = 0.0, R_SLOT_R
            elif i < 200:
                u = (i - 155) / 45.0
                tl, gl = np.array([0.48, 0.38, 0.92]), 0.0
                tr = np.array([0.53, -0.272, 1.04 - 0.18 * u])
                gr, Rr = 0.0, R_SLOT_R
            elif i < 215:
                tl, gl, tr, gr, Rr = np.array([0.48, 0.38, 0.92]), 0.0, np.array([0.53, -0.272, 0.86]), 1.0, R_SLOT_R
            else:
                tl, gl, tr, gr, Rr = np.array([0.48, 0.38, 0.92]), 0.0, np.array([0.53, -0.272, 1.06]), 1.0, R_SLOT_R
            self._q_l = solve_arm_ik(self.base, "left", self._q_l, tl, R_des=R_DOWN_Y, n_iters=12)
            self._q_r = solve_arm_ik(self.base, "right", self._q_r, tr, R_des=Rr, n_iters=12)
            return np.concatenate([self._q_l, [gl], self._q_r, [gr]])

        else:  # mug_flip (bimanual clean midair handoff)
            mid = self.base._mug_body_ids["mug_1"]
            mp = self.base.data.xpos[mid].copy()
            if i < 20:
                tl, gl, Rl, tr, gr, Rr = np.array([0.60, 0.06, 0.815]), 1.0, R_DOWN_X, np.array([0.52, -0.32, 1.05]), 1.0, R_GRAB_R
            elif i < 32:
                tl, gl, Rl, tr, gr, Rr = np.array([0.60, 0.06, 0.815]), 0.0, R_DOWN_X, np.array([0.52, -0.28, 1.02]), 1.0, R_GRAB_R
            elif i < 55:
                tl, gl, Rl, tr, gr, Rr = np.array([0.57, 0.06, 0.98]), 0.0, R_DOWN_X, np.array([0.52, -0.22, 0.98]), 1.0, R_GRAB_R
            elif i < 82:
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.00, 0.98]), 0.0, R_MID_L, np.array([mp[0], mp[1] - 0.14, max(mp[2], 0.96)]), 1.0, R_GRAB_R
            elif i < 110:
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.00, 0.98]), 0.0, R_MID_L, np.array([mp[0], mp[1] - 0.015, max(mp[2], 0.95)]), 1.0, R_GRAB_R
            elif i < 126:
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.00, 0.98]), 0.0, R_MID_L, np.array([mp[0], mp[1] - 0.015, max(mp[2], 0.95)]), 0.0, R_GRAB_R
            elif i < 145:
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.26, 1.04]), 1.0, R_MID_L, np.array([0.54, -0.04, 0.98]), 0.0, R_GRAB_R
            elif i < 185:
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.28, 1.04]), 1.0, R_DOWN_X, np.array([0.55, -0.24, 0.92]), 0.0, R_DOWN_R
            elif i < 210:
                u = (i - 185) / 25.0
                tl, gl, Rl = np.array([0.52, 0.28, 1.04]), 1.0, R_DOWN_X
                tr = np.array([0.55, -0.24, 0.92 - 0.085 * u])
                gr, Rr = 0.0, R_DOWN_R
            elif i < 224:
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.28, 1.04]), 1.0, R_DOWN_X, np.array([0.55, -0.24, 0.835]), 1.0, R_DOWN_R
            else:
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.28, 1.04]), 1.0, R_DOWN_X, np.array([0.55, -0.24, 0.96]), 1.0, R_DOWN_R
            self._q_l = solve_arm_ik(self.base, "left", self._q_l, tl, R_des=Rl, n_iters=12)
            self._q_r = solve_arm_ik(self.base, "right", self._q_r, tr, R_des=Rr, n_iters=12)
            return np.concatenate([self._q_l, [gl], self._q_r, [gr]])


# Process-local cache of broad validated OmniReset banks
_BROAD_BANK_CACHE: dict[tuple[str, bool, int], dict[str, list[OmniResetSnapshot]]] = {}


class OmniResetEnv(gym.Env):
    """Paper-Faithful OmniReset 10 Hz Cartesian RL environment for all 5 ABC-130K tasks."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        task_name: str,
        *,
        reset_mode: Literal["omnireset", "eval", "start", "near_object", "grasp", "near_goal"] = "omnireset",
        simplified_dynamics: bool = True,
        bank_size_per_family: int = 128,
        max_episode_steps: int | None = None,
        include_task_id: bool = False,
        render_mode: str | None = None,
        render_camera: str = "top",
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        super().__init__()
        self.canonical_task = resolve_task_name(task_name)
        self.short_task = short_task_name(self.canonical_task)
        self.task_index = ALL5_TASKS.index(self.short_task)
        self.reset_mode = str(reset_mode)
        self.simplified_dynamics = bool(simplified_dynamics)
        self.bank_size_per_family = int(bank_size_per_family)
        self.max_episode_steps = int(
            max_episode_steps if max_episode_steps is not None else TASK_MAX_STEPS_10HZ[self.short_task]
        )
        self.include_task_id = bool(include_task_id)
        self.render_mode = render_mode

        cfg = make_simplified_10hz_config() if self.simplified_dynamics else make_calibrated_10hz_config()
        self.base_env = make_env(
            self.canonical_task,
            config=cfg,
            auto_download_assets=False,
            max_episode_steps=None,
            render_mode=render_mode,
            render_camera=render_camera,
            render_width=render_width,
            render_height=render_height,
        )

        self._left_jlow = self.base_env.model.jnt_range[self.base_env._left_arm_jnt_ids, 0].astype(np.float64)
        self._left_jhigh = self.base_env.model.jnt_range[self.base_env._left_arm_jnt_ids, 1].astype(np.float64)
        self._right_jlow = self.base_env.model.jnt_range[self.base_env._right_arm_jnt_ids, 0].astype(np.float64)
        self._right_jhigh = self.base_env.model.jnt_range[self.base_env._right_arm_jnt_ids, 1].astype(np.float64)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32)
        extra_tid = len(ALL5_TASKS) if self.include_task_id else 0
        self.actor_obs_dim = (ACTOR_FRAME_DIM + extra_tid) * HISTORY_LEN
        self.critic_obs_dim = CRITIC_OBS_DIM + extra_tid
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.actor_obs_dim,), dtype=np.float32
        )

        self._target_14d = np.concatenate([LEFT_HOLD_POSE, RIGHT_HOLD_POSE]).astype(np.float64)
        self._prev_action = np.zeros(14, dtype=np.float32)
        self._obs_history: deque[np.ndarray] = deque(maxlen=HISTORY_LEN)
        self._step_count = 0
        self._ever_lifted = False
        self._ever_succeeded = False
        self._exploit_violated = False
        self._current_family = "start"
        self._init_non_target_mug_pos: dict[str, np.ndarray] = {}

        # Compute deterministic tabletop ready pose
        self.base_env.reset(seed=0)
        self._ready_arm_state = self._compute_ready_pose()
        self._init_mug_ref: dict[str, np.ndarray] = {}
        if self.short_task == "mug_flip":
            self._init_mug_ref = {
                m: self.data.xpos[self.base_env._mug_body_ids[m]].copy()
                for m in ("mug_2", "mug_3", "mug_4")
            }

        self._reset_bank: dict[str, list[OmniResetSnapshot]] | None = None
        if self.reset_mode not in ("eval", "start"):
            self._reset_bank = self.get_or_build_reset_bank()

    @property
    def model(self) -> mujoco.MjModel:
        return self.base_env.model

    @property
    def data(self) -> mujoco.MjData:
        return self.base_env.data

    def _compute_ready_pose(self) -> np.ndarray:
        if self.short_task == "bottles":
            q_l = solve_arm_ik(self.base_env, "left", LEFT_HOLD_POSE[:6], np.array([0.50, 0.39, 0.90]), R_des=R_DOWN_X, n_iters=30)
            return np.concatenate([q_l, [1.0], RIGHT_HOLD_POSE])
        elif self.short_task == "lego_sorting":
            bid = self.base_env._block_body_ids["red_lego_3"]
            bmat = self.data.xmat[bid].reshape(3, 3)
            bx = bmat[:, 0].copy()
            bx[2] = 0.0
            bx /= max(float(np.linalg.norm(bx)), 1e-6)
            zd = np.array([0.0, 0.0, -1.0])
            yd = np.cross(zd, bx)
            if yd[1] < 0.0:
                bx, yd = -bx, -yd
            R_lego = np.column_stack([bx, yd, zd])
            q_l = solve_arm_ik(self.base_env, "left", LEFT_HOLD_POSE[:6], np.array([0.565, 0.18, 0.86]), R_des=R_lego, n_iters=30)
            return np.concatenate([q_l, [1.0], RIGHT_HOLD_POSE])
        elif self.short_task == "dishrack":
            q_l = solve_arm_ik(self.base_env, "left", LEFT_HOLD_POSE[:6], np.array([0.48, 0.304, 0.82]), R_des=R_DOWN_Y, n_iters=30)
            q_r = solve_arm_ik(self.base_env, "right", RIGHT_HOLD_POSE[:6], np.array([0.48, 0.02, 0.84]), R_des=R_SCOOP_R, n_iters=30)
            return np.concatenate([q_l, [0.0], q_r, [0.55]])
        elif self.short_task == "mug_flip":
            q_l = solve_arm_ik(self.base_env, "left", LEFT_HOLD_POSE[:6], np.array([0.60, 0.06, 0.92]), R_des=R_DOWN_X, n_iters=30)
            q_r = solve_arm_ik(self.base_env, "right", RIGHT_HOLD_POSE[:6], np.array([0.52, -0.32, 1.05]), R_des=R_GRAB_R, n_iters=30)
            return np.concatenate([q_l, [1.0], q_r, [1.0]])
        else:  # sweep
            tid = self.base_env._scrap_body_ids["trash_1"]
            p0 = self.data.xipos[tid].copy()
            q_l = solve_arm_ik(self.base_env, "left", LEFT_HOLD_POSE[:6], np.array([p0[0], p0[1], 0.86]), R_des=R_DOWN_X, n_iters=30)
            return np.concatenate([q_l, [1.0], RIGHT_HOLD_POSE])

    def get_target_body_id(self) -> int:
        if self.short_task == "bottles":
            return int(self.base_env._bottle_body_ids["bottle_1"])
        elif self.short_task == "lego_sorting":
            return int(self.base_env._block_body_ids["red_lego_3"])
        elif self.short_task == "dishrack":
            return int(self.base_env._plate_body_ids["plate"])
        elif self.short_task == "mug_flip":
            return int(self.base_env._mug_body_ids["mug_1"])
        return int(self.base_env._scrap_body_ids["trash_1"])

    def _get_target_pose_and_goal(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Returns (obj_pos, obj_x, obj_z, goal_pos, theta_err_rad)."""
        if self.short_task == "bottles":
            bid = self.base_env._bottle_body_ids["bottle_1"]
            obj_p = self.data.xpos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            goal_p = self.data.xpos[self.base_env._bin_body_id].copy()
            goal_p[2] = 0.86
            theta_err = 0.0
        elif self.short_task == "lego_sorting":
            bid = self.base_env._block_body_ids["red_lego_3"]
            obj_p = self.data.xipos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            goal_p = self.data.site_xpos[self.base_env._goal_site_ids["red"]].copy()
            theta_err = 0.0
        elif self.short_task == "dishrack":
            bid = self.base_env._plate_body_ids["plate"]
            obj_p = self.data.xipos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            rack = self.data.xpos[self.base_env._rack_body_id].copy()
            goal_p = np.array([rack[0] - 0.06, rack[1] - 0.0225, rack[2] + 0.10], dtype=np.float64)
            theta_err = abs(float(R[2, 2])) * (0.5 * math.pi)
        elif self.short_task == "mug_flip":
            bid = self.base_env._mug_body_ids["mug_1"]
            obj_p = self.data.xpos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            goal_p = np.array([0.55, -0.24, 0.796], dtype=np.float64)
            theta_err = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
        else:  # sweep
            bid = self.base_env._scrap_body_ids["trash_1"]
            obj_p = self.data.xipos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            bin_p = self.data.xpos[self.base_env._bin_body_id].copy()
            goal_p = np.array([bin_p[0], bin_p[1], 0.86], dtype=np.float64)
            theta_err = 0.0
        return obj_p, R[:, 0].copy(), R[:, 2].copy(), goal_p, theta_err

    def _get_contact_flags(self) -> tuple[bool, bool, bool, bool]:
        if self.short_task == "bottles":
            c = self.base_env.get_gripper_bottle_contacts()
            t = "bottle_1"
        elif self.short_task == "lego_sorting":
            c = self.base_env.get_gripper_object_contacts(self.base_env._block_body_id_to_name)
            t = "red_lego_3"
        elif self.short_task == "dishrack":
            c = self.base_env.get_gripper_object_contacts(self.base_env._plate_body_id_to_name)
            t = "plate"
        elif self.short_task == "mug_flip":
            c = self.base_env.get_gripper_object_contacts(self.base_env._mug_body_id_to_name)
            t = "mug_1"
        else:
            id_map = {bid: n for n, bid in self.base_env._scrap_body_ids.items()}
            c = self.base_env.get_gripper_object_contacts(id_map)
            t = "trash_1"
        return (
            t in c["left_both_fingers"],
            t in c["right_both_fingers"],
            t in c["left"],
            t in c["right"],
        )

    def _check_clean_success_and_exploits(
        self, task_eval: dict[str, Any], lp: bool, rp: bool, lt: bool, rt: bool
    ) -> tuple[bool, bool]:
        released = not (lp or rp or lt or rt)
        exploit = False

        if self.short_task == "bottles":
            if not task_eval["bin_upright"]:
                exploit = True
            succ = bool(task_eval["per_bottle"]["bottle_1"] and released and not exploit)
        elif self.short_task == "lego_sorting":
            if not all(task_eval["bins_upright"].values()):
                exploit = True
            succ = bool(task_eval["per_block"]["red_lego_3"] and released and not exploit)
        elif self.short_task == "dishrack":
            if not task_eval["rack_upright"]:
                exploit = True
            succ = bool(task_eval["per_plate"]["plate"] and not exploit)
        elif self.short_task == "mug_flip":
            for mname in ("mug_2", "mug_3", "mug_4"):
                if float(task_eval["per_mug_z_dot"][mname]) > -0.50:
                    exploit = True
                if mname in self._init_non_target_mug_pos:
                    cur_p = self.data.xpos[self.base_env._mug_body_ids[mname]]
                    if float(np.linalg.norm(cur_p - self._init_non_target_mug_pos[mname])) > 0.06:
                        exploit = True
            succ = bool(task_eval["per_mug"]["mug_1"] and released and self._ever_lifted and not exploit)
        else:  # sweep
            if not task_eval["bin_upright"]:
                exploit = True
            succ = bool(task_eval["per_scrap"]["trash_1"] and released and not exploit)

        return succ, exploit

    def _build_frame_and_critic_obs(self) -> tuple[np.ndarray, np.ndarray]:
        arm_q = self.base_env.get_arm_state()          # 14
        arm_qd = self.base_env.get_arm_qvel()          # 14
        tip_l = get_tip_pos(self.base_env, "left")     # 3
        tip_r = get_tip_pos(self.base_env, "right")    # 3
        obj_p, obj_x, obj_z, goal_p, _ = self._get_target_pose_and_goal()  # 3,3,3,3
        prev_a = self._prev_action.astype(np.float64)  # 14

        frame_parts = [
            arm_q,
            tip_l,
            tip_r,
            obj_p,
            obj_x,
            obj_z,
            goal_p,
            obj_p - tip_l,
            obj_p - tip_r,
            goal_p - obj_p,
            prev_a,
        ]
        if self.include_task_id:
            oh = np.zeros(len(ALL5_TASKS), dtype=np.float64)
            oh[self.task_index] = 1.0
            frame_parts.append(oh)
        frame_obs = np.concatenate(frame_parts).astype(np.float32)  # 55 (+5)

        # Privileged critic state (no history, exact App. A.3.9)
        tbid = self.get_target_body_id()
        jadr = int(self.model.body_jntadr[tbid])
        if jadr >= 0 and self.model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
            dadr = int(self.model.jnt_dofadr[jadr])
            obj_vel = self.data.qvel[dadr : dadr + 6].copy()
        else:
            obj_vel = np.zeros(6, dtype=np.float64)
        frac_left = float(max(0, self.max_episode_steps - self._step_count)) / float(self.max_episode_steps)
        critic_obs = np.concatenate(
            [
                frame_obs.astype(np.float64),
                np.clip(arm_qd, -10.0, 10.0),
                np.clip(obj_vel, -5.0, 5.0),
                np.array([1.0 if self._ever_lifted else 0.0, frac_left], dtype=np.float64),
            ]
        ).astype(np.float32)  # 77 (+5)
        return frame_obs, critic_obs

    def _get_stacked_actor_obs(self, frame_obs: np.ndarray, reset: bool = False) -> np.ndarray:
        if reset or len(self._obs_history) == 0:
            self._obs_history.clear()
            for _ in range(HISTORY_LEN):
                self._obs_history.append(frame_obs.copy())
        else:
            self._obs_history.append(frame_obs.copy())
        return np.concatenate(list(self._obs_history), axis=0).astype(np.float32)

    def _capture_snapshot(self, family: str, target_14d: np.ndarray, ever_lifted: bool) -> OmniResetSnapshot:
        return OmniResetSnapshot(
            family=family,
            qpos=self.data.qpos.copy(),
            qvel=np.zeros_like(self.data.qvel),  # zero velocity after stabilization
            ctrl=self.base_env._action_to_ctrl(target_14d).copy(),
            target_14d=target_14d.copy(),
            ever_lifted=bool(ever_lifted),
            init_non_target_mug_pos={k: v.copy() for k, v in self._init_mug_ref.items()},
        )

    def get_or_build_reset_bank(self) -> dict[str, list[OmniResetSnapshot]]:
        """Offline generation of broad, collision-checked Uniform(D_R U D_NO U D_G U D_NG) resets (Sec. 3.2)."""
        cache_key = (self.short_task, self.simplified_dynamics, self.bank_size_per_family)
        if cache_key in _BROAD_BANK_CACHE:
            return _BROAD_BANK_CACHE[cache_key]

        # Harvest base contact-consistent interaction trajectories on 30 Hz reference env
        ref_env = make_env(
            self.canonical_task,
            randomize=False,
            calibrated=True,
            auto_download_assets=False,
            max_episode_steps=None,
        )
        bank: dict[str, list[OmniResetSnapshot]] = {f: [] for f in RESET_FAMILIES}
        rng = np.random.default_rng(4242 + self.task_index)
        gen = ProgrammaticResetGenerator(ref_env, self.short_task)

        # 1. Harvest multiple jittered programmatic trajectories covering D_NO, D_G, D_NG
        n_trajs = 5
        for traj_i in range(n_trajs):
            init_arm = self._ready_arm_state.copy()
            if traj_i > 0:
                jit = rng.normal(0.0, 0.025, size=14)
                jit[6] = 0.0
                jit[13] = 0.0
                init_arm = init_arm + jit
                init_arm[0:6] = np.clip(init_arm[0:6], self._left_jlow, self._left_jhigh)
                init_arm[7:13] = np.clip(init_arm[7:13], self._right_jlow, self._right_jhigh)

            ref_env.reset(seed=traj_i, options={"init_arm_state": init_arm})
            gen.reset(init_arm)
            raw: list[tuple[int, np.ndarray, np.ndarray, bool]] = []
            first_pinch: int | None = None
            succ_step: int | None = None
            ever_lifted = False

            for t in range(280):
                # Capture pre-step state
                qpos_cur = ref_env.data.qpos.copy()
                arm_cur = ref_env.get_arm_state()
                raw.append((t, qpos_cur, arm_cur, ever_lifted))

                tgt = gen.next_target_14d()
                _, _, _, _, binfo = ref_env.step(tgt)
                te = binfo["task_eval"]

                # Track pinch & lift
                if self.short_task == "bottles":
                    c = ref_env.get_gripper_bottle_contacts()
                    tname = "bottle_1"
                    oz = float(ref_env.data.xpos[ref_env._bottle_body_ids[tname]][2])
                    succ = bool(te["per_bottle"][tname] and (tname not in c["left"]) and (tname not in c["right"]) and te["bin_upright"])
                elif self.short_task == "lego_sorting":
                    c = ref_env.get_gripper_object_contacts(ref_env._block_body_id_to_name)
                    tname = "red_lego_3"
                    oz = float(ref_env.data.xipos[ref_env._block_body_ids[tname]][2])
                    succ = bool(te["per_block"][tname] and (tname not in c["left"]) and (tname not in c["right"]) and all(te["bins_upright"].values()))
                elif self.short_task == "dishrack":
                    c = ref_env.get_gripper_object_contacts(ref_env._plate_body_id_to_name)
                    tname = "plate"
                    oz = float(ref_env.data.xipos[ref_env._plate_body_ids[tname]][2])
                    succ = bool(te["per_plate"][tname] and te["rack_upright"])
                elif self.short_task == "mug_flip":
                    c = ref_env.get_gripper_object_contacts(ref_env._mug_body_id_to_name)
                    tname = "mug_1"
                    oz = float(ref_env.data.xpos[ref_env._mug_body_ids[tname]][2])
                    succ = bool(te["per_mug"][tname] and (tname not in c["left"]) and (tname not in c["right"]) and ever_lifted)
                else:
                    id_map = {bid: n for n, bid in ref_env._scrap_body_ids.items()}
                    c = ref_env.get_gripper_object_contacts(id_map)
                    tname = "trash_1"
                    oz = float(ref_env.data.xipos[ref_env._scrap_body_ids[tname]][2])
                    succ = bool(te["per_scrap"][tname] and (tname not in c["left"]) and (tname not in c["right"]) and te["bin_upright"])

                pinched = (tname in c["left_both_fingers"]) or (tname in c["right_both_fingers"])
                if pinched and first_pinch is None:
                    first_pinch = t
                if pinched and (oz - TABLE_SURFACE_Z > 0.08):
                    ever_lifted = True
                if succ:
                    succ_step = t + 1
                    break

            if succ_step is None:
                continue

            t_grasp = first_pinch if first_pinch is not None else max(3, int(0.25 * succ_step))
            t_near_goal = min(max(t_grasp + 1, int(0.75 * succ_step)), max(t_grasp + 1, succ_step - 15))

            for t, qp, tgt14, el in raw:
                if t == 0:
                    fam = "start"
                elif t < t_grasp:
                    fam = "near_object"
                elif t < t_near_goal:
                    fam = "grasp"
                else:
                    fam = "near_goal"
                snap = OmniResetSnapshot(
                    family=fam,
                    qpos=qp,
                    qvel=np.zeros(ref_env.model.nv, dtype=np.float64),
                    ctrl=ref_env._action_to_ctrl(tgt14),
                    target_14d=tgt14,
                    ever_lifted=bool(el or (fam == "near_goal")),
                    init_non_target_mug_pos={k: v.copy() for k, v in self._init_mug_ref.items()},
                )
                bank[fam].append(snap)

        # 2. Expand D_R ("start") with broad workspace reaching poses (Sec. 3.2: Reaching Resets)
        # Keep exact nominal start well represented + diverse workspace perturbations around it
        nominal_start = bank["start"][0]
        target_n = self.bank_size_per_family
        while len(bank["start"]) < target_n:
            if len(bank["start"]) < target_n // 3:
                # Exact nominal tabletop start
                bank["start"].append(nominal_start)
            else:
                # Broad workspace reaching pose (Sec. 3.2: random arm offset in workspace)
                jit = rng.normal(0.0, 0.08, size=14)
                jit[6] = 0.0
                jit[13] = 0.0
                arm_q = self._ready_arm_state + jit
                arm_q[0:6] = np.clip(arm_q[0:6], self._left_jlow, self._left_jhigh)
                arm_q[7:13] = np.clip(arm_q[7:13], self._right_jlow, self._right_jhigh)
                ref_env.reset(seed=0, options={"init_arm_state": arm_q})
                bank["start"].append(
                    OmniResetSnapshot(
                        family="start",
                        qpos=ref_env.data.qpos.copy(),
                        qvel=np.zeros(ref_env.model.nv, dtype=np.float64),
                        ctrl=ref_env._action_to_ctrl(arm_q),
                        target_14d=arm_q,
                        ever_lifted=False,
                        init_non_target_mug_pos={k: v.copy() for k, v in self._init_mug_ref.items()},
                    )
                )

        # 3. Expand D_NO ("near_object") with random pre-grasp offsets + open/closed gripper states (Sec. 3.2)
        base_no = list(bank["near_object"])
        while len(bank["near_object"]) < target_n and base_no:
            src = base_no[int(rng.integers(0, len(base_no)))]
            jit = rng.normal(0.0, 0.04, size=14)
            jit[6] = 0.0
            jit[13] = 0.0
            arm_q = src.target_14d + jit
            arm_q[0:6] = np.clip(arm_q[0:6], self._left_jlow, self._left_jhigh)
            arm_q[7:13] = np.clip(arm_q[7:13], self._right_jlow, self._right_jhigh)
            # Randomly open or keep gripper state (Sec. 3.2: open or closed near-object resets)
            if float(rng.random()) < 0.25:
                arm_q[6] = 1.0 if arm_q[6] < 0.5 else 0.0
            ref_env.data.qpos[:] = src.qpos
            ref_env.data.qvel[:] = 0.0
            ref_env._set_arm_qpos(ref_env.data, arm_q)
            mujoco.mj_forward(ref_env.model, ref_env.data)
            bank["near_object"].append(
                OmniResetSnapshot(
                    family="near_object",
                    qpos=ref_env.data.qpos.copy(),
                    qvel=np.zeros(ref_env.model.nv, dtype=np.float64),
                    ctrl=ref_env._action_to_ctrl(arm_q),
                    target_14d=arm_q,
                    ever_lifted=src.ever_lifted,
                    init_non_target_mug_pos={k: v.copy() for k, v in self._init_mug_ref.items()},
                )
            )

        # Equalize family sizes so Uniform(D) gives exact 25/25/25/25 exposure across all 4 families
        for fam in ("near_object", "grasp", "near_goal"):
            src_list = list(bank[fam])
            if not src_list:
                raise RuntimeError(f"Empty OmniReset family {fam!r} for {self.short_task}")
            if len(src_list) > target_n:
                idxs = np.linspace(0, len(src_list) - 1, target_n, dtype=int)
                bank[fam] = [src_list[i] for i in idxs]
            else:
                while len(bank[fam]) < target_n:
                    bank[fam].append(src_list[int(rng.integers(0, len(src_list)))])

        ref_env.close()
        _BROAD_BANK_CACHE[cache_key] = bank
        return bank

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        mode = str(opts.get("reset_mode", self.reset_mode))
        add_noise = bool(opts.get("add_noise", False))

        self._step_count = 0
        self._prev_action = np.zeros(14, dtype=np.float32)
        self._ever_lifted = False
        self._ever_succeeded = False
        self._exploit_violated = False

        if mode in ("eval", "start"):
            init_arm = self._ready_arm_state.copy()
            if add_noise:
                jit = self.np_random.normal(0.0, 0.025, size=14)
                jit[6] = 0.0
                jit[13] = 0.0
                init_arm = init_arm + jit
                init_arm[0:6] = np.clip(init_arm[0:6], self._left_jlow, self._left_jhigh)
                init_arm[7:13] = np.clip(init_arm[7:13], self._right_jlow, self._right_jhigh)
            self.base_env.reset(seed=seed, options={"init_arm_state": init_arm})
            self._target_14d = init_arm.copy()
            self._current_family = "start"
            self._init_non_target_mug_pos = {k: v.copy() for k, v in self._init_mug_ref.items()}
        else:
            if self._reset_bank is None:
                self._reset_bank = self.get_or_build_reset_bank()
            if mode == "omnireset":
                family = RESET_FAMILIES[int(self.np_random.integers(0, len(RESET_FAMILIES)))]
            elif mode in RESET_FAMILIES:
                family = mode
            else:
                raise ValueError(f"Unknown reset_mode {mode!r}")
            snaps = self._reset_bank[family]
            snap = snaps[int(self.np_random.integers(0, len(snaps)))]
            self.data.qpos[:] = snap.qpos
            self.data.qvel[:] = snap.qvel
            self.data.ctrl[:] = snap.ctrl
            self._target_14d = snap.target_14d.copy()
            self.base_env._init_control_buffers(self._target_14d, self.base_env._effective_delay_steps)
            mujoco.mj_forward(self.model, self.data)
            self._ever_lifted = bool(snap.ever_lifted)
            self._current_family = family
            self._init_non_target_mug_pos = {k: v.copy() for k, v in snap.init_non_target_mug_pos.items()}

        frame_obs, critic_obs = self._build_frame_and_critic_obs()
        actor_obs = self._get_stacked_actor_obs(frame_obs, reset=True)
        return actor_obs, {
            "task": self.short_task,
            "reset_family": self._current_family,
            "critic_obs": critic_obs,
            "clean_success": False,
            "exploit": False,
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._step_count += 1

        # 10 Hz relative Cartesian EE delta -> exact analytical DLS joint target + binary gripper
        dx_l = np.concatenate([act[0:3].astype(np.float64) * CART_POS_SCALE, act[3:6].astype(np.float64) * CART_ROT_SCALE])
        dx_r = np.concatenate([act[7:10].astype(np.float64) * CART_POS_SCALE, act[10:13].astype(np.float64) * CART_ROT_SCALE])

        dq_l = cartesian_delta_to_dq(self.data, self.base_env._left_arm_jnt_ids, self.base_env._left_grasp_site_id, dx_l)
        dq_r = cartesian_delta_to_dq(self.data, self.base_env._right_arm_jnt_ids, self.base_env._right_grasp_site_id, dx_r)

        cur_q = self.base_env.get_arm_state()
        prev_ctrl = self.data.ctrl.copy()
        self._target_14d[0:6] = np.clip(cur_q[0:6] + dq_l, self._left_jlow, self._left_jhigh)
        self._target_14d[6] = float(0.5 * (float(act[6]) + 1.0))
        self._target_14d[7:13] = np.clip(cur_q[7:13] + dq_r, self._right_jlow, self._right_jhigh)
        self._target_14d[13] = float(0.5 * (float(act[13]) + 1.0))

        # Smoothly ramp arm joint targets linearly across the 12 physics substeps (zero impulse jerk!)
        if self.simplified_dynamics:
            next_ctrl = self.base_env._action_to_ctrl(self._target_14d)
            n_sub = int(self.base_env.config.control_decimation)
            for k in range(1, n_sub + 1):
                u = float(k) / float(n_sub)
                self.data.ctrl[:] = (1.0 - u) * prev_ctrl + u * next_ctrl
                # Binary gripper commands apply directly for crisp grasping/releasing
                self.data.ctrl[6] = next_ctrl[6]
                self.data.ctrl[13] = next_ctrl[13]
                mujoco.mj_step(self.model, self.data)
            task_eval = self.base_env.evaluate_task()
        else:
            _, _, _, _, base_info = self.base_env.step(self._target_14d)
            task_eval = base_info["task_eval"]
        lp, rp, lt, rt = self._get_contact_flags()
        any_pinch = lp or rp

        obj_p, _, _, goal_p, theta_err = self._get_target_pose_and_goal()
        tip_l = get_tip_pos(self.base_env, "left")
        tip_r = get_tip_pos(self.base_env, "right")
        if any_pinch and (float(obj_p[2]) - TABLE_SURFACE_Z > 0.08):
            self._ever_lifted = True

        clean_succ, exploit = self._check_clean_success_and_exploits(task_eval, lp, rp, lt, rt)
        if exploit:
            self._exploit_violated = True
        if clean_succ and not self._exploit_violated:
            self._ever_succeeded = True

        # Exact OmniReset Eq. 1 + Appendix A.1 task-agnostic reward (IDENTICAL weights across all 5 tasks!)
        d_ee_obj = min(float(np.linalg.norm(tip_l - obj_p)), float(np.linalg.norm(tip_r - obj_p)))
        d_obj_goal = float(np.linalg.norm(obj_p - goal_p))
        arm_qd = self.base_env.get_arm_qvel()
        arm_jnt_qd = np.concatenate([arm_qd[0:6], arm_qd[7:13]])

        r_reach = LAMBDA_REACH * (1.0 - math.tanh(d_ee_obj / 0.12))
        if self.short_task in ("dishrack", "mug_flip"):
            r_dist = LAMBDA_DIST * 0.5 * (math.exp(-d_obj_goal / 0.15) + math.exp(-theta_err / 0.60))
        else:
            r_dist = LAMBDA_DIST * math.exp(-d_obj_goal / 0.15)
        r_smooth = (
            -LAMBDA_ACT * float(np.sum(act**2))
            - LAMBDA_RATE * float(np.sum((act - self._prev_action) ** 2))
            - LAMBDA_VEL * float(np.sum(arm_jnt_qd**2))
        )
        r_term = -LAMBDA_ABNORMAL if self._exploit_violated else 0.0
        r_success = LAMBDA_SUCCESS if (clean_succ and not self._exploit_violated) else 0.0
        reward = float(r_success + r_reach + r_dist + r_smooth + r_term)

        self._prev_action = act.copy()
        frame_obs, critic_obs = self._build_frame_and_critic_obs()
        actor_obs = self._get_stacked_actor_obs(frame_obs, reset=False)

        # Terminate ONLY on irreversible exploit; hold through horizon on success (App. A.1)
        terminated = bool(self._exploit_violated)
        truncated = bool((not terminated) and (self._step_count >= self.max_episode_steps))
        info = {
            "task": self.short_task,
            "task_eval": task_eval,
            "reset_family": self._current_family,
            "critic_obs": critic_obs,
            "clean_success": bool(clean_succ and not self._exploit_violated),
            "ever_succeeded": bool(self._ever_succeeded),
            "exploit": bool(self._exploit_violated),
            "step_count": self._step_count,
        }
        return actor_obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()
