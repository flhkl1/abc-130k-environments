"""OmniReset Sparse-Reward (0/1) Bimanual RL Environments for all 5 ABC-130K Tasks.

Implements the OmniReset paradigm (Yin et al., "Emergent Dexterity via Diverse Resets
and Large-Scale Reinforcement Learning", ICLR 2026, arXiv:2603.15789):

  1. Single task-agnostic sparse 0/1 reward across ALL 5 tasks:
       reward = 1.0 iff clean task completion (predicate satisfied + released + zero exploits)
       reward = 0.0 otherwise
     No per-task dense reward shaping, no hover-farming, no exploit loopholes.
     Irreversible exploit violations (tipped bin/rack, disturbed non-target mug) terminate
     immediately with reward = 0.0.

  2. Programmatic 4-family diverse reset state distribution (s_0 ~ rho):
       - "start"       : true tabletop start state (100% of evaluation episodes!)
       - "near_object" : pre-grasp approach states near valid grasps
       - "grasp"       : stable grasp, lift, transport, & bimanual handoff states
       - "near_goal"   : pre-release / insertion states near task completion
     Training samples across all 4 families so PPO's value function propagates sparse 0/1
     signal backward from near_goal -> grasp -> near_object -> start.
     Evaluation ALWAYS resets strictly to "start" (true initial tabletop state).

  3. Smooth 14-DoF bimanual delta-target action space & Markov state observation:
       - Action a in [-1, 1]^14 increments joint/gripper targets (a=0 holds any reset
         state cleanly without jerking away mid-grasp).
       - Observation is strictly time-invariant (59D physical state, no clock feature),
         enabling backward stitching, emergent retrying, and multi-task compatibility
         via `MultiTaskOmniResetEnv` (64D with 5D task one-hot).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from env.base_yam_env import TABLE_SURFACE_Z
from env.registry import make_env, resolve_task_name

ALL5_TASKS: tuple[str, ...] = ("bottles", "lego_sorting", "dishrack", "mug_flip", "sweep")

RESET_FAMILIES: tuple[str, ...] = ("start", "near_object", "grasp", "near_goal")

DEFAULT_OMNIRESET_WEIGHTS: dict[str, float] = {
    "start": 0.20,
    "near_object": 0.25,
    "grasp": 0.30,
    "near_goal": 0.25,
}

# Smooth 30 Hz delta-target scales (a=0 holds the current reset state in contact equilibrium)
ARM_DELTA_SCALE: float = 0.12      # rad/step (3.6 rad/s max)
GRIP_DELTA_SCALE: float = 0.35     # norm/step (full open<->close in ~3 steps)

TASK_MAX_STEPS: dict[str, int] = {
    "bottles": 130,
    "lego_sorting": 125,
    "dishrack": 250,
    "mug_flip": 260,
    "sweep": 155,
}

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


@dataclass
class OmniResetSnapshot:
    """Exact contact-consistent MuJoCo simulator snapshot for OmniReset."""

    family: str
    bin_idx: int
    step_idx: int
    steps_to_goal: int
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    target_14d: np.ndarray
    lpf_state: np.ndarray
    action_buffer: tuple[np.ndarray, ...]
    ever_grasped: bool
    ever_lifted: bool
    init_non_target_mug_pos: dict[str, np.ndarray]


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
    """Damped-least-squares Jacobian IK on a single 6-DoF YAM arm."""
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


def get_tip_pos(base_env: Any, arm: str) -> np.ndarray:
    sid = base_env._left_grasp_site_id if arm == "left" else base_env._right_grasp_site_id
    R = base_env.data.site_xmat[sid].reshape(3, 3)
    return base_env.data.site_xpos[sid] + R @ TIP_OFFSET_LOCAL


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


# =============================================================================
# Programmatic Kinematic Generator (used ONLY to precompute OmniReset bank)
# =============================================================================


class ProgrammaticResetGenerator:
    """Kinematic controller emitting 14D delta actions to harvest valid OmniReset states."""

    def __init__(self, env: "OmniResetEnv") -> None:
        self.env = env
        self.base = env.base_env
        self.task = env.short_task
        self.step_i = 0
        self.R_lego = R_DOWN_Y.copy()
        self.p0_scrap = np.zeros(3, dtype=np.float64)
        self._ik_q_l = np.zeros(6, dtype=np.float64)
        self._ik_q_r = np.zeros(6, dtype=np.float64)

    def reset(self) -> None:
        self.step_i = 0
        self._ik_q_l = self.env._target_14d[0:6].copy()
        self._ik_q_r = self.env._target_14d[7:13].copy()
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

    def _to_delta_action(self, q_l_des: np.ndarray, gl: float, q_r_des: np.ndarray, gr: float) -> np.ndarray:
        cur = self.env._target_14d
        a = np.zeros(14, dtype=np.float32)
        a[0:6] = np.clip((q_l_des - cur[0:6]) / ARM_DELTA_SCALE, -1.0, 1.0)
        a[6] = float(np.clip((gl - cur[6]) / GRIP_DELTA_SCALE, -1.0, 1.0))
        a[7:13] = np.clip((q_r_des - cur[7:13]) / ARM_DELTA_SCALE, -1.0, 1.0)
        a[13] = float(np.clip((gr - cur[13]) / GRIP_DELTA_SCALE, -1.0, 1.0))
        return a

    def act(self) -> np.ndarray:
        i = self.step_i
        self.step_i += 1
        q_l = self._ik_q_l.copy()
        q_r = self._ik_q_r.copy()

        if self.task == "bottles":
            bpos = self.base.data.xpos[self.base._bottle_body_ids["bottle_1"]].copy()
            bin_p = self.base.data.xpos[self.base._bin_body_id].copy()
            if i < 16:
                tl, gl, Rl, zd = np.array([bpos[0], bpos[1], 0.778]), 1.0, R_DOWN_X, None
            elif i < 26:
                tl, gl, Rl, zd = np.array([bpos[0], bpos[1], 0.778]), 0.25, R_DOWN_X, None
            elif i < 48:
                tl, gl, Rl, zd = np.array([0.50, 0.40, 1.08]), 0.25, None, Z_TRANSPORT_LEFT
            elif i < 78:
                tl, gl, Rl, zd = np.array([bin_p[0], bin_p[1], 1.07]), 0.25, None, Z_TRANSPORT_LEFT
            else:
                tl, gl, Rl, zd = np.array([bin_p[0], bin_p[1], 1.07]), 1.0, None, Z_TRANSPORT_LEFT
            self._ik_q_l = solve_arm_ik(self.base, "left", q_l, tl, R_des=Rl, z_des=zd, n_iters=10)
            return self._to_delta_action(self._ik_q_l, gl, RIGHT_HOLD_POSE[:6], 1.0)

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
            self._ik_q_l = solve_arm_ik(self.base, "left", q_l, tl, R_des=Rl, z_des=zd, n_iters=10)
            return self._to_delta_action(self._ik_q_l, gl, RIGHT_HOLD_POSE[:6], 1.0)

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
            self._ik_q_l = solve_arm_ik(self.base, "left", q_l, tl, R_des=Rl, z_des=zd, n_iters=10)
            return self._to_delta_action(self._ik_q_l, gl, RIGHT_HOLD_POSE[:6], 1.0)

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
            self._ik_q_l = solve_arm_ik(self.base, "left", q_l, tl, R_des=R_DOWN_Y, n_iters=12)
            self._ik_q_r = solve_arm_ik(self.base, "right", q_r, tr, R_des=Rr, n_iters=12)
            return self._to_delta_action(self._ik_q_l, gl, self._ik_q_r, gr)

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
                tl, gl, Rl, tr, gr, Rr = np.array([0.52, 0.00, 0.98]), 0.0, R_MID_L, np.array([mp[0], mp[1] - 0.015, mp[2]]), 0.0, R_GRAB_R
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
            self._ik_q_l = solve_arm_ik(self.base, "left", q_l, tl, R_des=Rl, n_iters=12)
            self._ik_q_r = solve_arm_ik(self.base, "right", q_r, tr, R_des=Rr, n_iters=12)
            return self._to_delta_action(self._ik_q_l, gl, self._ik_q_r, gr)


# Process-local cache so multiple env instances share programmatic banks cleanly
_BANK_CACHE: dict[tuple[str, int, float], tuple[dict[str, list[OmniResetSnapshot]], list[list[OmniResetSnapshot]]]] = {}


class OmniResetEnv(gym.Env):
    """Unified OmniReset sparse 0/1 reward Gymnasium environment for all 5 ABC-130K tasks.

    Args:
        task_name: Canonical ABC-130K task slug or short alias
            (`"bottles"`, `"lego_sorting"`, `"dishrack"`, `"mug_flip"`, `"sweep"`).
        reset_mode:
            - `"omnireset"`: sample initial states across all 4 OmniReset families
              (`start`, `near_object`, `grasp`, `near_goal`) using `reset_weights`.
            - `"eval"` (or `"start"`): ALWAYS reset strictly to the true tabletop start pose.
            - Any single family name (`"near_object"`, `"grasp"`, `"near_goal"`): reset
              exclusively from that family (used for per-stage diagnostic evaluation).
        reset_weights: Optional sampling weights over `("start", "near_object", "grasp", "near_goal")`.
        reset_noise_std: Small Gaussian arm-joint perturbation (rad) added on non-contact resets
            (`start` / `near_object`) to widen state coverage.
        bank_trajectories: Number of varied programmatic trajectories harvested into the
            OmniReset state bank.
        adaptive_horizon: When True (default in `"omnireset"` mode), caps mid-task episode
            horizon to `steps_to_goal + horizon_margin` (at most `max_episode_steps`) so
            near-goal resets fail fast without wasting simulation steps.
        include_task_id: If True, appends a 5D one-hot task vector (64D obs) for multi-task RL.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        task_name: str,
        *,
        reset_mode: Literal["omnireset", "eval", "start", "near_object", "grasp", "near_goal"] = "omnireset",
        reset_weights: dict[str, float] | None = None,
        reset_noise_std: float = 0.015,
        bank_trajectories: int = 3,
        adaptive_horizon: bool = True,
        horizon_margin: int = 45,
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
        self.reset_noise_std = float(reset_noise_std)
        self.bank_trajectories = max(1, int(bank_trajectories))
        self.adaptive_horizon = bool(adaptive_horizon)
        self.horizon_margin = int(horizon_margin)
        self.max_episode_steps = int(
            max_episode_steps if max_episode_steps is not None else TASK_MAX_STEPS[self.short_task]
        )
        self.include_task_id = bool(include_task_id)
        self.render_mode = render_mode

        raw_w = dict(DEFAULT_OMNIRESET_WEIGHTS if reset_weights is None else reset_weights)
        w_vec = np.array([max(0.0, float(raw_w.get(f, 0.0))) for f in RESET_FAMILIES], dtype=np.float64)
        if float(w_vec.sum()) <= 0.0:
            raise ValueError(f"reset_weights must have positive sum, got {raw_w}")
        self._family_probs = w_vec / w_vec.sum()

        self.base_env = make_env(
            self.canonical_task,
            randomize=False,
            calibrated=True,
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
        self.obs_dim = 59 + (len(ALL5_TASKS) if self.include_task_id else 0)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)

        # Runtime state
        self._target_14d = np.concatenate([LEFT_HOLD_POSE, RIGHT_HOLD_POSE]).astype(np.float64)
        self._step_count = 0
        self._episode_horizon = self.max_episode_steps
        self._current_reset_family = "start"
        self._current_reset_bin = 0
        self._current_reset_step_idx = 0
        self._ever_grasped = False
        self._ever_lifted = False
        self._clean_success = False
        self._exploit_violated = False
        self._init_non_target_mug_pos: dict[str, np.ndarray] = {}

        # Compute deterministic ready pose & build/fetch programmatic OmniReset bank
        self.base_env.reset(seed=0)
        self._ready_arm_state = self._compute_ready_pose()
        self._reset_bank: dict[str, list[OmniResetSnapshot]] | None = None
        self._reset_bins: list[list[OmniResetSnapshot]] | None = None
        self._bin_probs: np.ndarray | None = None
        if self.reset_mode not in ("eval", "start"):
            self._reset_bank, self._reset_bins = self._get_or_build_reset_bank()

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
            return np.concatenate([q_l, [1.0], RIGHT_HOLD_POSE])
        else:  # sweep
            tid = self.base_env._scrap_body_ids["trash_1"]
            p0 = self.data.xipos[tid].copy()
            q_l = solve_arm_ik(self.base_env, "left", LEFT_HOLD_POSE[:6], np.array([p0[0], p0[1], 0.86]), R_des=R_DOWN_X, n_iters=30)
            return np.concatenate([q_l, [1.0], RIGHT_HOLD_POSE])

    def _get_target_pose_and_goal(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (obj_pos, obj_x_axis, obj_z_axis, goal_pos)."""
        if self.short_task == "bottles":
            bid = self.base_env._bottle_body_ids["bottle_1"]
            obj_p = self.data.xpos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            goal_p = self.data.xpos[self.base_env._bin_body_id].copy()
            goal_p[2] = 1.05
        elif self.short_task == "lego_sorting":
            bid = self.base_env._block_body_ids["red_lego_3"]
            obj_p = self.data.xipos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            goal_p = self.data.site_xpos[self.base_env._goal_site_ids["red"]].copy()
            goal_p[2] = 0.90
        elif self.short_task == "dishrack":
            bid = self.base_env._plate_body_ids["plate"]
            obj_p = self.data.xipos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            rack = self.data.xpos[self.base_env._rack_body_id].copy()
            goal_p = np.array([rack[0], rack[1] - 0.0225, rack[2] + 0.10], dtype=np.float64)
        elif self.short_task == "mug_flip":
            bid = self.base_env._mug_body_ids["mug_1"]
            obj_p = self.data.xpos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            goal_p = np.array([0.55, -0.24, 0.796], dtype=np.float64)
        else:  # sweep
            bid = self.base_env._scrap_body_ids["trash_1"]
            obj_p = self.data.xipos[bid].copy()
            R = self.data.xmat[bid].reshape(3, 3)
            bin_p = self.data.xpos[self.base_env._bin_body_id].copy()
            goal_p = np.array([bin_p[0], bin_p[1], 1.05], dtype=np.float64)
        return obj_p, R[:, 0].copy(), R[:, 2].copy(), goal_p

    def _get_contact_flags(self) -> tuple[bool, bool, bool, bool]:
        """Returns (left_pinch, right_pinch, left_touch, right_touch)."""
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
        """Task-agnostic clean completion + anti-exploit check."""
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

    def _build_obs(self, lp: bool, rp: bool, lt: bool, rt: bool) -> np.ndarray:
        arm_q = self.base_env.get_arm_state()                       # 14
        target_err = self._target_14d - arm_q                       # 14
        tip_l = get_tip_pos(self.base_env, "left")                  # 3
        tip_r = get_tip_pos(self.base_env, "right")                 # 3
        obj_p, obj_x, obj_z, goal_p = self._get_target_pose_and_goal()  # 3, 3, 3, 3
        contacts = np.array(
            [1.0 if lp else 0.0, 1.0 if rp else 0.0, 1.0 if lt else 0.0, 1.0 if rt else 0.0],
            dtype=np.float64,
        )                                                           # 4
        parts = [
            arm_q,
            target_err,
            tip_l,
            tip_r,
            obj_p,
            obj_x,
            obj_z,
            goal_p,
            obj_p - tip_l,
            obj_p - tip_r,
            goal_p - obj_p,
            contacts,
        ]
        if self.include_task_id:
            one_hot = np.zeros(len(ALL5_TASKS), dtype=np.float64)
            one_hot[self.task_index] = 1.0
            parts.append(one_hot)
        return np.concatenate(parts).astype(np.float32)

    def _capture_snapshot(self, family: str, step_idx: int, steps_to_goal: int) -> OmniResetSnapshot:
        return OmniResetSnapshot(
            family=family,
            bin_idx=0,
            step_idx=int(step_idx),
            steps_to_goal=int(steps_to_goal),
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            ctrl=self.data.ctrl.copy(),
            target_14d=self._target_14d.copy(),
            lpf_state=self.base_env._lpf_state.copy(),
            action_buffer=tuple(x.copy() for x in self.base_env._action_buffer),
            ever_grasped=bool(self._ever_grasped),
            ever_lifted=bool(self._ever_lifted),
            init_non_target_mug_pos={k: v.copy() for k, v in self._init_non_target_mug_pos.items()},
        )

    def _restore_snapshot(self, snap: OmniResetSnapshot, add_noise: bool = False) -> None:
        self.data.qpos[:] = snap.qpos
        self.data.qvel[:] = snap.qvel
        self.data.ctrl[:] = snap.ctrl
        self._target_14d = snap.target_14d.copy()

        # Optional small non-contact perturbation on start/near_object states
        if add_noise and self.reset_noise_std > 0.0 and snap.family in ("start", "near_object"):
            noise = self.np_random.normal(0.0, self.reset_noise_std, size=14)
            noise[6] = 0.0
            noise[13] = 0.0
            arm_q = self.base_env.get_arm_state() + noise
            arm_q[0:6] = np.clip(arm_q[0:6], self._left_jlow, self._left_jhigh)
            arm_q[7:13] = np.clip(arm_q[7:13], self._right_jlow, self._right_jhigh)
            self.base_env._set_arm_qpos(self.data, arm_q)
            self._target_14d[0:6] = np.clip(self._target_14d[0:6] + noise[0:6], self._left_jlow, self._left_jhigh)
            self._target_14d[7:13] = np.clip(self._target_14d[7:13] + noise[7:13], self._right_jlow, self._right_jhigh)
            self.data.ctrl[:] = self.base_env._action_to_ctrl(self._target_14d)
            self.base_env._init_control_buffers(self._target_14d, self.base_env._effective_delay_steps)
        else:
            self.base_env._lpf_state = snap.lpf_state.copy()
            buf_len = max(len(snap.action_buffer), 2)
            self.base_env._action_buffer = deque([x.copy() for x in snap.action_buffer], maxlen=buf_len)

        mujoco.mj_forward(self.model, self.data)
        self._ever_grasped = bool(snap.ever_grasped)
        self._ever_lifted = bool(snap.ever_lifted)
        self._init_non_target_mug_pos = {k: v.copy() for k, v in snap.init_non_target_mug_pos.items()}
        self._current_reset_family = snap.family
        self._current_reset_bin = snap.bin_idx
        self._current_reset_step_idx = snap.step_idx

    def _reset_to_tabletop_start(self, seed: int | None = None, add_noise: bool = False) -> None:
        init_arm = self._ready_arm_state.copy()
        if add_noise and self.reset_noise_std > 0.0:
            noise = self.np_random.normal(0.0, self.reset_noise_std, size=14)
            noise[6] = 0.0
            noise[13] = 0.0
            init_arm = init_arm + noise
            init_arm[0:6] = np.clip(init_arm[0:6], self._left_jlow, self._left_jhigh)
            init_arm[7:13] = np.clip(init_arm[7:13], self._right_jlow, self._right_jhigh)

        self.base_env.reset(seed=seed, options={"init_arm_state": init_arm})
        self._target_14d = init_arm.copy()
        self._ever_grasped = False
        self._ever_lifted = False
        self._current_reset_family = "start"
        self._current_reset_bin = 0
        self._current_reset_step_idx = 0
        if self.short_task == "mug_flip":
            self._init_non_target_mug_pos = {
                m: self.data.xpos[self.base_env._mug_body_ids[m]].copy()
                for m in ("mug_2", "mug_3", "mug_4")
            }
        else:
            self._init_non_target_mug_pos = {}

    def _get_or_build_reset_bank(self) -> tuple[dict[str, list[OmniResetSnapshot]], list[list[OmniResetSnapshot]]]:
        cache_key = (self.short_task, self.bank_trajectories, round(self.reset_noise_std, 4))
        if cache_key in _BANK_CACHE:
            return _BANK_CACHE[cache_key]

        bank: dict[str, list[OmniResetSnapshot]] = {f: [] for f in RESET_FAMILIES}
        bins: list[list[OmniResetSnapshot]] = []
        gen = ProgrammaticResetGenerator(self)
        rng = np.random.default_rng(12345 + self.task_index)
        n_bins_fixed: int | None = None

        for traj_idx in range(self.bank_trajectories):
            # Trajectory 0 is always clean nominal; subsequent trajectories add small start jitter
            init_arm = self._ready_arm_state.copy()
            if traj_idx > 0 and self.reset_noise_std > 0.0:
                jitter = rng.normal(0.0, self.reset_noise_std, size=14)
                jitter[6] = 0.0
                jitter[13] = 0.0
                init_arm = init_arm + jitter
                init_arm[0:6] = np.clip(init_arm[0:6], self._left_jlow, self._left_jhigh)
                init_arm[7:13] = np.clip(init_arm[7:13], self._right_jlow, self._right_jhigh)

            self.base_env.reset(seed=traj_idx, options={"init_arm_state": init_arm})
            self._target_14d = init_arm.copy()
            self._step_count = 0
            self._episode_horizon = self.max_episode_steps
            self._ever_grasped = False
            self._ever_lifted = False
            self._clean_success = False
            self._exploit_violated = False
            if self.short_task == "mug_flip":
                self._init_non_target_mug_pos = {
                    m: self.data.xpos[self.base_env._mug_body_ids[m]].copy()
                    for m in ("mug_2", "mug_3", "mug_4")
                }
            else:
                self._init_non_target_mug_pos = {}

            gen.reset()
            raw_snaps: list[tuple[int, bool, OmniResetSnapshot]] = []
            first_grasp_step: int | None = None
            success_step: int | None = None

            for t in range(self.max_episode_steps):
                lp, rp, _, _ = self._get_contact_flags()
                if (lp or rp) and first_grasp_step is None:
                    first_grasp_step = t
                raw_snaps.append((t, bool(lp or rp), self._capture_snapshot("start", t, 0)))
                act = gen.act()
                _, r, term, trunc, info = self.step(act)
                if info["clean_success"] and not info["exploit"]:
                    success_step = t + 1
                    break
                if term or trunc:
                    break

            if success_step is None:
                if traj_idx == 0:
                    raise RuntimeError(
                        f"OmniReset programmatic generator failed on nominal trajectory for {self.short_task}!"
                    )
                continue

            # Partition trajectory into OmniReset's 4 canonical interaction families
            t_grasp = first_grasp_step if first_grasp_step is not None else max(2, int(0.25 * success_step))
            t_near_goal = max(t_grasp + 1, int(round(0.78 * success_step)))
            t_near_goal = min(t_near_goal, max(t_grasp + 1, success_step - 12))

            # Fine progression bins:
            #   bin 0          : true tabletop start (t == 0)
            #   near_object    : 4-step micro-bins so precise approach/descent stitches cleanly
            #   grasp/near_goal: ~14-step bins
            if n_bins_fixed is None:
                n_approach_bins = max(2, int(round(max(1, t_grasp - 1) / 4.0)))
                n_post_bins = max(4, int(round(max(1, success_step - t_grasp) / 14.0)))
                n_bins_fixed = 1 + n_approach_bins + n_post_bins
                bins = [[] for _ in range(n_bins_fixed)]
            else:
                n_approach_bins = max(2, int(round(max(1, t_grasp - 1) / 4.0)))
                n_post_bins = max(1, n_bins_fixed - 1 - n_approach_bins)

            for t, _in_pinch, snap in raw_snaps:
                snap.steps_to_goal = max(1, success_step - t)
                if t == 0:
                    snap.family = "start"
                    snap.bin_idx = 0
                else:
                    if t < t_grasp:
                        snap.family = "near_object"
                        frac_a = float(t - 1) / float(max(1, t_grasp - 1))
                        snap.bin_idx = min(n_approach_bins, 1 + int(frac_a * n_approach_bins))
                    else:
                        snap.family = "grasp" if t < t_near_goal else "near_goal"
                        frac_p = float(t - t_grasp) / float(max(1, success_step - t_grasp))
                        snap.bin_idx = min(n_bins_fixed - 1, 1 + n_approach_bins + int(frac_p * n_post_bins))
                bank[snap.family].append(snap)
                bins[snap.bin_idx].append(snap)

        for fam in RESET_FAMILIES:
            if not bank[fam]:
                raise RuntimeError(f"Empty OmniReset family {fam!r} for task {self.short_task}")
        # Ensure no empty fine bin
        for bi in range(len(bins)):
            if not bins[bi]:
                bins[bi] = list(bins[max(0, bi - 1)])

        _BANK_CACHE[cache_key] = (bank, bins)
        return bank, bins

    def get_num_reset_bins(self) -> int:
        if self._reset_bins is None:
            self._reset_bank, self._reset_bins = self._get_or_build_reset_bank()
        return len(self._reset_bins)

    def set_bin_probs(self, probs: list[float] | np.ndarray | None) -> None:
        """Update per-bin reset distribution (used by Frontier-Weighted OmniReset)."""
        if probs is None:
            self._bin_probs = None
            return
        p = np.asarray(probs, dtype=np.float64)
        p = np.maximum(p, 0.0)
        s = float(p.sum())
        if s > 0.0:
            self._bin_probs = p / s

    def get_reset_bank_summary(self) -> dict[str, int]:
        if self._reset_bank is None:
            self._reset_bank, self._reset_bins = self._get_or_build_reset_bank()
        return {fam: len(self._reset_bank[fam]) for fam in RESET_FAMILIES}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        mode = str(opts.get("reset_mode", self.reset_mode))

        self._step_count = 0
        self._clean_success = False
        self._exploit_violated = False

        if mode in ("eval", "start"):
            add_noise = bool(opts.get("add_noise", mode == "start"))
            self._reset_to_tabletop_start(seed=seed, add_noise=add_noise)
            self._episode_horizon = self.max_episode_steps
        else:
            if self._reset_bank is None or self._reset_bins is None:
                self._reset_bank, self._reset_bins = self._get_or_build_reset_bank()
            if mode == "omnireset":
                if self._bin_probs is not None and len(self._bin_probs) == len(self._reset_bins):
                    bi = int(self.np_random.choice(len(self._reset_bins), p=self._bin_probs))
                    snaps = self._reset_bins[bi]
                    snap = snaps[int(self.np_random.integers(0, len(snaps)))]
                    family = snap.family
                else:
                    fam_idx = int(self.np_random.choice(len(RESET_FAMILIES), p=self._family_probs))
                    family = RESET_FAMILIES[fam_idx]
                    snaps = self._reset_bank[family]
                    snap = snaps[int(self.np_random.integers(0, len(snaps)))]
            elif mode in RESET_FAMILIES:
                family = mode
                snaps = self._reset_bank[family]
                snap = snaps[int(self.np_random.integers(0, len(snaps)))]
            else:
                raise ValueError(f"Unknown reset_mode {mode!r}")

            add_reset_noise = (mode == "omnireset") and (family != "start" or float(self.np_random.random()) < 0.65)
            self._restore_snapshot(snap, add_noise=add_reset_noise)
            if self.adaptive_horizon and family != "start":
                self._episode_horizon = min(self.max_episode_steps, snap.steps_to_goal + self.horizon_margin)
            else:
                self._episode_horizon = self.max_episode_steps

        lp, rp, lt, rt = self._get_contact_flags()
        info = {
            "task": self.short_task,
            "reset_family": self._current_reset_family,
            "reset_bin": self._current_reset_bin,
            "reset_step_idx": self._current_reset_step_idx,
            "clean_success": False,
            "exploit": False,
        }
        return self._build_obs(lp, rp, lt, rt), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._step_count += 1

        # Smooth delta-target integration (a = 0 holds reset configuration cleanly)
        self._target_14d[0:6] = np.clip(
            self._target_14d[0:6] + ARM_DELTA_SCALE * act[0:6].astype(np.float64),
            self._left_jlow,
            self._left_jhigh,
        )
        self._target_14d[6] = float(np.clip(self._target_14d[6] + GRIP_DELTA_SCALE * float(act[6]), 0.0, 1.0))
        self._target_14d[7:13] = np.clip(
            self._target_14d[7:13] + ARM_DELTA_SCALE * act[7:13].astype(np.float64),
            self._right_jlow,
            self._right_jhigh,
        )
        self._target_14d[13] = float(np.clip(self._target_14d[13] + GRIP_DELTA_SCALE * float(act[13]), 0.0, 1.0))

        _, _, _, _, base_info = self.base_env.step(self._target_14d)
        task_eval = base_info["task_eval"]
        lp, rp, lt, rt = self._get_contact_flags()
        any_pinch = lp or rp

        obj_p, _, _, _ = self._get_target_pose_and_goal()
        lift_h = max(0.0, float(obj_p[2]) - TABLE_SURFACE_Z - 0.03)
        if any_pinch:
            self._ever_grasped = True
        if any_pinch and lift_h > 0.06:
            self._ever_lifted = True

        clean_succ, exploit = self._check_clean_success_and_exploits(task_eval, lp, rp, lt, rt)
        if exploit:
            self._exploit_violated = True
        if clean_succ and not self._exploit_violated:
            self._clean_success = True

        # Pure OmniReset task-agnostic sparse 0/1 reward (ZERO per-task shaping!)
        reward = 1.0 if self._clean_success else 0.0
        terminated = bool(self._clean_success or self._exploit_violated)
        truncated = bool((not terminated) and (self._step_count >= self._episode_horizon))

        info = {
            "task": self.short_task,
            "task_eval": task_eval,
            "reset_family": self._current_reset_family,
            "reset_bin": self._current_reset_bin,
            "reset_step_idx": self._current_reset_step_idx,
            "clean_success": self._clean_success,
            "exploit": self._exploit_violated,
            "ever_grasped": self._ever_grasped,
            "ever_lifted": self._ever_lifted,
            "progress": float(task_eval.get("progress", 0.0)),
            "step_count": self._step_count,
        }
        return self._build_obs(lp, rp, lt, rt), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self.base_env.render()

    def close(self) -> None:
        self.base_env.close()


class MultiTaskOmniResetEnv(gym.Env):
    """Multi-task OmniReset wrapper sharing one 0/1 sparse reward and 64D obs across tasks."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        tasks: tuple[str, ...] = ALL5_TASKS,
        *,
        reset_mode: Literal["omnireset", "eval", "start"] = "omnireset",
        reset_weights: dict[str, float] | None = None,
        reset_noise_std: float = 0.015,
        bank_trajectories: int = 3,
    ) -> None:
        super().__init__()
        self.tasks = tuple(tasks)
        self._envs: dict[str, OmniResetEnv] = {
            t: OmniResetEnv(
                t,
                reset_mode=reset_mode,
                reset_weights=reset_weights,
                reset_noise_std=reset_noise_std,
                bank_trajectories=bank_trajectories,
                include_task_id=True,
            )
            for t in self.tasks
        }
        first = self._envs[self.tasks[0]]
        self.action_space = first.action_space
        self.observation_space = first.observation_space
        self._active_task = self.tasks[0]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        if "task" in opts:
            self._active_task = short_task_name(resolve_task_name(str(opts["task"])))
        else:
            self._active_task = self.tasks[int(self.np_random.integers(0, len(self.tasks)))]
        return self._envs[self._active_task].reset(seed=seed, options=opts)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self._envs[self._active_task].step(action)

    def render(self) -> np.ndarray | None:
        return self._envs[self._active_task].render()

    def close(self) -> None:
        for e in self._envs.values():
            e.close()
