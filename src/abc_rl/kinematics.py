"""Exact MuJoCo FK and damped-least-squares Jacobian IK for the bimanual YAM robot.

Every action produced by this controller is a physically valid 14D YAM joint/gripper
command in the exact format expected by ``abc_sim`` and the real YAM hardware:
``[left_j1..6, left_grip, right_j1..6, right_grip]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

ArmSide = Literal["left", "right"]

# Exact fingertip pinch center in each arm's `<side>_link_6` local frame.
# Derived directly from the distal rubber `sphere_collision` pads in `yam_bimanual_empty.xml`:
# left/right fingers slide symmetrically along link_6 local X, with tips at y=-0.044, z=0.131.
PINCH_LOCAL_OFFSET = np.array([0.0, -0.044, 0.131], dtype=np.float64)

# Gripper joint scaling used by abc_sim (policy [0, 1] <-> MuJoCo [0, 0.0475] m)
GRIPPER_CTRL_MAX = 0.0475

# Reachable tabletop workspace bounds verified against real ABC-130K trajectories.
TABLE_Z = 0.750
WORKSPACE_MIN = np.array([0.30, -0.58, 0.752], dtype=np.float64)
WORKSPACE_MAX = np.array([0.88, 0.58, 1.25], dtype=np.float64)


# Default approach pitch tilt calibrated from real ABC-130K low-z grasp frames:
# Real YAM grasps have link_6 local Z ≈ [0.66, 0.0, -0.71] (~ -0.65 rad from straight down).
DEFAULT_GRASP_PITCH_TILT = -0.60


def top_down_rotmat(
    yaw: float = 0.0,
    pitch_tilt: float = DEFAULT_GRASP_PITCH_TILT,
    roll: float = 0.0,
    wrist_spin: float = 0.0,
) -> np.ndarray:
    """Desired world rotation matrix for `link_6` in a natural YAM grasp frame.

    In `link_6` local coordinates:
      - col 2 (local Z): finger approach axis (angled forward-down at `pitch_tilt ≈ -0.60`,
        matching real ABC-130K YAM demonstrations and keeping `joint4` near zero).
      - col 0 (local X): finger jaw opening axis.
      - `wrist_spin`: rotation around `link_6` local Z (maps directly to `joint6`,
        which has ±2.09 rad / 240 deg travel — ideal for yaw alignment and 180-deg mug flips!).
    """
    R0 = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    cp, sp = np.cos(pitch_tilt), np.sin(pitch_tilt)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)

    cr, sr = np.cos(roll), np.sin(roll)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)

    cs, ss = np.cos(wrist_spin), np.sin(wrist_spin)
    Rspin = np.array([[cs, -ss, 0.0], [ss, cs, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    return Rz @ Ry @ Rx @ R0 @ Rspin


def rotmat_error(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Compute 3D world-frame orientation error vector `w` driving `R_cur` -> `R_des`."""
    R_err = R_des @ R_cur.T
    # Convert R_err to axis-angle via quaternion for numerical stability even near 180 deg.
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R_err.reshape(9))
    if q[0] < 0.0:
        q = -q
    sin_half = float(np.linalg.norm(q[1:]))
    if sin_half < 1e-8:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * np.arctan2(sin_half, float(q[0]))
    return (angle / sin_half) * q[1:]


@dataclass
class ArmIndices:
    side: ArmSide
    link6_body_id: int
    grasp_site_id: int
    qpos_adr: np.ndarray  # (6,) indices in model.qpos
    dof_adr: np.ndarray   # (6,) indices in model.qvel / Jacobian columns
    jnt_low: np.ndarray   # (6,) lower joint limits
    jnt_high: np.ndarray  # (6,) upper joint limits
    finger_left_qpos: int
    finger_right_qpos: int
    policy_slice: slice   # slice into 14D policy vector (0:6 or 7:13)
    gripper_policy_idx: int
    init_q: np.ndarray    # (6,) posture prior


class YAMKinematics:
    """Fast MuJoCo FK + damped-least-squares Jacobian IK for both YAM arms.

    Uses a private `MjData` scratch copy for multi-iteration IK solves so calling IK
    never perturbs the live simulation physics state.
    """

    def __init__(self, model: mujoco.MjModel, init_q_14d: np.ndarray) -> None:
        self.model = model
        self._ik_data = mujoco.MjData(model)
        self.arms: dict[ArmSide, ArmIndices] = {}

        for side_idx, side in enumerate(("left", "right")):
            qpos_adr = []
            dof_adr = []
            jnt_low = []
            jnt_high = []
            for j in range(1, 7):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{j}")
                qpos_adr.append(int(model.jnt_qposadr[jid]))
                dof_adr.append(int(model.jnt_dofadr[jid]))
                jnt_low.append(float(model.jnt_range[jid, 0]))
                jnt_high.append(float(model.jnt_range[jid, 1]))
            lf_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_left_finger")
            rf_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_right_finger")
            b6 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_link_6")
            gs = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_grasp_site")
            p_start = 0 if side_idx == 0 else 7
            self.arms[side] = ArmIndices(
                side=side,
                link6_body_id=b6,
                grasp_site_id=gs,
                qpos_adr=np.asarray(qpos_adr, dtype=np.int32),
                dof_adr=np.asarray(dof_adr, dtype=np.int32),
                jnt_low=np.asarray(jnt_low, dtype=np.float64),
                jnt_high=np.asarray(jnt_high, dtype=np.float64),
                finger_left_qpos=int(model.jnt_qposadr[lf_jid]),
                finger_right_qpos=int(model.jnt_qposadr[rf_jid]),
                policy_slice=slice(p_start, p_start + 6),
                gripper_policy_idx=p_start + 6,
                init_q=np.asarray(init_q_14d[p_start : p_start + 6], dtype=np.float64).copy(),
            )

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def get_pinch_pose(self, data: mujoco.MjData, side: ArmSide) -> tuple[np.ndarray, np.ndarray]:
        """Return `(pos_world (3,), R_link6_world (3, 3))` for the arm's fingertip pinch center."""
        arm = self.arms[side]
        p6 = data.xpos[arm.link6_body_id]
        R6 = data.xmat[arm.link6_body_id].reshape(3, 3)
        pinch_pos = p6 + R6 @ PINCH_LOCAL_OFFSET
        return pinch_pos.copy(), R6.copy()

    def get_arm_q(self, data: mujoco.MjData, side: ArmSide) -> np.ndarray:
        arm = self.arms[side]
        return data.qpos[arm.qpos_adr].copy()

    def get_gripper_open(self, data: mujoco.MjData, side: ArmSide) -> float:
        arm = self.arms[side]
        return float(np.clip(data.qpos[arm.finger_left_qpos] / GRIPPER_CTRL_MAX, 0.0, 1.0))

    def fk_pinch_from_policy_state(self, state_14d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute left and right pinch positions from a 14D policy state vector."""
        d = self._ik_data
        for side in ("left", "right"):
            arm = self.arms[side]
            d.qpos[arm.qpos_adr] = state_14d[arm.policy_slice]
            g = float(np.clip(state_14d[arm.gripper_policy_idx], 0.0, 1.0)) * GRIPPER_CTRL_MAX
            d.qpos[arm.finger_left_qpos] = g
            d.qpos[arm.finger_right_qpos] = -g
        mujoco.mj_kinematics(self.model, d)
        lp, _ = self.get_pinch_pose(d, "left")
        rp, _ = self.get_pinch_pose(d, "right")
        return lp, rp

    def solve_ik(
        self,
        side: ArmSide,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        *,
        max_iters: int = 20,
        pos_weight: float = 1.0,
        rot_weight: float = 0.25,
        damping: float = 0.06,
        nullspace_gain: float = 0.05,
        max_step_rad: float = 0.35,
        pos_tol: float = 1e-3,
        rot_tol: float = 2e-2,
    ) -> tuple[np.ndarray, float]:
        """Solve 6-DoF (or 3-DoF position-only) damped-least-squares IK for one YAM arm.

        Returns `(q_sol (6,), final_pos_err_m)`.
        """
        arm = self.arms[side]
        d = self._ik_data
        q = arm.init_q.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        q = np.clip(q, arm.jnt_low, arm.jnt_high)
        target_pos = np.clip(np.asarray(target_pos, dtype=np.float64), WORKSPACE_MIN, WORKSPACE_MAX)

        pos_err_norm = float("inf")
        for _ in range(max_iters):
            d.qpos[arm.qpos_adr] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)

            pinch_pos, R_cur = self.get_pinch_pose(d, side)
            e_pos = target_pos - pinch_pos
            pos_err_norm = float(np.linalg.norm(e_pos))

            # Point Jacobian at the exact pinch point in world coordinates!
            mujoco.mj_jac(self.model, d, self._jacp, self._jacr, pinch_pos, arm.link6_body_id)
            Jp = self._jacp[:, arm.dof_adr]  # (3, 6)

            if target_rot is not None:
                e_rot = rotmat_error(target_rot, R_cur)
                rot_err_norm = float(np.linalg.norm(e_rot))
                if pos_err_norm < pos_tol and rot_err_norm < rot_tol:
                    break
                Jr = self._jacr[:, arm.dof_adr]  # (3, 6)
                J = np.vstack([pos_weight * Jp, rot_weight * Jr])  # (6, 6)
                err = np.concatenate([pos_weight * e_pos, rot_weight * e_rot])
            else:
                if pos_err_norm < pos_tol:
                    break
                J = pos_weight * Jp  # (3, 6)
                err = pos_weight * e_pos

            # Damped least-squares: dq = J^T (J J^T + lambda^2 I)^-1 err
            JJt = J @ J.T + (damping**2) * np.eye(J.shape[0], dtype=np.float64)
            J_pinv = J.T @ np.linalg.solve(JJt, np.eye(J.shape[0], dtype=np.float64))
            dq_task = J_pinv @ err

            # Nullspace posture attraction toward arm.init_q to prevent elbow flips
            N = np.eye(6, dtype=np.float64) - J_pinv @ J
            dq_null = nullspace_gain * (N @ (arm.init_q - q))

            dq = dq_task + dq_null
            max_abs = float(np.max(np.abs(dq)))
            if max_abs > max_step_rad:
                dq *= max_step_rad / max_abs
            q = np.clip(q + dq, arm.jnt_low, arm.jnt_high)

        # Final error check
        d.qpos[arm.qpos_adr] = q
        mujoco.mj_kinematics(self.model, d)
        pinch_pos, _ = self.get_pinch_pose(d, side)
        pos_err_norm = float(np.linalg.norm(target_pos - pinch_pos))
        return q, pos_err_norm
