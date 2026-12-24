"""Massively Parallel GPU MuJoCo Warp (MJWarp) OmniReset Environment for all 5 ABC-130K Tasks.

Runs 1,024-4,096 parallel simulation worlds directly on NVIDIA GPU (Colab L4/A100/H100)
with zero-copy PyTorch tensor interop (`wp.to_torch`), faithfully implementing OmniReset
(Yin et al., ICLR 2026, arXiv:2603.15789v3):

  - 10 Hz relative Cartesian EE delta control via exact batched analytical GPU Jacobian DLS
  - Binary open/close gripper (App. A.3.3)
  - Stage-1 simplified dynamics (sim_dt = 1/120 s, 12 substeps/step; App. A.3.4 & A.3.9)
  - Exact Eq. 1 + App. A.1 fixed task-agnostic reward across all 5 tasks
  - 5-frame actor obs stack (275D) + asymmetric privileged critic obs (77D) (App. A.3.9)
  - Broad unordered Uniform(D_R U D_NO U D_G U D_NG) resets on GPU (Sec. 3.2, NO curriculum)
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import mujoco
import numpy as np
import torch

from env.base_yam_env import GRIPPER_MAX_OPEN, TABLE_SURFACE_Z
from env.omnireset_env import (
    ACTOR_FRAME_DIM,
    ALL5_TASKS,
    CART_POS_SCALE,
    CART_ROT_SCALE,
    CRITIC_OBS_DIM,
    HISTORY_LEN,
    LAMBDA_ABNORMAL,
    LAMBDA_ACT,
    LAMBDA_DIST,
    LAMBDA_RATE,
    LAMBDA_REACH,
    LAMBDA_SUCCESS,
    LAMBDA_VEL,
    MAX_DQ_PER_10HZ_STEP,
    RESET_FAMILIES,
    TASK_MAX_STEPS_10HZ,
    TIP_OFFSET_LOCAL,
    OmniResetEnv,
)


def _quat_wxyz_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Convert MuJoCo `(w, x, y, z)` quaternions of shape `(..., 4)` to `(..., 3, 3)` rotation matrices."""
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-8)
    w, x, y, z = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    r1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    r2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def _alloc_mjw_data(mjw: Any, mj_model: mujoco.MjModel, mj_data: mujoco.MjData, n_envs: int, nconmax_per_world: int, njmax_per_world: int) -> Any:
    """Create batched MuJoCo Warp Data compatible with both PyPI and GitHub `mujoco_warp` signatures."""
    fn = getattr(mjw, "put_data", None) or getattr(mjw, "make_data")
    sig = inspect.signature(fn)
    params = sig.parameters

    kwargs: dict[str, Any] = {}
    if "nworld" in params:
        kwargs["nworld"] = int(n_envs)
    if "nconmax" in params:
        # In mujoco_warp >= 0.1, nconmax is total across worlds; in older versions per-world.
        # Pass n_envs * nconmax_per_world if naconmax isn't present, capped safely.
        kwargs["nconmax"] = int(nconmax_per_world)
    if "naconmax" in params:
        kwargs["naconmax"] = int(n_envs * nconmax_per_world)
    if "njmax" in params:
        kwargs["njmax"] = int(njmax_per_world)

    if fn is getattr(mjw, "put_data", None):
        return fn(mj_model, mj_data, **kwargs)
    return fn(mj_model, **kwargs)


class MJWarpOmniResetVecEnv:
    """GPU-vectorized paper-faithful OmniReset environment backed by `mujoco_warp`."""

    def __init__(
        self,
        task_name: str,
        *,
        n_envs: int = 1024,
        simplified_dynamics: bool = True,
        bank_size_per_family: int = 128,
        device: str = "cuda:0",
        seed: int = 0,
    ) -> None:
        import mujoco_warp as mjw
        import warp as wp

        wp.init()
        self.mjw = mjw
        self.wp = wp
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.simplified_dynamics = bool(simplified_dynamics)

        # Build CPU reference env ONCE to extract XML model, handles, and offline Uniform(D) reset bank
        ref = OmniResetEnv(
            task_name,
            reset_mode="omnireset",
            simplified_dynamics=simplified_dynamics,
            bank_size_per_family=bank_size_per_family,
        )
        self.short_task = ref.short_task
        self.canonical_task = ref.canonical_task
        self.max_episode_steps = ref.max_episode_steps
        self.substeps = int(ref.base_env.config.control_decimation)
        self.actor_obs_dim = ref.actor_obs_dim
        self.critic_obs_dim = ref.critic_obs_dim
        self.action_dim = 14

        mj_model = ref.model
        mj_data = ref.data
        base = ref.base_env

        # Joint, actuator, site, and body index tensors on GPU
        self.left_jids = torch.tensor(base._left_arm_jnt_ids, dtype=torch.long, device=self.device)
        self.right_jids = torch.tensor(base._right_arm_jnt_ids, dtype=torch.long, device=self.device)
        self.left_qpos_adr = torch.tensor(base._left_arm_qpos_adr, dtype=torch.long, device=self.device)
        self.right_qpos_adr = torch.tensor(base._right_arm_qpos_adr, dtype=torch.long, device=self.device)
        self.left_dof_adr = torch.tensor(base._left_arm_dof_adr, dtype=torch.long, device=self.device)
        self.right_dof_adr = torch.tensor(base._right_arm_dof_adr, dtype=torch.long, device=self.device)
        self.left_finger_qpos_0 = int(base._left_finger_qpos_adr[0])
        self.right_finger_qpos_0 = int(base._right_finger_qpos_adr[0])
        self.left_finger_dof_0 = int(base._left_finger_dof_adr[0])
        self.right_finger_dof_0 = int(base._right_finger_dof_adr[0])
        self.left_site_id = int(base._left_grasp_site_id)
        self.right_site_id = int(base._right_grasp_site_id)

        self.left_jlow = torch.tensor(ref._left_jlow, dtype=torch.float32, device=self.device)
        self.left_jhigh = torch.tensor(ref._left_jhigh, dtype=torch.float32, device=self.device)
        self.right_jlow = torch.tensor(ref._right_jlow, dtype=torch.float32, device=self.device)
        self.right_jhigh = torch.tensor(ref._right_jhigh, dtype=torch.float32, device=self.device)

        self.tip_offset = torch.tensor(TIP_OFFSET_LOCAL, dtype=torch.float32, device=self.device)
        self.rot_scale = torch.tensor(CART_ROT_SCALE, dtype=torch.float32, device=self.device)
        self.eye6 = torch.eye(6, dtype=torch.float32, device=self.device)

        # Target object & goal geometry handles (exact match to CPU `evaluate_task`)
        self.target_body_id = ref.get_target_body_id()
        t_jnt = int(mj_model.body_jntadr[self.target_body_id])
        self.target_dof_adr = int(mj_model.jnt_dofadr[t_jnt]) if t_jnt >= 0 else -1
        self._setup_task_gpu_handles(base, ref)

        # Upload broad offline Uniform(D_R U D_NO U D_G U D_NG) reset bank to GPU once
        bank = ref.get_or_build_reset_bank()
        self.family_banks: dict[str, dict[str, torch.Tensor]] = {}
        all_qpos, all_qvel, all_ctrl, all_lifted = [], [], [], []
        for fam in RESET_FAMILIES:
            snaps = bank[fam]
            qp = torch.tensor(np.stack([s.qpos for s in snaps]), dtype=torch.float32, device=self.device)
            qv = torch.tensor(np.stack([s.qvel for s in snaps]), dtype=torch.float32, device=self.device)
            ct = torch.tensor(np.stack([s.ctrl for s in snaps]), dtype=torch.float32, device=self.device)
            el = torch.tensor([1.0 if s.ever_lifted else 0.0 for s in snaps], dtype=torch.float32, device=self.device)
            self.family_banks[fam] = {"qpos": qp, "qvel": qv, "ctrl": ct, "ever_lifted": el}
            all_qpos.append(qp)
            all_qvel.append(qv)
            all_ctrl.append(ct)
            all_lifted.append(el)

        self.uniform_bank = {
            "qpos": torch.cat(all_qpos, dim=0),
            "qvel": torch.cat(all_qvel, dim=0),
            "ctrl": torch.cat(all_ctrl, dim=0),
            "ever_lifted": torch.cat(all_lifted, dim=0),
        }
        # Exact nominal tabletop start (single state for strict deterministic eval)
        nom = bank["start"][0]
        self.nominal_start = {
            "qpos": torch.tensor(nom.qpos, dtype=torch.float32, device=self.device),
            "qvel": torch.tensor(nom.qvel, dtype=torch.float32, device=self.device),
            "ctrl": torch.tensor(nom.ctrl, dtype=torch.float32, device=self.device),
        }

        # Allocate MuJoCo Warp model & batched data on GPU with generous contact headroom
        mujoco.mj_forward(mj_model, mj_data)
        ncon_pw = max(320, int(mj_data.ncon * 3.5) + 192)
        nj_pw = max(1536, int(mj_data.nefc * 3.0) + 1024)
        with wp.ScopedDevice(str(self.device)):
            self.m = mjw.put_model(mj_model)
            if hasattr(self.m.opt, "warn_overflow"):
                self.m.opt.warn_overflow = 0
            self.d = _alloc_mjw_data(mjw, mj_model, mj_data, self.n_envs, ncon_pw, nj_pw)
            mjw.forward(self.m, self.d)

        # Zero-copy PyTorch tensor views over Warp GPU buffers
        self.qpos_t = wp.to_torch(self.d.qpos)            # (N, nq)
        self.qvel_t = wp.to_torch(self.d.qvel)            # (N, nv)
        self.ctrl_t = wp.to_torch(self.d.ctrl)            # (N, nu)
        self.xpos_t = wp.to_torch(self.d.xpos)            # (N, nbody, 3)
        self.xipos_t = wp.to_torch(self.d.xipos)          # (N, nbody, 3)
        self.xmat_t = wp.to_torch(self.d.xmat) if hasattr(self.d, "xmat") else None
        self.xquat_t = wp.to_torch(self.d.xquat) if hasattr(self.d, "xquat") else None
        self.site_xpos_t = wp.to_torch(self.d.site_xpos)  # (N, nsite, 3)
        self.site_xmat_t = wp.to_torch(self.d.site_xmat) if hasattr(self.d, "site_xmat") else None
        self.site_xquat_t = wp.to_torch(self.d.site_xquat) if hasattr(self.d, "site_xquat") else None
        self.xanchor_t = wp.to_torch(self.d.xanchor)      # (N, njnt, 3)
        self.xaxis_t = wp.to_torch(self.d.xaxis)          # (N, njnt, 3)

        # Runtime episode buffers on GPU
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(seed)
        self.step_counts = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)
        self.ever_lifted = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
        self.ever_succeeded = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
        self.prev_action = torch.zeros((self.n_envs, 14), dtype=torch.float32, device=self.device)
        self.obs_history = torch.zeros((self.n_envs, HISTORY_LEN, ACTOR_FRAME_DIM), dtype=torch.float32, device=self.device)

        ref.close()

    def _setup_task_gpu_handles(self, base: Any, ref: OmniResetEnv) -> None:
        t = self.short_task
        if t == "bottles":
            self.use_xipos = False
            self.bin_body_id = int(base._bin_body_id)
            self.bin_inner_r = float(base._bin_inner_radius)
            self.bin_floor_z = float(base._bin_floor_z)
            self.bin_rim_z = float(base._bin_rim_z)
            self.clear_r = 0.085
        elif t == "lego_sorting":
            self.use_xipos = True
            self.bin_body_ids = [int(base._bin_body_ids[c]) for c in ("red", "yellow", "blue")]
            self.red_goal_site_id = int(base._goal_site_ids["red"])
            self.red_goal_half = torch.tensor(base._goal_half_extents["red"], dtype=torch.float32, device=self.device)
            self.clear_r = 0.065
        elif t == "dishrack":
            self.use_xipos = True
            self.rack_body_id = int(base._rack_body_id)
            self.rack_half_x = float(base._rack_half_x)
            self.rack_half_y = float(base._rack_half_y)
            self.rack_min_z = float(base._rack_min_world_z)
            self.rack_max_local_z = float(base._rack_max_local_z)
            self.clear_r = 0.115
        elif t == "mug_flip":
            self.use_xipos = False
            self.other_mug_ids = [int(base._mug_body_ids[m]) for m in ("mug_2", "mug_3", "mug_4")]
            self.other_mug_init = torch.tensor(
                np.stack([ref._init_mug_ref[m] for m in ("mug_2", "mug_3", "mug_4")]),
                dtype=torch.float32,
                device=self.device,
            )  # (3, 3)
            self.mug_max_rest_z = float(base._rest_height + 0.03)
            self.mug_goal_pos = torch.tensor([0.55, -0.24, 0.796], dtype=torch.float32, device=self.device)
            self.clear_r = 0.095
        else:  # sweep
            self.use_xipos = True
            self.bin_body_id = int(base._bin_body_id)
            self.bin_inner_r = float(base._bin_inner_radius)
            self.bin_floor_y = float(base._bin_floor_y)
            self.bin_rim_y = float(base._bin_rim_y)
            self.clear_r = 0.075

    def _xmat_3x3(self, body_id: int) -> torch.Tensor:
        if self.xmat_t is not None:
            return self.xmat_t[:, body_id].reshape(self.n_envs, 3, 3)
        assert self.xquat_t is not None
        return _quat_wxyz_to_mat(self.xquat_t[:, body_id])

    def _site_xmat_3x3(self, site_id: int) -> torch.Tensor:
        if self.site_xmat_t is not None:
            return self.site_xmat_t[:, site_id].reshape(self.n_envs, 3, 3)
        assert self.site_xquat_t is not None
        return _quat_wxyz_to_mat(self.site_xquat_t[:, site_id])

    def _get_arm_q_and_qd(self) -> tuple[torch.Tensor, torch.Tensor]:
        ql = self.qpos_t[:, self.left_qpos_adr]
        gl = (self.qpos_t[:, self.left_finger_qpos_0 : self.left_finger_qpos_0 + 1] / GRIPPER_MAX_OPEN).clamp(0.0, 1.0)
        qr = self.qpos_t[:, self.right_qpos_adr]
        gr = (self.qpos_t[:, self.right_finger_qpos_0 : self.right_finger_qpos_0 + 1] / GRIPPER_MAX_OPEN).clamp(0.0, 1.0)
        arm_q = torch.cat([ql, gl, qr, gr], dim=-1)  # (N, 14)

        qdl = self.qvel_t[:, self.left_dof_adr]
        gdl = self.qvel_t[:, self.left_finger_dof_0 : self.left_finger_dof_0 + 1] / GRIPPER_MAX_OPEN
        qdr = self.qvel_t[:, self.right_dof_adr]
        gdr = self.qvel_t[:, self.right_finger_dof_0 : self.right_finger_dof_0 + 1] / GRIPPER_MAX_OPEN
        arm_qd = torch.cat([qdl, gdl, qdr, gdr], dim=-1)  # (N, 14)
        return arm_q, arm_qd

    def _get_tips(self) -> tuple[torch.Tensor, torch.Tensor]:
        Rl = self._site_xmat_3x3(self.left_site_id)
        Rr = self._site_xmat_3x3(self.right_site_id)
        tip_l = self.site_xpos_t[:, self.left_site_id] + torch.einsum("nij,j->ni", Rl, self.tip_offset)
        tip_r = self.site_xpos_t[:, self.right_site_id] + torch.einsum("nij,j->ni", Rr, self.tip_offset)
        return tip_l, tip_r

    def _get_target_goal_and_theta(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obj_p = self.xipos_t[:, self.target_body_id] if self.use_xipos else self.xpos_t[:, self.target_body_id]
        R = self._xmat_3x3(self.target_body_id)
        obj_x = R[:, :, 0]
        obj_z = R[:, :, 2]

        if self.short_task == "bottles":
            goal_p = self.xpos_t[:, self.bin_body_id].clone()
            goal_p[:, 2] = 0.86
            theta_err = torch.zeros(self.n_envs, dtype=torch.float32, device=self.device)
        elif self.short_task == "lego_sorting":
            goal_p = self.site_xpos_t[:, self.red_goal_site_id]
            theta_err = torch.zeros(self.n_envs, dtype=torch.float32, device=self.device)
        elif self.short_task == "dishrack":
            rack = self.xpos_t[:, self.rack_body_id]
            goal_p = torch.stack([rack[:, 0] - 0.06, rack[:, 1] - 0.0225, rack[:, 2] + 0.10], dim=-1)
            theta_err = obj_z[:, 2].abs() * (0.5 * math.pi)
        elif self.short_task == "mug_flip":
            goal_p = self.mug_goal_pos.unsqueeze(0).expand(self.n_envs, 3)
            theta_err = torch.acos(obj_z[:, 2].clamp(-1.0, 1.0))
        else:  # sweep
            bin_p = self.xpos_t[:, self.bin_body_id]
            goal_p = torch.stack([bin_p[:, 0], bin_p[:, 1], torch.full_like(bin_p[:, 2], 0.86)], dim=-1)
            theta_err = torch.zeros(self.n_envs, dtype=torch.float32, device=self.device)
        return obj_p, obj_x, obj_z, goal_p, theta_err

    def _compute_success_and_exploit(
        self,
        arm_q: torch.Tensor,
        tip_l: torch.Tensor,
        tip_r: torch.Tensor,
        obj_p: torch.Tensor,
        obj_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_l = torch.linalg.norm(tip_l - obj_p, dim=-1)
        d_r = torch.linalg.norm(tip_r - obj_p, dim=-1)
        # Released iff neither closed gripper is overlapping the target object (0.88 > 54mm bottle width!)
        released = ((arm_q[:, 6] > 0.88) | (d_l > self.clear_r)) & ((arm_q[:, 13] > 0.88) | (d_r > self.clear_r))

        # Lift tracking (for mug_flip anti-cheat & critic feature)
        held_near = ((arm_q[:, 6] < 0.65) & (d_l < self.clear_r + 0.02)) | ((arm_q[:, 13] < 0.65) & (d_r < self.clear_r + 0.02))
        self.ever_lifted = self.ever_lifted | (held_near & (obj_p[:, 2] > TABLE_SURFACE_Z + 0.08))

        if self.short_task == "bottles":
            bin_p = self.xpos_t[:, self.bin_body_id]
            bin_R = self._xmat_3x3(self.bin_body_id)
            upright = bin_R[:, 2, 2] > 0.5
            exploit = ~upright
            com = self.xipos_t[:, self.target_body_id]
            rel = torch.einsum("nji,nj->ni", bin_R, com - bin_p)
            radial = torch.hypot(rel[:, 0], rel[:, 1])
            in_bin = upright & (radial <= self.bin_inner_r) & (rel[:, 2] >= self.bin_floor_z - 0.005) & (rel[:, 2] <= self.bin_rim_z)
            succ = in_bin & released & (~exploit)
        elif self.short_task == "lego_sorting":
            upright = torch.ones(self.n_envs, dtype=torch.bool, device=self.device)
            for bid in self.bin_body_ids:
                upright = upright & (self._xmat_3x3(bid)[:, 2, 2] > 0.5)
            exploit = ~upright
            sp = self.site_xpos_t[:, self.red_goal_site_id]
            sR = self._site_xmat_3x3(self.red_goal_site_id)
            rel = torch.einsum("nji,nj->ni", sR, obj_p - sp)
            in_obb = (rel.abs() <= self.red_goal_half.unsqueeze(0)).all(dim=-1)
            succ = upright & in_obb & released & (~exploit)
        elif self.short_task == "dishrack":
            rack_p = self.xpos_t[:, self.rack_body_id]
            rack_R = self._xmat_3x3(self.rack_body_id)
            upright = rack_R[:, 2, 2] > 0.7
            exploit = ~upright
            rel = torch.einsum("nji,nj->ni", rack_R, obj_p - rack_p)
            in_xy = (rel[:, 0].abs() <= self.rack_half_x) & (rel[:, 1].abs() <= self.rack_half_y)
            h_ok = (obj_p[:, 2] >= self.rack_min_z) & (rel[:, 2] <= self.rack_max_local_z)
            vert_ok = obj_z[:, 2].abs() <= 0.55
            succ = upright & in_xy & h_ok & vert_ok & released & (~exploit)
        elif self.short_task == "mug_flip":
            exploit = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
            for idx, bid in enumerate(self.other_mug_ids):
                z_dot = self._xmat_3x3(bid)[:, 2, 2]
                disp = torch.linalg.norm(self.xpos_t[:, bid] - self.other_mug_init[idx].unsqueeze(0), dim=-1)
                exploit = exploit | (z_dot > -0.50) | (disp > 0.06)
            upright = (obj_z[:, 2] >= 0.95) & (obj_p[:, 2] >= TABLE_SURFACE_Z) & (obj_p[:, 2] <= self.mug_max_rest_z)
            succ = upright & released & self.ever_lifted & (~exploit)
        else:  # sweep
            bin_p = self.xpos_t[:, self.bin_body_id]
            bin_R = self._xmat_3x3(self.bin_body_id)
            upright = bin_R[:, 2, 1] > 0.5
            exploit = ~upright
            rel = torch.einsum("nji,nj->ni", bin_R, obj_p - bin_p)
            radial = torch.hypot(rel[:, 0], rel[:, 2])
            in_bin = upright & (radial <= self.bin_inner_r) & (rel[:, 1] >= self.bin_floor_y - 0.005) & (rel[:, 1] <= self.bin_rim_y)
            succ = in_bin & released & (~exploit)

        # Also guard against NaN physics divergence as abnormal state
        nan_bad = ~torch.isfinite(self.qpos_t).all(dim=-1)
        exploit = exploit | nan_bad
        succ = succ & (~nan_bad)
        return succ, exploit

    def _build_obs(self, reset_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        arm_q, arm_qd = self._get_arm_q_and_qd()
        tip_l, tip_r = self._get_tips()
        obj_p, obj_x, obj_z, goal_p, _ = self._get_target_goal_and_theta()

        frame = torch.cat(
            [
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
                self.prev_action,
            ],
            dim=-1,
        )  # (N, 55)
        frame = torch.nan_to_num(frame, nan=0.0, posinf=10.0, neginf=-10.0)

        if reset_mask is None:
            # Roll history left and insert newest frame
            self.obs_history = torch.roll(self.obs_history, shifts=-1, dims=1)
            self.obs_history[:, -1, :] = frame
        else:
            # Roll non-reset envs, fill all 5 frames for reset envs
            rolled = torch.roll(self.obs_history, shifts=-1, dims=1)
            rolled[:, -1, :] = frame
            filled = frame.unsqueeze(1).expand(-1, HISTORY_LEN, -1)
            self.obs_history = torch.where(reset_mask.view(-1, 1, 1), filled, rolled)

        actor_obs = self.obs_history.reshape(self.n_envs, self.actor_obs_dim)

        if self.target_dof_adr >= 0:
            obj_vel = self.qvel_t[:, self.target_dof_adr : self.target_dof_adr + 6].clamp(-5.0, 5.0)
        else:
            obj_vel = torch.zeros((self.n_envs, 6), dtype=torch.float32, device=self.device)
        frac_left = ((self.max_episode_steps - self.step_counts).clamp(min=0).float() / float(self.max_episode_steps)).unsqueeze(-1)
        critic_obs = torch.cat(
            [
                frame,
                arm_qd.clamp(-10.0, 10.0),
                obj_vel,
                self.ever_lifted.float().unsqueeze(-1),
                frac_left,
            ],
            dim=-1,
        )  # (N, 77)
        critic_obs = torch.nan_to_num(critic_obs, nan=0.0, posinf=10.0, neginf=-10.0)
        return actor_obs, critic_obs

    def reset_envs(
        self,
        env_ids: torch.Tensor | None = None,
        *,
        mode: str = "omnireset",
        stagger_steps: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset specified worlds (or all worlds) from Uniform(D) or a specific family on GPU."""
        if env_ids is None:
            env_ids = torch.arange(self.n_envs, dtype=torch.long, device=self.device)
            reset_mask = torch.ones(self.n_envs, dtype=torch.bool, device=self.device)
        else:
            if env_ids.numel() == 0:
                return self.obs_history.reshape(self.n_envs, self.actor_obs_dim), self._build_obs(
                    torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
                )[1]
            reset_mask = torch.zeros(self.n_envs, dtype=torch.bool, device=self.device)
            reset_mask[env_ids] = True

        m = env_ids.numel()
        if mode == "eval":
            self.qpos_t[env_ids] = self.nominal_start["qpos"].unsqueeze(0).expand(m, -1)
            self.qvel_t[env_ids] = self.nominal_start["qvel"].unsqueeze(0).expand(m, -1)
            self.ctrl_t[env_ids] = self.nominal_start["ctrl"].unsqueeze(0).expand(m, -1)
            self.ever_lifted[env_ids] = False
        else:
            src = self.uniform_bank if mode == "omnireset" else self.family_banks[mode]
            bank_n = src["qpos"].shape[0]
            idxs = torch.randint(0, bank_n, (m,), generator=self.rng, device=self.device)
            self.qpos_t[env_ids] = src["qpos"][idxs]
            self.qvel_t[env_ids] = src["qvel"][idxs]
            self.ctrl_t[env_ids] = src["ctrl"][idxs]
            self.ever_lifted[env_ids] = src["ever_lifted"][idxs] > 0.5

        if stagger_steps:
            self.step_counts[env_ids] = torch.randint(
                0, max(1, self.max_episode_steps // 2), (m,), generator=self.rng, device=self.device
            )
        else:
            self.step_counts[env_ids] = 0
        self.ever_succeeded[env_ids] = False
        self.prev_action[env_ids] = 0.0

        with self.wp.ScopedDevice(str(self.device)):
            self.mjw.forward(self.m, self.d)

        return self._build_obs(reset_mask=reset_mask)

    def _batched_cart_to_dq(
        self, jids: torch.Tensor, tip_pos: torch.Tensor, dx_6d: torch.Tensor, damping: float = 0.05
    ) -> torch.Tensor:
        """Exact batched analytical geometric Jacobian DLS on GPU for all `n_envs` worlds."""
        p_j = self.xanchor_t[:, jids, :]  # (N, 6, 3)
        a_j = self.xaxis_t[:, jids, :]    # (N, 6, 3)
        r = tip_pos.unsqueeze(1) - p_j    # (N, 6, 3)
        Jp = torch.cross(a_j, r, dim=-1).transpose(1, 2)  # (N, 3, 6)
        Jr = a_j.transpose(1, 2)                          # (N, 3, 6)
        J = torch.cat([Jp, Jr], dim=1)                    # (N, 6, 6)
        JJt = torch.bmm(J, J.transpose(1, 2)) + (damping**2) * self.eye6.unsqueeze(0)
        sol = torch.linalg.solve(JJt, dx_6d.unsqueeze(-1))
        dq = torch.bmm(J.transpose(1, 2), sol).squeeze(-1)
        return dq.clamp(-MAX_DQ_PER_10HZ_STEP, MAX_DQ_PER_10HZ_STEP)

    def step(
        self, action: torch.Tensor, *, auto_reset_mode: str | None = "omnireset"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        act = action.clamp(-1.0, 1.0)
        self.step_counts += 1

        # 10 Hz relative Cartesian EE deltas -> exact GPU analytical DLS joint targets + binary gripper
        tip_l, tip_r = self._get_tips()
        dx_l = torch.cat([act[:, 0:3] * CART_POS_SCALE, act[:, 3:6] * self.rot_scale], dim=-1)
        dx_r = torch.cat([act[:, 7:10] * CART_POS_SCALE, act[:, 10:13] * self.rot_scale], dim=-1)
        dq_l = self._batched_cart_to_dq(self.left_jids, tip_l, dx_l)
        dq_r = self._batched_cart_to_dq(self.right_jids, tip_r, dx_r)

        arm_q_pre, _ = self._get_arm_q_and_qd()
        prev_ctrl = self.ctrl_t.clone()
        next_ctrl = prev_ctrl.clone()
        next_ctrl[:, 0:6] = (arm_q_pre[:, 0:6] + dq_l).clamp(self.left_jlow, self.left_jhigh)
        next_ctrl[:, 6:7] = 0.5 * (act[:, 6:7] + 1.0) * GRIPPER_MAX_OPEN
        next_ctrl[:, 7:13] = (arm_q_pre[:, 7:13] + dq_r).clamp(self.right_jlow, self.right_jhigh)
        next_ctrl[:, 13:14] = 0.5 * (act[:, 13:14] + 1.0) * GRIPPER_MAX_OPEN

        # Smooth linear ramp across 12 substeps @ 120 Hz = 0.10 s (zero impulse jerk -> rock-solid grasp!)
        with self.wp.ScopedDevice(str(self.device)):
            for k in range(1, self.substeps + 1):
                u = float(k) / float(self.substeps)
                self.ctrl_t[:, 0:6] = (1.0 - u) * prev_ctrl[:, 0:6] + u * next_ctrl[:, 0:6]
                self.ctrl_t[:, 7:13] = (1.0 - u) * prev_ctrl[:, 7:13] + u * next_ctrl[:, 7:13]
                self.ctrl_t[:, 6:7] = next_ctrl[:, 6:7]
                self.ctrl_t[:, 13:14] = next_ctrl[:, 13:14]
                self.mjw.step(self.m, self.d)

        arm_q, arm_qd = self._get_arm_q_and_qd()
        tip_l, tip_r = self._get_tips()
        obj_p, _obj_x, obj_z, goal_p, theta_err = self._get_target_goal_and_theta()
        clean_succ, exploit = self._compute_success_and_exploit(arm_q, tip_l, tip_r, obj_p, obj_z)
        self.ever_succeeded = self.ever_succeeded | clean_succ

        # Exact OmniReset Eq. 1 + App. A.1 fixed task-agnostic reward
        d_ee_obj = torch.minimum(
            torch.linalg.norm(tip_l - obj_p, dim=-1),
            torch.linalg.norm(tip_r - obj_p, dim=-1),
        )
        d_obj_goal = torch.linalg.norm(obj_p - goal_p, dim=-1)
        arm_jnt_qd = torch.cat([arm_qd[:, 0:6], arm_qd[:, 7:13]], dim=-1).clamp(-10.0, 10.0)
        r_reach = LAMBDA_REACH * (1.0 - torch.tanh(d_ee_obj / 0.12))
        if self.short_task in ("dishrack", "mug_flip"):
            r_dist = LAMBDA_DIST * 0.5 * (torch.exp(-d_obj_goal / 0.15) + torch.exp(-theta_err / 0.60))
        else:
            r_dist = LAMBDA_DIST * torch.exp(-d_obj_goal / 0.15)
        r_smooth = (
            -LAMBDA_ACT * (act**2).sum(dim=-1)
            - LAMBDA_RATE * ((act - self.prev_action) ** 2).sum(dim=-1)
            - LAMBDA_VEL * (arm_jnt_qd**2).sum(dim=-1)
        )
        r_term = -LAMBDA_ABNORMAL * exploit.float()
        r_success = LAMBDA_SUCCESS * clean_succ.float()
        reward = torch.nan_to_num(r_success + r_reach + r_dist + r_smooth + r_term, nan=0.0, posinf=5.0, neginf=-100.0)

        self.prev_action = act.clone()
        terminated = exploit
        truncated = (~terminated) & (self.step_counts >= self.max_episode_steps)
        dones = terminated | truncated

        info = {
            "clean_success": clean_succ,
            "ever_succeeded": self.ever_succeeded.clone(),
            "exploit": exploit,
            "terminated": terminated,
            "truncated": truncated,
        }

        if auto_reset_mode is not None and dones.any():
            done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            actor_obs, critic_obs = self.reset_envs(done_ids, mode=auto_reset_mode, stagger_steps=False)
        else:
            actor_obs, critic_obs = self._build_obs(reset_mask=None)

        return actor_obs, critic_obs, reward, dones, info
