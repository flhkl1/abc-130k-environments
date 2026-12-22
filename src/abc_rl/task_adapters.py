"""Per-task adapters for the 5 ABC-130K MuJoCo RL environments.

Each adapter sits directly on top of the official ``abc_sim`` MuJoCo scene and official
``abc_sim.task_eval`` evaluator, providing:
  1. Compact object-centric target extraction (next unfinished object + goal pose).
  2. Automatic bimanual arm assignment + center-table relay when object & bin span sides.
  3. Dense multi-stage reward shaping anchored to official ``abc_sim`` task milestones.
  4. OmniReset-style diverse initial-state sampling (training only; strictly disabled in eval).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from abc_rl.kinematics import TABLE_Z, ArmSide, YAMKinematics, top_down_rotmat

SUPPORTED_TASKS: tuple[str, ...] = (
    "put_plastic_bottles_in_bin",
    "turn_mug_right_side_up",
    "sort_lego_blocks",
    "sort_nuts_and_bolts",
    "sweep_away_paper_scraps_from_table",
)

# Published ABC-DiT-XL (25k-step BC) reference results from `abc/abc_sim/README.md`
PUBLISHED_ABC_DIT_REFS: dict[str, dict[str, Any]] = {
    "put_plastic_bottles_in_bin": {
        "success_rate": 0.925,  # 19/20 and 18/20
        "mean_max_progress": 0.97,
        "notes": "ABC-DiT-XL 20k finetune on sim_224 (2-6 bottles, 236 chunks)",
    },
    "turn_mug_right_side_up": {
        "success_rate": None,
        "mean_max_progress": None,
        "notes": "In 200k multi-task DiT parent; per-task v3 table not published",
    },
    "sort_lego_blocks": {
        "success_rate": 0.025,  # 0/20 and 1/20 at 400 chunks
        "mean_max_progress": 0.745,
        "notes": "ABC-DiT-XL 25k finetune at 400 chunks (9-27 blocks)",
    },
    "sort_nuts_and_bolts": {
        "success_rate": 0.0,  # 0/20 and 0/20
        "mean_max_progress": 0.10,
        "notes": "ABC-DiT-XL 25k finetune at 236 chunks (16-40 parts)",
    },
    "sweep_away_paper_scraps_from_table": {
        "success_rate": 0.075,  # 2/20 and 1/20
        "mean_max_progress": 0.20,
        "notes": "ABC-DiT-XL 25k finetune at 236 chunks (2-4 scraps)",
    },
}


@dataclass
class TargetState:
    """Canonical description of the active manipulation sub-target at the current step."""

    obj_name: str
    obj_body_id: int
    obj_qpos_adr: int
    obj_pos: np.ndarray        # (3,) grasp center in world coords
    obj_axis: np.ndarray       # (3,) principal orientation axis (bottle axis or mug up vector)
    obj_vel: np.ndarray        # (3,) linear velocity
    goal_pos: np.ndarray       # (3,) target drop/place position (above bin or rest tray)
    final_goal_pos: np.ndarray # (3,) true final bin/goal position
    is_handoff: bool           # True if routing via central staging point for bimanual handoff
    arm: ArmSide               # Assigned arm ('left' or 'right')
    desired_pitch: float       # Recommended grasp pitch tilt
    desired_spin: float        # Recommended jaw alignment spin
    grasp_z_offset: float      # Vertical offset from obj_pos to pinch center for grasp
    lift_clearance_z: float    # Target lift z to clear bin rims / flip cleanly
    drop_xy_radius: float      # Horizontal release tolerance around goal_pos
    completed_count: int
    total_count: int
    is_mug_flip: bool = False
    mug_upright_z: float = 1.0
    mug_rest_z: float = 0.80


def _as_list(val: Any) -> list[Any]:
    """Safely undo `TaskEvalResult.to_info(squeeze=True)` on 1-element lists/strings/scalars."""
    if val is None:
        return []
    if isinstance(val, (str, bytes, bool, int, float, np.generic)):
        return [val]
    return list(val)


def _body_world_vel(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> np.ndarray:
    vel6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, vel6, 0)
    return vel6[3:6].copy()


def _choose_arm_and_goal(
    obj_pos: np.ndarray,
    final_goal_pos: np.ndarray,
    prev_arm: ArmSide | None = None,
) -> tuple[ArmSide, np.ndarray, bool]:
    """Select active YAM arm and insert central bimanual relay if object & bin are on opposite sides.

    Verified against real ABC-130K trajectories:
      - Left arm comfortably covers y in [-0.12, +0.52]
      - Right arm comfortably covers y in [-0.52, +0.12]
    """
    # Small hysteresis avoids arm thrashing right near y = 0.
    if prev_arm == "left" and obj_pos[1] >= -0.06:
        arm: ArmSide = "left"
    elif prev_arm == "right" and obj_pos[1] <= 0.06:
        arm = "right"
    else:
        arm = "left" if obj_pos[1] >= 0.0 else "right"

    # Check if the final goal is out of comfortable single-arm reach across the midline.
    # Place relay clearly across y=0 (±0.09) so the receiving arm immediately takes over!
    if arm == "left" and final_goal_pos[1] < -0.16:
        relay = np.array([0.52, -0.09, TABLE_Z + 0.06], dtype=np.float64)
        return arm, relay, True
    if arm == "right" and final_goal_pos[1] > 0.16:
        relay = np.array([0.52, 0.09, TABLE_Z + 0.06], dtype=np.float64)
        return arm, relay, True
    return arm, final_goal_pos.copy(), False


def _canonical_spin_perp_to_xy(axis_xy: np.ndarray) -> float:
    """Compute wrist_spin in [-pi/2, pi/2] that aligns gripper jaws perpendicular to `axis_xy`."""
    ax, ay = float(axis_xy[0]), float(axis_xy[1])
    if abs(ax) < 1e-6 and abs(ay) < 1e-6:
        return 0.0
    spin = float(np.arctan2(-ay, ax))
    while spin > np.pi / 2:
        spin -= np.pi
    while spin < -np.pi / 2:
        spin += np.pi
    return spin


class BaseTaskAdapter:
    """Abstract adapter interface shared across all 5 ABC-130K tasks."""

    task_name: str
    default_max_steps: int = 200  # at 10 Hz (= 20 s = 600 frames at 30 Hz)
    default_pitch: float = -0.50
    uses_custom_reset: bool = False

    def __init__(self, benchmark_tier: str = "standard") -> None:
        self.benchmark_tier = benchmark_tier
        self._prev_completed: int = 0
        self._prev_wrong: int = 0
        self._prev_dist_ee_obj: float | None = None
        self._prev_dist_obj_goal: float | None = None
        self._prev_arm: ArmSide | None = None
        self._active_obj_name: str | None = None
        self._locked_obj_name: str | None = None
        self._handoff_rewarded: set[str] = set()
        self._prev_potential: float | None = None

    def prepare_sim(self, env: Any) -> None:
        """Optional one-time scene preparation (e.g., filtering compact XML once)."""
        pass

    def reset_request(self, rng: np.random.Generator, eval_mode: bool) -> dict[str, Any]:
        """Return randomization request dict passed to `abc_sim` reset()."""
        raise NotImplementedError

    def post_reset_configure(self, env: Any, rng: np.random.Generator, eval_mode: bool) -> None:
        """Optional scene adjustment immediately after `abc_sim` reset() (e.g. parking excess parts)."""
        self._prev_completed = 0
        self._prev_wrong = 0
        self._prev_dist_ee_obj = None
        self._prev_dist_obj_goal = None
        self._prev_arm = None
        self._active_obj_name = None
        self._locked_obj_name = None
        self._handoff_rewarded = set()
        self._prev_potential = None

    def get_target_state(self, env: Any, eval_info: dict[str, Any]) -> TargetState:
        """Return canonical active target state for observations & reward shaping."""
        raise NotImplementedError

    def apply_omnireset(
        self,
        env: Any,
        kin: YAMKinematics,
        rng: np.random.Generator,
        mode: int,
    ) -> tuple[ArmSide, np.ndarray, float, float, float] | None:
        """Apply OmniReset diverse initial state (mode 1 = pre-grasp, mode 2 = mid-task).

        Returns `(arm, ee_target_pos, pitch, spin, grip)` to sync controller targets, or None.
        """
        eval_res = env.evaluate_task()
        eval_info = eval_res.to_info(squeeze=True) if eval_res is not None else {}
        tgt = self.get_target_state(env, eval_info)
        arm = tgt.arm
        arm_idx = kin.arms[arm]

        if mode == 1:
            # Pre-grasp hover cleanly 3–7 cm above the active target object, jaws open & aligned.
            hover = tgt.obj_pos.copy()
            hover[0] += float(rng.uniform(-0.025, 0.025))
            hover[1] += float(rng.uniform(-0.025, 0.025))
            hover[2] = max(TABLE_Z + 0.045, tgt.obj_pos[2] + float(rng.uniform(0.035, 0.08)))
            pitch = tgt.desired_pitch
            spin = tgt.desired_spin + float(rng.uniform(-0.15, 0.15))
            rot = top_down_rotmat(pitch_tilt=pitch, wrist_spin=spin)
            q_sol, _ = kin.solve_ik(arm, hover, rot, q_init=arm_idx.init_q, max_iters=35, rot_weight=0.22)
            env.data.qpos[arm_idx.qpos_adr] = q_sol
            env.data.qpos[arm_idx.finger_left_qpos] = 0.0475
            env.data.qpos[arm_idx.finger_right_qpos] = -0.0475
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            # Let arm settle cleanly for 3 substeps
            act = env.get_state().copy()
            act[arm_idx.policy_slice] = q_sol
            act[arm_idx.gripper_policy_idx] = 1.0
            for _ in range(3):
                env._step_single(act)
            p_now, _ = kin.get_pinch_pose(env.data, arm)
            return arm, p_now, pitch, spin, 1.0

        if mode == 2:
            # Mid-task transport reset: place active arm & object cleanly between grasp and goal bin!
            frac = float(rng.uniform(0.25, 0.95))
            start_lift = np.array([tgt.obj_pos[0], tgt.obj_pos[1], tgt.lift_clearance_z], dtype=np.float64)
            end_hover = np.array(
                [
                    tgt.goal_pos[0] + float(rng.uniform(-0.03, 0.03)),
                    tgt.goal_pos[1] + float(rng.uniform(-0.03, 0.03)),
                    max(tgt.lift_clearance_z, tgt.goal_pos[2] + 0.04),
                ],
                dtype=np.float64,
            )
            ee_pos = (1.0 - frac) * start_lift + frac * end_hover
            pitch = tgt.desired_pitch
            spin = tgt.desired_spin
            rot = top_down_rotmat(pitch_tilt=pitch, wrist_spin=spin)
            q_sol, err = kin.solve_ik(arm, ee_pos, rot, q_init=arm_idx.init_q, max_iters=35, rot_weight=0.20)
            if err > 0.04:
                return None

            env.data.qpos[arm_idx.qpos_adr] = q_sol
            # Start gripper slightly open around object, then close cleanly so MuJoCo holds it physically!
            env.data.qpos[arm_idx.finger_left_qpos] = 0.042
            env.data.qpos[arm_idx.finger_right_qpos] = -0.042
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)

            p_pinch, _ = kin.get_pinch_pose(env.data, arm)
            # Place the object's grasp center right at the pinch midpoint (compensating COM offset).
            obj_shift = p_pinch - tgt.obj_pos
            qadr = tgt.obj_qpos_adr
            env.data.qpos[qadr : qadr + 3] = env.data.qpos[qadr : qadr + 3] + obj_shift
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)

            # Close gripper for 6 substeps so contact force genuinely secures the object.
            act = env.get_state().copy()
            act[arm_idx.policy_slice] = q_sol
            act[arm_idx.gripper_policy_idx] = 0.0
            for _ in range(6):
                env._step_single(act)
            p_now, _ = kin.get_pinch_pose(env.data, arm)
            return arm, p_now, pitch, spin, 0.0

        return None

    def compute_reward(
        self,
        env: Any,
        kin: YAMKinematics,
        tgt: TargetState,
        eval_info: dict[str, Any],
        action: np.ndarray,
        is_grasped: bool,
        grip_open: float,
        cur_spin: float,
        steps_remaining: int = 0,
    ) -> tuple[float, dict[str, float]]:
        """Termination-invariant monotonic stage reward (strictly prefers fast completion!)."""
        ee_pos, _ = kin.get_pinch_pose(env.data, tgt.arm)
        grasp_pt = tgt.obj_pos + np.array([0.0, 0.0, tgt.grasp_z_offset], dtype=np.float64)
        dist_ee_obj = float(np.linalg.norm(ee_pos - grasp_pt))
        dist_obj_goal = float(np.linalg.norm(tgt.obj_pos - tgt.goal_pos))
        xy_obj_goal = float(np.linalg.norm(tgt.obj_pos[:2] - tgt.goal_pos[:2]))
        obj_lift = float(max(0.0, tgt.obj_pos[2] - TABLE_Z))

        if self._active_obj_name != tgt.obj_name:
            self._active_obj_name = tgt.obj_name

        # Stage 1 (Reach & orient jaws): penalize closed-fist approach so jaws stay open until encircling object!
        open_approach_gate = 1.0 if (is_grasped or dist_ee_obj < 0.055 or obj_lift > 0.03) else (0.35 + 0.65 * grip_open)
        r_reach = 0.60 * open_approach_gate * (1.0 - float(np.tanh(5.0 * dist_ee_obj)))
        spin_err = abs(np.arctan2(np.sin(tgt.desired_spin - cur_spin), np.cos(tgt.desired_spin - cur_spin)))
        r_align = 0.15 * (1.0 - spin_err / np.pi) if dist_ee_obj < 0.16 else 0.0

        # Stage 2 (Firm grasp + LIFT — table-hugging gives only 0.25, lifting gives +2.75!)
        grip_closed = grip_open < 0.65
        near_obj = dist_ee_obj < 0.06
        held = is_grasped or (near_obj and grip_closed and obj_lift > 0.025)
        lift_target = max(0.08, tgt.lift_clearance_z - TABLE_Z)
        lift_frac = float(np.clip(obj_lift / lift_target, 0.0, 1.0))

        r_grasp = 0.25 if held else (0.10 if (near_obj and grip_closed) else 0.0)
        r_lift = 2.50 * lift_frac if (held or obj_lift > 0.03) else 0.0

        # Stage 3 (Transport toward goal — ONLY rewarded when genuinely lifted!)
        lift_gate = float(np.clip((obj_lift - 0.025) / 0.055, 0.0, 1.0))
        r_transport = (
            4.00 * lift_gate * (1.0 - float(np.tanh(3.5 * dist_obj_goal)))
            if (held or obj_lift > 0.035)
            else 0.0
        )

        # Stage 4 (Open gripper when cleanly over bin rim!)
        over_goal = xy_obj_goal < tgt.drop_xy_radius and tgt.obj_pos[2] >= tgt.goal_pos[2] - 0.06
        r_release = 2.00 * grip_open if over_goal else 0.0

        # Stage 5 (Official abc_sim milestones & termination-invariant full-success payout!)
        completed = int(tgt.completed_count)
        delta_completed = max(0, completed - self._prev_completed)
        r_milestone = 50.0 * float(delta_completed)
        if (
            not tgt.is_handoff
            and tgt.obj_name not in self._handoff_rewarded
            and self._prev_arm is not None
            and self._prev_arm != tgt.arm
        ):
            self._handoff_rewarded.add(tgt.obj_name)
            r_milestone += 15.0

        wrong = int(eval_info.get("num_wrong_bin", 0))
        delta_wrong = max(0, wrong - self._prev_wrong)
        r_wrong = -20.0 * float(delta_wrong)

        task_success = bool(eval_info.get("success", False))
        r_success = (8.0 * float(steps_remaining) + 60.0) if task_success else 0.0

        r_smooth = -0.02 * float(np.sum(action[:5] ** 2))

        self._prev_completed = max(self._prev_completed, completed)
        self._prev_wrong = wrong
        self._prev_arm = tgt.arm

        # Scale by 0.1 so per-step reward is O(0.1..1.0) — ideal for SAC Q-networks!
        total = 0.1 * (
            r_reach + r_align + r_grasp + r_lift + r_transport + r_release + r_milestone + r_wrong + r_success + r_smooth
        )
        terms = {
            "r_reach": r_reach,
            "r_grasp": r_grasp,
            "r_lift": r_lift,
            "r_transport": r_transport,
            "r_release": r_release,
            "r_milestone": r_milestone,
            "r_success": r_success,
            "dist_ee_obj": dist_ee_obj,
            "dist_obj_goal": dist_obj_goal,
        }
        return float(total), terms


class PutBottlesAdapter(BaseTaskAdapter):
    """Task 1: `put_plastic_bottles_in_bin` (2 bottles standard / 2-6 full tier)."""

    task_name = "put_plastic_bottles_in_bin"
    default_max_steps = 220

    def reset_request(self, rng: np.random.Generator, eval_mode: bool) -> dict[str, Any]:
        if self.benchmark_tier == "full_clutter" and eval_mode:
            return {"randomize_variants": False, "randomize_scales": False}
        return {
            "bottle_count": 2,
            "randomize_variants": False,
            "randomize_scales": False,
        }

    def get_target_state(self, env: Any, eval_info: dict[str, Any]) -> TargetState:
        model, data = env.model, env.data
        bin_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bin_container")
        bin_pos = data.xpos[bin_bid].copy()
        final_goal = np.array([bin_pos[0], bin_pos[1], bin_pos[2] + 0.20], dtype=np.float64)

        bottle_names = _as_list(eval_info.get("bottle_names"))
        in_bin_mask = _as_list(eval_info.get("bottle_in_bin_mask")) or [False] * len(bottle_names)
        raw_offsets = eval_info.get("bottle_center_offsets")
        if raw_offsets is None:
            offsets = np.zeros((len(bottle_names), 3), dtype=np.float64)
        else:
            offsets = np.asarray(raw_offsets, dtype=np.float64).reshape(len(bottle_names), 3)

        # Pick first unfinished bottle (preferring nearest to bin/center for crisp sequencing)
        candidates = []
        for idx, bname in enumerate(bottle_names):
            done = bool(in_bin_mask[idx]) if idx < len(in_bin_mask) else False
            if not done:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
                R = data.xmat[bid].reshape(3, 3)
                com = data.xpos[bid] + R @ offsets[idx]
                candidates.append((float(np.linalg.norm(com[:2] - bin_pos[:2])), idx, bname, bid, com, R))
        if not candidates:
            # All done — return bottle 0
            idx = 0
            bname = bottle_names[0]
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            R = data.xmat[bid].reshape(3, 3)
            com = data.xpos[bid] + R @ offsets[0]
            self._locked_obj_name = bname
        else:
            locked = [c for c in candidates if c[2] == self._locked_obj_name]
            if locked:
                _, idx, bname, bid, com, R = locked[0]
            else:
                candidates.sort(key=lambda x: x[0])
                _, idx, bname, bid, com, R = candidates[0]
                self._locked_obj_name = bname

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_joint")
        qadr = int(model.jnt_qposadr[jid])
        axis = R[:, 2].copy()
        spin = _canonical_spin_perp_to_xy(axis[:2])
        arm, eff_goal, is_handoff = _choose_arm_and_goal(com, final_goal, self._prev_arm)
        if is_handoff:
            eff_goal[2] = TABLE_Z + 0.06

        return TargetState(
            obj_name=bname,
            obj_body_id=bid,
            obj_qpos_adr=qadr,
            obj_pos=com,
            obj_axis=axis,
            obj_vel=_body_world_vel(model, data, bid),
            goal_pos=eff_goal,
            final_goal_pos=final_goal,
            is_handoff=is_handoff,
            arm=arm,
            desired_pitch=-0.50,
            desired_spin=spin,
            grasp_z_offset=0.0,
            lift_clearance_z=bin_pos[2] + 0.24,
            drop_xy_radius=0.075,
            completed_count=int(eval_info.get("num_bottles_in_bin", 0)),
            total_count=max(1, len(bottle_names)),
        )


class MugFlipAdapter(BaseTaskAdapter):
    """Task 2: `turn_mug_right_side_up` — contact-rich 180-deg reorientation."""

    task_name = "turn_mug_right_side_up"
    default_max_steps = 220
    default_pitch = -1.20

    def __init__(self, benchmark_tier: str = "standard") -> None:
        super().__init__(benchmark_tier=benchmark_tier)
        self._best_up_z: float = -1.0
        self._crossed_sideways: bool = False
        self._crossed_upright: bool = False
        self._rest_z_map: dict[str, float] = {}

    def reset_request(self, rng: np.random.Generator, eval_mode: bool) -> dict[str, Any]:
        count = 2 if (self.benchmark_tier == "full_clutter" and eval_mode) else 1
        return {
            "mug_count": count,
            "randomize_variants": False,
            "randomize_scales": False,
        }

    def post_reset_configure(self, env: Any, rng: np.random.Generator, eval_mode: bool) -> None:
        super().post_reset_configure(env, rng, eval_mode)
        self._best_up_z = -1.0
        self._crossed_sideways = False
        self._crossed_upright = False
        self._rest_z_map = {}
        ev = env.evaluate_task().to_info(squeeze=True)
        for mname in _as_list(ev.get("mug_names")):
            bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, mname)
            self._rest_z_map[mname] = float(env.data.xpos[bid][2])

    def get_target_state(self, env: Any, eval_info: dict[str, Any]) -> TargetState:
        model, data = env.model, env.data
        mug_names = _as_list(eval_info.get("mug_names")) or ["mug_1"]
        upright_mask = _as_list(eval_info.get("mug_upright_mask")) or [False] * len(mug_names)
        target_name = mug_names[0]
        for idx, mname in enumerate(mug_names):
            if not (bool(upright_mask[idx]) if idx < len(upright_mask) else False):
                target_name = mname
                break

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_name)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{target_name}_jnt")
        qadr = int(model.jnt_qposadr[jid])
        pos = data.xpos[bid].copy()
        R = data.xmat[bid].reshape(3, 3)
        up_vec = R[:, 2].copy()
        up_z = float(up_vec[2])
        rest_z = self._rest_z_map.get(target_name, 0.803)
        arm: ArmSide = "left" if pos[1] >= 0.0 else "right"

        # Goal is placing the mug cleanly right-side-up on the tray near its current spot
        goal_pos = np.array([np.clip(pos[0], 0.45, 0.78), np.clip(pos[1], -0.35, 0.35), rest_z], dtype=np.float64)
        desired_pitch = -0.10 if up_z > 0.6 else -1.25

        return TargetState(
            obj_name=target_name,
            obj_body_id=bid,
            obj_qpos_adr=qadr,
            obj_pos=pos,
            obj_axis=up_vec,
            obj_vel=_body_world_vel(model, data, bid),
            goal_pos=goal_pos,
            final_goal_pos=goal_pos,
            is_handoff=False,
            arm=arm,
            desired_pitch=desired_pitch,
            desired_spin=0.0,
            grasp_z_offset=0.0,
            lift_clearance_z=rest_z + 0.15,
            drop_xy_radius=0.10,
            completed_count=int(eval_info.get("num_upright_mugs", 0)),
            total_count=max(1, len(mug_names)),
            is_mug_flip=True,
            mug_upright_z=up_z,
            mug_rest_z=rest_z,
        )

    def apply_omnireset(
        self,
        env: Any,
        kin: YAMKinematics,
        rng: np.random.Generator,
        mode: int,
    ) -> tuple[ArmSide, np.ndarray, float, float, float] | None:
        ev = env.evaluate_task().to_info(squeeze=True)
        tgt = self.get_target_state(env, ev)
        arm = tgt.arm
        arm_idx = kin.arms[arm]

        if mode == 1:
            # Pre-grasp at pitch=-1.25 right above upside-down (or sideways!) mug
            if rng.random() < 0.5:
                # Start mug sideways (up_z ≈ 0) so PPO directly practices the second 90-deg flip to upright!
                qadr = tgt.obj_qpos_adr
                env.data.qpos[qadr + 3 : qadr + 7] = np.array([0.7071, 0.0, 0.7071, 0.0], dtype=np.float64)
                env.data.qvel[:] = 0.0
                mujoco.mj_forward(env.model, env.data)
                self._best_up_z = 0.0
                self._crossed_sideways = True
            hover = env.data.xpos[tgt.obj_body_id].copy() + np.array([0.0, 0.0, float(rng.uniform(0.05, 0.11))])
            pitch = -1.25
            rot = top_down_rotmat(pitch_tilt=pitch, wrist_spin=0.0)
            q_sol, _ = kin.solve_ik(arm, hover, rot, q_init=arm_idx.init_q, max_iters=35, rot_weight=0.28)
            env.data.qpos[arm_idx.qpos_adr] = q_sol
            env.data.qpos[arm_idx.finger_left_qpos] = 0.0475
            env.data.qpos[arm_idx.finger_right_qpos] = -0.0475
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            p_now, _ = kin.get_pinch_pose(env.data, arm)
            return arm, p_now, pitch, 0.0, 1.0

        if mode == 2:
            # Mid-flip reset: mug held in air near upright (up_z ≈ +0.7..+1.0), ready to set down & release!
            pitch = float(rng.uniform(-0.35, -0.08))
            lift_pos = tgt.obj_pos.copy()
            lift_pos[2] = tgt.mug_rest_z + float(rng.uniform(0.04, 0.12))
            rot = top_down_rotmat(pitch_tilt=pitch, wrist_spin=0.0)
            q_sol, err = kin.solve_ik(arm, lift_pos, rot, q_init=arm_idx.init_q, max_iters=35, rot_weight=0.30)
            if err > 0.04:
                return None
            env.data.qpos[arm_idx.qpos_adr] = q_sol
            env.data.qpos[arm_idx.finger_left_qpos] = 0.042
            env.data.qpos[arm_idx.finger_right_qpos] = -0.042
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)

            p_pinch, _ = kin.get_pinch_pose(env.data, arm)
            qadr = tgt.obj_qpos_adr
            env.data.qpos[qadr : qadr + 3] = p_pinch
            # Upright quaternion with small random tilt
            tilt = float(rng.uniform(-0.25, 0.25))
            env.data.qpos[qadr + 3 : qadr + 7] = np.array([np.cos(tilt / 2), 0.0, np.sin(tilt / 2), 0.0])
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            self._best_up_z = float(np.cos(tilt))
            self._crossed_sideways = True

            act = env.get_state().copy()
            act[arm_idx.policy_slice] = q_sol
            act[arm_idx.gripper_policy_idx] = 0.0
            for _ in range(5):
                env._step_single(act)
            p_now, _ = kin.get_pinch_pose(env.data, arm)
            return arm, p_now, pitch, 0.0, 0.0

        return None

    def compute_reward(
        self,
        env: Any,
        kin: YAMKinematics,
        tgt: TargetState,
        eval_info: dict[str, Any],
        action: np.ndarray,
        is_grasped: bool,
        grip_open: float,
        cur_spin: float,
        steps_remaining: int = 0,
    ) -> tuple[float, dict[str, float]]:
        ee_pos, _ = kin.get_pinch_pose(env.data, tgt.arm)
        dist_ee_obj = float(np.linalg.norm(ee_pos - tgt.obj_pos))
        up_z = float(tgt.mug_upright_z)
        lift = float(max(0.0, tgt.obj_pos[2] - tgt.mug_rest_z))
        upright_frac = 0.5 * (up_z + 1.0)  # [0, 1]

        if self._active_obj_name != tgt.obj_name:
            self._active_obj_name = tgt.obj_name
            self._best_up_z = up_z
            self._crossed_sideways = up_z > -0.15
            self._crossed_upright = up_z > 0.85

        delta_up = max(0.0, up_z - self._best_up_z)
        self._best_up_z = max(self._best_up_z, up_z)

        r_milestone = 0.0
        if not self._crossed_sideways and up_z > -0.15:
            self._crossed_sideways = True
            r_milestone += 25.0
        if not self._crossed_upright and up_z > 0.85:
            self._crossed_upright = True
            r_milestone += 35.0

        if up_z < 0.88:
            open_gate = 1.0 if (is_grasped or dist_ee_obj < 0.065 or lift > 0.03) else (0.35 + 0.65 * grip_open)
            r_reach = 0.60 * open_gate * (1.0 - float(np.tanh(5.0 * dist_ee_obj)))
            near = dist_ee_obj < 0.065
            r_grasp = 0.30 if (is_grasped or (near and grip_open < 0.65)) else 0.0
            r_lift = 1.80 * float(np.clip(lift / 0.12, 0.0, 1.0)) if (is_grasped or near) else 0.0
            r_orient = 4.50 * upright_frac + 18.0 * delta_up
            r_setdown = 0.0
        else:
            r_reach = 0.60
            r_grasp = 0.0
            r_lift = 0.0
            r_orient = 4.50
            r_setdown = 2.50 * (1.0 - float(np.tanh(18.0 * lift))) + (1.50 * grip_open if lift < 0.035 else 0.0)

        completed = int(tgt.completed_count)
        delta_completed = max(0, completed - self._prev_completed)
        r_milestone += 50.0 * float(delta_completed)
        self._prev_completed = max(self._prev_completed, completed)

        task_success = bool(eval_info.get("success", False))
        r_success = (9.0 * float(steps_remaining) + 60.0) if task_success else 0.0
        r_smooth = -0.02 * float(np.sum(action[:5] ** 2))
        self._prev_arm = tgt.arm

        total = 0.1 * (r_reach + r_grasp + r_lift + r_orient + r_setdown + r_milestone + r_success + r_smooth)
        return float(total), {
            "r_reach": r_reach,
            "r_orient": r_orient,
            "r_setdown": r_setdown,
            "r_milestone": r_milestone,
            "r_success": r_success,
            "mug_up_z": up_z,
            "mug_lift": lift,
            "dist_ee_obj": dist_ee_obj,
        }


def _randomize_tabletop_free_bodies(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
    bin_specs: list[tuple[str, float, float, float]],
    obj_specs: list[tuple[str, float]],
    *,
    obj_x_range: tuple[float, float] = (0.38, 0.56),
    obj_y_range: tuple[float, float] = (-0.34, 0.34),
    min_clearance: float = 0.06,
) -> None:
    """Fast collision-free pose randomization for bins and tabletop parts without XML reload."""
    # 1. Place bins along x ≈ 0.70 with randomized slot order and small jitter
    bin_ys = [spec[2] for spec in bin_specs]
    rng.shuffle(bin_ys)
    for (jname, bx, _, bz), by in zip(bin_specs, bin_ys):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        adr = int(model.jnt_qposadr[jid])
        yaw = float(rng.uniform(-0.35, 0.35))
        data.qpos[adr : adr + 3] = [
            bx + float(rng.uniform(-0.025, 0.025)),
            by + float(rng.uniform(-0.025, 0.025)),
            bz,
        ]
        data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]

    # 2. Place objects with guaranteed pairwise clearance on the reachable tabletop
    placed_xy: list[np.ndarray] = []
    for jname, oz in obj_specs:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        adr = int(model.jnt_qposadr[jid])
        xy = np.array([0.46, 0.0], dtype=np.float64)
        for _ in range(100):
            cand = np.array(
                [rng.uniform(obj_x_range[0], obj_x_range[1]), rng.uniform(obj_y_range[0], obj_y_range[1])],
                dtype=np.float64,
            )
            if all(float(np.linalg.norm(cand - p)) >= min_clearance for p in placed_xy):
                xy = cand
                break
        placed_xy.append(xy)
        yaw = float(rng.uniform(-np.pi, np.pi))
        data.qpos[adr : adr + 3] = [xy[0], xy[1], oz]
        data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


class LegoSortAdapter(BaseTaskAdapter):
    """Task 3: `sort_lego_blocks` — multi-color bimanual LEGO sorting."""

    task_name = "sort_lego_blocks"
    default_max_steps = 260

    def __init__(self, benchmark_tier: str = "standard") -> None:
        super().__init__(benchmark_tier=benchmark_tier)
        self._active_objects: list[tuple[str, str]] = []  # (body_name, color)
        self.uses_custom_reset = benchmark_tier == "standard"

    def prepare_sim(self, env: Any) -> None:
        if self.benchmark_tier != "standard":
            return
        from abc_sim.randomization.assets.paths import _MODELS_DIR
        from abc_sim.randomization.assets.xml_common import _filter_sorting_scene_xml

        bins = ("red_lego_sorting_bin", "yellow_lego_sorting_bin", "blue_lego_sorting_bin")
        cands = tuple(f"{c}_lego_{i}" for c in ("red", "yellow", "blue") for i in range(1, 10))
        active = ("red_lego_1", "yellow_lego_1", "blue_lego_1")
        base_xml = (_MODELS_DIR / "yam_lego_blocks_sorting_scene.xml").read_text()
        filtered = _filter_sorting_scene_xml(
            base_xml,
            candidate_object_body_names=cands,
            active_object_body_names=active,
            home_body_names=(*bins, *active),
            bin_visual_styles={b: "stackable" for b in bins},
        )
        env.reload_from_xml(filtered)

    def reset_request(self, rng: np.random.Generator, eval_mode: bool) -> dict[str, Any]:
        return {
            "randomize_scales": False,
            "park_inactive": False,
            "bin_visual_style": "stackable",
        }

    def post_reset_configure(self, env: Any, rng: np.random.Generator, eval_mode: bool) -> None:
        super().post_reset_configure(env, rng, eval_mode)
        model, data = env.model, env.data
        ev = env._task_evaluator

        if self.benchmark_tier == "full_clutter" and eval_mode:
            self._active_objects = []
            for color in ("red", "yellow", "blue"):
                for i, name in enumerate(ev.block_names[color]):
                    if bool(ev._active[color][0, i]):
                        self._active_objects.append((name, color))
            return

        # Standard compact 3-block scene (1 red, 1 yellow, 1 blue) — 790 Hz, zero parked bodies!
        _randomize_tabletop_free_bodies(
            model,
            data,
            rng,
            bin_specs=[
                ("red_lego_sorting_bin_joint", 0.70, -0.28, 0.75),
                ("blue_lego_sorting_bin_joint", 0.70, 0.00, 0.75),
                ("yellow_lego_sorting_bin_joint", 0.70, 0.28, 0.75),
            ],
            obj_specs=[
                ("red_lego_1_joint", 0.757),
                ("yellow_lego_1_joint", 0.757),
                ("blue_lego_1_joint", 0.757),
            ],
            obj_x_range=(0.39, 0.56),
            obj_y_range=(-0.34, 0.34),
            min_clearance=0.07,
        )
        self._active_objects = [
            ("red_lego_1", "red"),
            ("yellow_lego_1", "yellow"),
            ("blue_lego_1", "blue"),
        ]
        ev.reset(nworld=1)

    def get_target_state(self, env: Any, eval_info: dict[str, Any]) -> TargetState:
        model, data = env.model, env.data
        ev = env._task_evaluator
        qbatch = np.asarray(data.qpos, dtype=np.float32)[None, :]

        # Find all unfinished active blocks
        candidates = []
        for bname, color in self._active_objects:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            pos = data.xpos[bid].copy()
            inside = bool(ev._inside_bin(pos[None, None, :].astype(np.float32), qbatch, color)[0, 0])
            if not inside:
                bin_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{color}_lego_sorting_bin")
                bin_pos = data.xpos[bin_bid].copy()
                # Prefer blocks on the same side as their target bin first!
                same_side = 0.0 if (pos[1] * bin_pos[1] >= -0.02) else 0.5
                candidates.append((same_side + float(np.linalg.norm(pos[:2] - bin_pos[:2])), bname, color, bid, pos, bin_pos))

        if not candidates:
            bname, color = self._active_objects[0]
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            pos = data.xpos[bid].copy()
            bin_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{color}_lego_sorting_bin")
            bin_pos = data.xpos[bin_bid].copy()
            self._locked_obj_name = bname
        else:
            locked = [c for c in candidates if c[1] == self._locked_obj_name]
            if locked:
                _, bname, color, bid, pos, bin_pos = locked[0]
            else:
                candidates.sort(key=lambda x: x[0])
                _, bname, color, bid, pos, bin_pos = candidates[0]
                self._locked_obj_name = bname

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_joint")
        qadr = int(model.jnt_qposadr[jid])
        final_goal = np.array([bin_pos[0], bin_pos[1], bin_pos[2] + 0.14], dtype=np.float64)
        arm, eff_goal, is_handoff = _choose_arm_and_goal(pos, final_goal, self._prev_arm)
        if is_handoff:
            eff_goal[2] = TABLE_Z + 0.06

        R = data.xmat[bid].reshape(3, 3)
        return TargetState(
            obj_name=bname,
            obj_body_id=bid,
            obj_qpos_adr=qadr,
            obj_pos=pos,
            obj_axis=R[:, 0].copy(),
            obj_vel=_body_world_vel(model, data, bid),
            goal_pos=eff_goal,
            final_goal_pos=final_goal,
            is_handoff=is_handoff,
            arm=arm,
            desired_pitch=-0.48,
            desired_spin=0.0,
            grasp_z_offset=0.004,
            lift_clearance_z=bin_pos[2] + 0.18,
            drop_xy_radius=0.055,
            completed_count=int(eval_info.get("num_correct", 0)),
            total_count=max(1, len(self._active_objects)),
        )


class NutsBoltsSortAdapter(BaseTaskAdapter):
    """Task 4: `sort_nuts_and_bolts` — fine small-object precision sorting."""

    task_name = "sort_nuts_and_bolts"
    default_max_steps = 260

    def __init__(self, benchmark_tier: str = "standard") -> None:
        super().__init__(benchmark_tier=benchmark_tier)
        self._active_objects: list[tuple[str, str]] = []  # (body_name, 'nut'|'bolt')
        self.uses_custom_reset = benchmark_tier == "standard"

    def prepare_sim(self, env: Any) -> None:
        if self.benchmark_tier != "standard":
            return
        from abc_sim.randomization.assets.paths import _MODELS_DIR
        from abc_sim.randomization.assets.xml_common import _filter_sorting_scene_xml

        bins = ("nuts_sorting_bin", "bolts_sorting_bin")
        cands = (
            *(f"nut_{i}" for i in range(1, 21)),
            *(f"bolt_{i}" for i in range(1, 21)),
        )
        active = ("nut_1", "nut_2", "bolt_1", "bolt_2")
        base_xml = (_MODELS_DIR / "yam_nuts_bolts_sorting_scene.xml").read_text()
        filtered = _filter_sorting_scene_xml(
            base_xml,
            candidate_object_body_names=cands,
            active_object_body_names=active,
            home_body_names=(*bins, *active),
            bin_visual_styles={b: "stackable" for b in bins},
        )
        env.reload_from_xml(filtered)

    def reset_request(self, rng: np.random.Generator, eval_mode: bool) -> dict[str, Any]:
        return {
            "randomize_scales": False,
            "park_inactive": False,
            "bin_visual_style": "stackable",
        }

    def post_reset_configure(self, env: Any, rng: np.random.Generator, eval_mode: bool) -> None:
        super().post_reset_configure(env, rng, eval_mode)
        model, data = env.model, env.data
        ev = env._task_evaluator

        if self.benchmark_tier == "full_clutter" and eval_mode:
            self._active_objects = []
            for i, name in enumerate(ev.nut_names):
                if bool(ev._active_nuts[0, i]):
                    self._active_objects.append((name, "nut"))
            for i, name in enumerate(ev.bolt_names):
                if bool(ev._active_bolts[0, i]):
                    self._active_objects.append((name, "bolt"))
            return

        # Standard compact 4-part scene (2 nuts + 2 bolts) — 465 Hz, zero parked QACC warnings!
        _randomize_tabletop_free_bodies(
            model,
            data,
            rng,
            bin_specs=[
                ("nuts_sorting_bin_joint", 0.70, 0.24, 0.75),
                ("bolts_sorting_bin_joint", 0.70, -0.24, 0.75),
            ],
            obj_specs=[
                ("nut_1_joint", 0.756),
                ("nut_2_joint", 0.756),
                ("bolt_1_joint", 0.756),
                ("bolt_2_joint", 0.756),
            ],
            obj_x_range=(0.40, 0.56),
            obj_y_range=(-0.30, 0.30),
            min_clearance=0.065,
        )
        self._active_objects = [
            ("nut_1", "nut"),
            ("nut_2", "nut"),
            ("bolt_1", "bolt"),
            ("bolt_2", "bolt"),
        ]
        ev.reset(nworld=1)

    def get_target_state(self, env: Any, eval_info: dict[str, Any]) -> TargetState:
        model, data = env.model, env.data
        ev = env._task_evaluator
        qbatch = np.asarray(data.qpos, dtype=np.float32)[None, :]

        candidates = []
        for pname, kind in self._active_objects:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pname)
            pos = data.xpos[bid].copy()
            if kind == "nut":
                bin_body = "nuts_sorting_bin"
                inside = bool(
                    ev._inside_bin(
                        pos[None, None, :].astype(np.float32),
                        qbatch,
                        ev._nuts_bin_qpos_addr,
                        ev._nuts_goal_local_center,
                        ev._nuts_goal_size,
                    )[0, 0]
                )
            else:
                bin_body = "bolts_sorting_bin"
                inside = bool(
                    ev._inside_bin(
                        pos[None, None, :].astype(np.float32),
                        qbatch,
                        ev._bolts_bin_qpos_addr,
                        ev._bolts_goal_local_center,
                        ev._bolts_goal_size,
                    )[0, 0]
                )
            if not inside:
                bin_pos = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bin_body)].copy()
                same_side = 0.0 if (pos[1] * bin_pos[1] >= -0.02) else 0.5
                candidates.append((same_side + float(np.linalg.norm(pos[:2] - bin_pos[:2])), pname, kind, bid, pos, bin_pos))

        if not candidates:
            pname, kind = self._active_objects[0]
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pname)
            pos = data.xpos[bid].copy()
            bin_body = "nuts_sorting_bin" if kind == "nut" else "bolts_sorting_bin"
            bin_pos = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bin_body)].copy()
            self._locked_obj_name = pname
        else:
            locked = [c for c in candidates if c[1] == self._locked_obj_name]
            if locked:
                _, pname, kind, bid, pos, bin_pos = locked[0]
            else:
                candidates.sort(key=lambda x: x[0])
                _, pname, kind, bid, pos, bin_pos = candidates[0]
                self._locked_obj_name = pname

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{pname}_joint")
        qadr = int(model.jnt_qposadr[jid])
        final_goal = np.array([bin_pos[0], bin_pos[1], bin_pos[2] + 0.14], dtype=np.float64)
        arm, eff_goal, is_handoff = _choose_arm_and_goal(pos, final_goal, self._prev_arm)
        if is_handoff:
            eff_goal[2] = TABLE_Z + 0.05

        R = data.xmat[bid].reshape(3, 3)
        spin = _canonical_spin_perp_to_xy(R[:2, 0]) if kind == "bolt" else 0.0
        return TargetState(
            obj_name=pname,
            obj_body_id=bid,
            obj_qpos_adr=qadr,
            obj_pos=pos,
            obj_axis=R[:, 0].copy(),
            obj_vel=_body_world_vel(model, data, bid),
            goal_pos=eff_goal,
            final_goal_pos=final_goal,
            is_handoff=is_handoff,
            arm=arm,
            desired_pitch=-0.45,
            desired_spin=spin,
            grasp_z_offset=0.005,  # keeps fingers cleanly at z >= 0.760 above table!
            lift_clearance_z=bin_pos[2] + 0.18,
            drop_xy_radius=0.065,
            completed_count=int(eval_info.get("num_correct", 0)),
            total_count=max(1, len(self._active_objects)),
        )


class SweepScrapsAdapter(BaseTaskAdapter):
    """Task 5: `sweep_away_paper_scraps_from_table` — clear paper scraps into garbage bin."""

    task_name = "sweep_away_paper_scraps_from_table"
    default_max_steps = 240

    def reset_request(self, rng: np.random.Generator, eval_mode: bool) -> dict[str, Any]:
        if self.benchmark_tier == "full_clutter" and eval_mode:
            return {"randomize_scales": False}
        return {"trash_count": 2, "randomize_scales": False}

    def get_target_state(self, env: Any, eval_info: dict[str, Any]) -> TargetState:
        model, data = env.model, env.data
        bin_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bin_container")
        bin_pos = data.xpos[bin_bid].copy()
        final_goal = np.array([bin_pos[0], bin_pos[1], bin_pos[2] + 0.21], dtype=np.float64)

        trash_names = _as_list(eval_info.get("trash_names"))
        active_mask = _as_list(eval_info.get("trash_active_mask"))
        in_bin_mask = _as_list(eval_info.get("trash_in_bin_mask"))

        candidates = []
        active_total = 0
        for idx, tname in enumerate(trash_names):
            is_active = bool(active_mask[idx]) if idx < len(active_mask) else False
            if not is_active:
                continue
            active_total += 1
            in_bin = bool(in_bin_mask[idx]) if idx < len(in_bin_mask) else False
            if not in_bin:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tname)
                pos = data.xpos[bid].copy()
                candidates.append((float(np.linalg.norm(pos[:2] - bin_pos[:2])), tname, bid, pos))

        if not candidates:
            tname = trash_names[0]
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tname)
            pos = data.xpos[bid].copy()
            self._locked_obj_name = tname
        else:
            locked = [c for c in candidates if c[1] == self._locked_obj_name]
            if locked:
                _, tname, bid, pos = locked[0]
            else:
                candidates.sort(key=lambda x: x[0])
                _, tname, bid, pos = candidates[0]
                self._locked_obj_name = tname

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{tname}_jnt")
        qadr = int(model.jnt_qposadr[jid])
        arm, eff_goal, is_handoff = _choose_arm_and_goal(pos, final_goal, self._prev_arm)
        if is_handoff:
            eff_goal[2] = TABLE_Z + 0.06

        R = data.xmat[bid].reshape(3, 3)
        return TargetState(
            obj_name=tname,
            obj_body_id=bid,
            obj_qpos_adr=qadr,
            obj_pos=pos,
            obj_axis=R[:, 2].copy(),
            obj_vel=_body_world_vel(model, data, bid),
            goal_pos=eff_goal,
            final_goal_pos=final_goal,
            is_handoff=is_handoff,
            arm=arm,
            desired_pitch=-0.52,
            desired_spin=0.0,
            grasp_z_offset=0.002,
            lift_clearance_z=bin_pos[2] + 0.24,
            drop_xy_radius=0.065,
            completed_count=int(eval_info.get("num_scraps_in_bin", 0)),
            total_count=max(1, active_total),
        )


def make_task_adapter(task_name: str, benchmark_tier: str = "standard") -> BaseTaskAdapter:
    mapping = {
        "put_plastic_bottles_in_bin": PutBottlesAdapter,
        "turn_mug_right_side_up": MugFlipAdapter,
        "sort_lego_blocks": LegoSortAdapter,
        "sort_nuts_and_bolts": NutsBoltsSortAdapter,
        "sweep_away_paper_scraps_from_table": SweepScrapsAdapter,
    }
    if task_name not in mapping:
        raise ValueError(f"Unknown RL task {task_name!r}; expected one of {tuple(mapping)}")
    return mapping[task_name](benchmark_tier=benchmark_tier)
