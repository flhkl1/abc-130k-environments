#!/usr/bin/env python3
"""Phase 1: Contact-Anchored Open-Loop Object-Interaction Replay Audit.

Directly tests whether recorded ABC-130K actions produce credible state transitions
around object interaction (pinch -> gripper stall -> lift -> transport -> bin drop)
using strictly local `data/episodes/*/states_actions.bin` (no physical YAM arm,
no feedback cheating).

Protocol:
  1. Extract tabletop grasp-lift-release cycles purely from recorded kinematics &
     gripper stall signatures across all 4 `real_put` and 2 `sim_put` episodes.
  2. For each cycle, reset the simulated arm to the exact recorded `state[t_start]`
     (0.5 s pre-grasp, gripper open), spawn a single bottle resting on the tabletop
     beneath the real FK finger-pad midpoint at `t_grasp` (oriented perpendicular to
     the jaw closing axis), and place the bin under the release pose (clear of the
     approach path).
  3. Replay recorded `actions[t]` strictly OPEN-LOOP through MuJoCo and compare:
       - Default XML layout (no reconstructed objects -> reproduces Gate-1 0% contact)
       - Uncalibrated Baseline XML (29.41 Hz, default gains/lag, r=27 mm)
       - Gate-1 Calibrated theta* (30.00 Hz, r=27 mm)
       - Gate-1 Calibrated theta* + stall-matched bottle radius (separates geometry
         size mismatch from dynamics/contact mismatch)
       - Contact-physics sensitivity sweep (mass, friction, gripper_kp compliance)
       - Pose-uncertainty fragility sweep (+/-1, +/-2, +/-3 cm XY perturbations)

Outputs:
  - results/object_interaction_audit.json
  - results/object_interaction_audit.png
  - results/object_interaction_report.md
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.abc_bottles_env import (
    ABCBottlesEnv,
    GRIPPER_MAX_OPEN,
    SimPhysicsConfig,
    TABLE_SURFACE_Z,
)
from env.stage1_rl_wrapper import (
    CALIBRATED_ACTION_DELAY_STEPS,
    CALIBRATED_ACTION_LPF_ALPHA,
    CALIBRATED_ARM_GRAVCOMP,
    CALIBRATED_ARM_KP,
    CALIBRATED_ARM_KV,
    CALIBRATED_CONTROL_DECIMATION,
    CALIBRATED_PHYSICS_DT,
)

EPISODES_DIR = REPO_ROOT / "data" / "episodes"
RESULTS_DIR = REPO_ROOT / "results"
GRIPPER_FULL_OPEN_MM = GRIPPER_MAX_OPEN * 2.0 * 1000.0  # 95.0 mm
ARM_INDICES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
TIP_OFFSET_LOCAL = np.array([0.044, 0.0, -0.0049], dtype=np.float64)

PUT_EPISODE_SPECS: list[dict[str, str]] = [
    {"episode_id": "episode_65b962d1-cebc-469a-8827-99b19d2fdb95", "label": "65b9", "domain": "real_put", "split": "train"},
    {"episode_id": "episode_182286a1-c86f-4c2c-836e-615430f8ac25", "label": "1822", "domain": "real_put", "split": "train"},
    {"episode_id": "episode_c23c6368-ca82-4a91-babc-6a0ed7650ff9", "label": "c23c*", "domain": "real_put", "split": "val"},
    {"episode_id": "episode_63d58f2b-eb63-4410-831a-18acf1aa411c", "label": "63d5*", "domain": "real_put", "split": "val"},
    {"episode_id": "episode_019e1f82-29d3-7f81-9a24-3bad900219d8", "label": "019e1", "domain": "sim_put", "split": "sim_ref"},
    {"episode_id": "episode_019e226b-cea3-76b7-8a5f-32e10945914c", "label": "019e2", "domain": "sim_put", "split": "sim_ref"},
]


@dataclass
class GraspCycle:
    cycle_id: str
    episode_id: str
    label: str
    domain: str
    split: str
    side: str  # "left" or "right"
    grip_idx: int
    t_grasp: int
    t_release: int
    t_start: int
    t_end: int
    pad_grasp_pos: np.ndarray
    pad_release_pos: np.ndarray
    jaw_axis_world: np.ndarray
    approach_axis_world: np.ndarray
    bottle_axis_xy: np.ndarray
    stall_median_mm: float
    cmd_median_mm: float
    lift_dz_m: float
    h_above_table_m: float


def make_baseline_cfg() -> SimPhysicsConfig:
    return SimPhysicsConfig(
        physics_dt=0.002,
        control_decimation=17,
        arm_gravcomp=1.0,
        action_delay_steps=0.0,
        action_lpf_alpha=1.0,
        randomize=False,
    )


def make_calibrated_cfg(
    gripper_kp: float | None = None,
    gripper_kv: float | None = None,
) -> SimPhysicsConfig:
    return SimPhysicsConfig(
        physics_dt=CALIBRATED_PHYSICS_DT,
        control_decimation=CALIBRATED_CONTROL_DECIMATION,
        arm_kp=CALIBRATED_ARM_KP,
        arm_kv=CALIBRATED_ARM_KV,
        gripper_kp=gripper_kp,
        gripper_kv=gripper_kv,
        arm_gravcomp=CALIBRATED_ARM_GRAVCOMP,
        action_delay_steps=CALIBRATED_ACTION_DELAY_STEPS,
        action_lpf_alpha=CALIBRATED_ACTION_LPF_ALPHA,
        randomize=False,
    )


def load_episodes() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for spec in PUT_EPISODE_SPECS:
        ep_dir = EPISODES_DIR / spec["episode_id"]
        meta = json.loads((ep_dir / "episode_metadata.json").read_text(encoding="utf-8"))
        arr = np.fromfile(ep_dir / "states_actions.bin", dtype=np.float64).reshape(-1, 28)
        data[spec["episode_id"]] = {
            **spec,
            "meta": meta,
            "states": arr[:, :14].copy(),
            "actions": arr[:, 14:].copy(),
            "num_steps": int(arr.shape[0]),
        }
    return data


def extract_grasp_cycles(
    episodes: dict[str, dict[str, Any]],
    fk_env: ABCBottlesEnv,
    *,
    lead_steps: int = 15,
    tail_steps: int = 20,
) -> tuple[list[GraspCycle], list[dict[str, Any]]]:
    """Extract tabletop grasp-lift-release cycles purely from recorded kinematics."""
    accepted: list[GraspCycle] = []
    excluded: list[dict[str, Any]] = []

    for spec in PUT_EPISODE_SPECS:
        ep = episodes[spec["episode_id"]]
        s, a = ep["states"], ep["actions"]
        T = ep["num_steps"]

        for side, g_idx in (("left", 6), ("right", 13)):
            stall = (a[:, g_idx] < 0.65) & ((s[:, g_idx] - a[:, g_idx]) > 0.12)
            diff = np.diff(np.concatenate(([0], stall.astype(int), [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]

            seg_num = 0
            for st, en in zip(starts, ends):
                st_i, en_i = int(st), int(en)
                dur = en_i - st_i
                if dur < 8:
                    continue

                t_g = min(st_i + 2, en_i - 1)
                t_r = en_i - 1
                fk_g = fk_env.compute_fk_tcp(s[t_g])
                fk_r = fk_env.compute_fk_tcp(s[t_r])

                R_g = fk_g[f"{side}_mat"]
                p_g = fk_g[f"{side}_pos"] + R_g @ TIP_OFFSET_LOCAL
                R_r = fk_r[f"{side}_mat"]
                p_r = fk_r[f"{side}_pos"] + R_r @ TIP_OFFSET_LOCAL

                h_tbl = float(p_g[2] - TABLE_SURFACE_Z)
                dz = float(p_r[2] - p_g[2])
                stall_med = float(np.median(s[st_i:en_i, g_idx]) * GRIPPER_FULL_OPEN_MM)
                cmd_med = float(np.median(a[st_i:en_i, g_idx]) * GRIPPER_FULL_OPEN_MM)

                # Tabletop pick-and-lift filter: resting near table, sustained grasp, lifted
                if dur < 15 or h_tbl > 0.095 or dz < 0.12:
                    excluded.append(
                        {
                            "episode_id": spec["episode_id"],
                            "label": spec["label"],
                            "domain": spec["domain"],
                            "side": side,
                            "t_grasp": st_i,
                            "t_release": en_i,
                            "duration": dur,
                            "h_above_table_m": round(h_tbl, 4),
                            "lift_dz_m": round(dz, 4),
                            "stall_median_mm": round(stall_med, 2),
                            "reason": "short_or_not_tabletop_lift",
                        }
                    )
                    continue

                seg_num += 1
                jaw_w = R_g[:, 1].copy()
                jaw_xy = np.array([jaw_w[0], jaw_w[1], 0.0], dtype=np.float64)
                jaw_norm = float(np.linalg.norm(jaw_xy))
                if jaw_norm < 1e-6:
                    jaw_xy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                else:
                    jaw_xy /= jaw_norm
                # Horizontal bottle axis perpendicular to jaw closing direction
                bottle_axis = np.array([-jaw_xy[1], jaw_xy[0], 0.0], dtype=np.float64)

                t_start = max(0, st_i - lead_steps)
                t_end = min(T - 1, en_i + tail_steps)
                accepted.append(
                    GraspCycle(
                        cycle_id=f"{spec['label']}_{side[0].upper()}{seg_num}_{st_i}",
                        episode_id=spec["episode_id"],
                        label=spec["label"],
                        domain=spec["domain"],
                        split=spec["split"],
                        side=side,
                        grip_idx=g_idx,
                        t_grasp=st_i,
                        t_release=en_i,
                        t_start=t_start,
                        t_end=t_end,
                        pad_grasp_pos=p_g,
                        pad_release_pos=p_r,
                        jaw_axis_world=jaw_w,
                        approach_axis_world=R_g[:, 2].copy(),
                        bottle_axis_xy=bottle_axis,
                        stall_median_mm=stall_med,
                        cmd_median_mm=cmd_med,
                        lift_dz_m=dz,
                        h_above_table_m=h_tbl,
                    )
                )
    return accepted, excluded


def axis_to_lying_bottle_quat(axis_xy: np.ndarray) -> np.ndarray:
    """Return quaternion (w, x, y, z) aligning bottle local +Z with horizontal `axis_xy`."""
    ax = np.asarray(axis_xy, dtype=np.float64)
    yaw = math.atan2(float(ax[1]), float(ax[0]))
    # First rotate local +Z to world +X: +90 deg around Y -> quat = (cos45, 0, sin45, 0)
    # Then rotate around world +Z by yaw -> quat = (cos(yaw/2), 0, 0, sin(yaw/2))
    c45 = math.sqrt(0.5)
    q_y90 = np.array([c45, 0.0, c45, 0.0], dtype=np.float64)
    q_z = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)
    return ABCBottlesEnv._quat_mul(q_z, q_y90)


def configure_bottle_and_bin(
    env: ABCBottlesEnv,
    cycle: GraspCycle,
    *,
    place_objects: bool = True,
    bottle_radius_m: float = 0.027,
    bottle_mass_kg: float = 0.015,
    bottle_friction: float = 1.0,
    finger_friction: float | None = None,
    xy_offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Configure bottle_1 and bin_container for a single isolated grasp cycle."""
    # Restore clean base params first
    env._restore_configured_model_params()

    b1_bid = env._bottle_body_ids["bottle_1"]
    b1_body_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "b1_body")

    # Adjust bottle_1 cylinder radius & mass & friction cleanly
    env.model.geom_size[b1_body_gid, 0] = float(bottle_radius_m)
    mass_scale = float(bottle_mass_kg) / 0.015
    env.model.body_mass[b1_bid] = env._base_body_mass[b1_bid] * mass_scale
    env.model.body_inertia[b1_bid] = env._base_body_inertia[b1_bid] * mass_scale

    for gid in env._bottle_geom_ids:
        if int(env.model.geom_bodyid[gid]) == b1_bid:
            env.model.geom_friction[gid, 0] = float(bottle_friction)

    if finger_friction is not None:
        finger_bodies = (
            env._left_lf_body_ids
            | env._left_rf_body_ids
            | env._right_lf_body_ids
            | env._right_rf_body_ids
        )
        for gid in range(env.model.ngeom):
            if int(env.model.geom_bodyid[gid]) in finger_bodies:
                env.model.geom_friction[gid, 0] = float(finger_friction)

    mujoco.mj_setConst(env.model, env._fk_data)

    if not place_objects:
        # Keep default XML home positions for bottles and bin
        return

    # Stow bottles 2-4 completely out of workspace (under floor/far corner)
    for idx_b, bname in enumerate(("bottle_2", "bottle_3", "bottle_4")):
        adr = env._bottle_jnt_qpos_adr[bname]
        env.data.qpos[adr : adr + 3] = [0.40 + 0.12 * idx_b, 2.0, 0.78]
        env.data.qpos[adr + 3 : adr + 7] = [0.70710678, 0.70710678, 0.0, 0.0]

    # Place bottle_1 resting on the table right beneath real grasp pad XY (+ optional perturbation)
    b1_adr = env._bottle_jnt_qpos_adr["bottle_1"]
    b1_x = float(cycle.pad_grasp_pos[0]) + float(xy_offset[0])
    b1_y = float(cycle.pad_grasp_pos[1]) + float(xy_offset[1])
    b1_z = float(TABLE_SURFACE_Z + bottle_radius_m + 0.0005)
    env.data.qpos[b1_adr : b1_adr + 3] = [b1_x, b1_y, b1_z]
    env.data.qpos[b1_adr + 3 : b1_adr + 7] = axis_to_lying_bottle_quat(cycle.bottle_axis_xy)

    # Stow bin out of the workspace initially; physical bin is activated per-cycle
    # only if verified collision-free against the recorded pre-release arm trajectory.
    bin_adr = env._bin_jnt_qpos_adr
    env.data.qpos[bin_adr : bin_adr + 3] = [0.70, 2.5, 0.76]
    env.data.qpos[bin_adr + 3 : bin_adr + 7] = [1.0, 0.0, 0.0, 0.0]

    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)


def check_bin_clear_of_trajectory(
    env: ABCBottlesEnv,
    states: np.ndarray,
    cycle: GraspCycle,
) -> bool:
    """Check whether placing bin_container at pad_release_pos[:2] collides with arm/bottle before release."""
    bin_xy = cycle.pad_release_pos[:2]
    b1_xy = cycle.pad_grasp_pos[:2]
    if float(np.linalg.norm(bin_xy - b1_xy)) < env._bin_inner_radius + 0.08:
        return False
    fk = env._fk_data
    fk.qpos[:] = env.data.qpos[:]
    fk.qpos[env._bin_jnt_qpos_adr : env._bin_jnt_qpos_adr + 3] = [float(bin_xy[0]), float(bin_xy[1]), 0.76]
    fk.qpos[env._bin_jnt_qpos_adr + 3 : env._bin_jnt_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    arm_set = set(env._arm_body_ids)
    for t in range(cycle.t_start, min(cycle.t_release + 1, len(states)), 2):
        env._set_arm_qpos(fk, states[t])
        mujoco.mj_forward(env.model, fk)
        for i in range(int(fk.ncon)):
            con = fk.contact[i]
            if con.dist >= -0.002:
                continue
            b1 = int(env.model.geom_bodyid[con.geom1])
            b2 = int(env.model.geom_bodyid[con.geom2])
            if (b1 == env._bin_body_id and b2 in arm_set) or (
                b2 == env._bin_body_id and b1 in arm_set
            ):
                return False
    return True


def replay_cycle_open_loop(
    env: ABCBottlesEnv,
    ep: dict[str, Any],
    cycle: GraspCycle,
    *,
    place_objects: bool = True,
    bottle_radius_m: float = 0.027,
    bottle_mass_kg: float = 0.015,
    bottle_friction: float = 1.0,
    finger_friction: float | None = None,
    xy_offset: tuple[float, float] = (0.0, 0.0),
    record_traces: bool = False,
) -> dict[str, Any]:
    """Replay one grasp-lift-release window strictly open-loop."""
    states = ep["states"]
    actions = ep["actions"]

    env.reset(options={"init_arm_state": states[cycle.t_start]})
    configure_bottle_and_bin(
        env,
        cycle,
        place_objects=place_objects,
        bottle_radius_m=bottle_radius_m,
        bottle_mass_kg=bottle_mass_kg,
        bottle_friction=bottle_friction,
        finger_friction=finger_friction,
        xy_offset=xy_offset,
    )
    physical_bin_active = False
    if place_objects and check_bin_clear_of_trajectory(env, states, cycle):
        bin_adr = env._bin_jnt_qpos_adr
        env.data.qpos[bin_adr : bin_adr + 3] = [
            float(cycle.pad_release_pos[0]),
            float(cycle.pad_release_pos[1]),
            0.76,
        ]
        env.data.qpos[bin_adr + 3 : bin_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(env.model, env.data)
        physical_bin_active = True

    b1_bid = env._bottle_body_ids["bottle_1"]
    b1_init_z = float(env.data.xpos[b1_bid][2])
    release_target_xy = cycle.pad_release_pos[:2].copy()

    side_key = f"{cycle.side}_both_fingers"
    side_touch_key = cycle.side

    sim_grip_mm: list[float] = []
    real_grip_mm: list[float] = []
    cmd_grip_mm: list[float] = []
    arm_sq_err_unloaded: list[float] = []
    arm_sq_err_loaded: list[float] = []
    pinch_flags: list[bool] = []
    touch_flags: list[bool] = []
    bottle_z_trace: list[float] = []

    ever_pinched = False
    ever_touched = False
    pinch_steps_in_window = 0
    window_len = max(1, cycle.t_release - cycle.t_grasp)
    retained_to_release = False
    max_lift_m = 0.0
    in_bin_any = False
    in_bin_end = False
    bin_contact_steps = 0

    b1_xy_at_release: np.ndarray | None = None
    for t in range(cycle.t_start, cycle.t_end):
        obs, _, _, _, info = env.step(actions[t])
        s_sim = obs["state"]
        s_real = states[t + 1]
        a_cmd = actions[t]

        g_sim = float(s_sim[cycle.grip_idx] * GRIPPER_FULL_OPEN_MM)
        g_real = float(s_real[cycle.grip_idx] * GRIPPER_FULL_OPEN_MM)
        g_cmd = float(a_cmd[cycle.grip_idx] * GRIPPER_FULL_OPEN_MM)
        sim_grip_mm.append(g_sim)
        real_grip_mm.append(g_real)
        cmd_grip_mm.append(g_cmd)

        contacts = info["contacts"]
        pinched = "bottle_1" in contacts[side_key]
        touched = "bottle_1" in contacts[side_touch_key]
        pinch_flags.append(pinched)
        touch_flags.append(touched)
        if pinched:
            ever_pinched = True
        if touched:
            ever_touched = True

        in_grasp_window = cycle.t_grasp <= (t + 1) < cycle.t_release
        if in_grasp_window and pinched:
            pinch_steps_in_window += 1
        if (t + 1) == (cycle.t_release - 1) and (pinched or touched):
            retained_to_release = True
        if (t + 1) == cycle.t_release:
            b1_xy_at_release = env.data.xpos[b1_bid][:2].copy()

        arm_diff = s_sim[ARM_INDICES] - s_real[ARM_INDICES]
        sq_mean = float(np.mean(arm_diff**2))
        if in_grasp_window:
            arm_sq_err_loaded.append(sq_mean)
        else:
            arm_sq_err_unloaded.append(sq_mean)

        b1_z = float(env.data.xpos[b1_bid][2])
        bottle_z_trace.append(b1_z)
        lift_m = max(0.0, b1_z - b1_init_z)
        if lift_m > max_lift_m:
            max_lift_m = lift_m

        bin_eval = info["bin_eval"]
        if bool(bin_eval["per_bottle"]["bottle_1"]):
            in_bin_any = True
        if t == cycle.t_end - 1:
            in_bin_end = bool(bin_eval["per_bottle"]["bottle_1"])

        # Count incidental arm-bin contacts
        for idx_c in range(int(env.data.ncon)):
            con = env.data.contact[idx_c]
            b1 = int(env.model.geom_bodyid[con.geom1])
            b2 = int(env.model.geom_bodyid[con.geom2])
            if (b1 == env._bin_body_id and b2 in env._arm_body_ids) or (
                b2 == env._bin_body_id and b1 in env._arm_body_ids
            ):
                bin_contact_steps += 1
                break

    sim_g = np.array(sim_grip_mm, dtype=np.float64)
    real_g = np.array(real_grip_mm, dtype=np.float64)
    cmd_g = np.array(cmd_grip_mm, dtype=np.float64)
    ts = np.arange(cycle.t_start + 1, cycle.t_end + 1)
    win_mask = (ts >= cycle.t_grasp) & (ts < cycle.t_release)

    if np.any(win_mask):
        stall_err = real_g[win_mask] - sim_g[win_mask]
        grip_stall_rmse_mm = float(np.sqrt(np.mean(stall_err**2)))
        grip_stall_bias_mm = float(np.mean(stall_err))  # real - sim
        sim_stall_med_mm = float(np.median(sim_g[win_mask]))
        real_stall_med_mm = float(np.median(real_g[win_mask]))
    else:
        grip_stall_rmse_mm = float("nan")
        grip_stall_bias_mm = float("nan")
        sim_stall_med_mm = float("nan")
        real_stall_med_mm = float("nan")

    grip_full_rmse_mm = float(np.sqrt(np.mean((real_g - sim_g) ** 2)))
    arm_rmse_loaded_deg = (
        math.degrees(math.sqrt(float(np.mean(arm_sq_err_loaded))))
        if arm_sq_err_loaded
        else float("nan")
    )
    arm_rmse_unloaded_deg = (
        math.degrees(math.sqrt(float(np.mean(arm_sq_err_unloaded))))
        if arm_sq_err_unloaded
        else float("nan")
    )
    pinch_coverage = float(pinch_steps_in_window / window_len)
    lifted = bool(max_lift_m >= 0.08)  # lifted >= 8 cm off tabletop
    dropped_near_bin_xy = float(
        np.linalg.norm(
            (b1_xy_at_release if b1_xy_at_release is not None else env.data.xpos[b1_bid][:2])
            - release_target_xy
        )
    )
    released_at_target = bool(
        lifted and retained_to_release and (dropped_near_bin_xy <= env._bin_inner_radius or in_bin_end)
    )
    # Also check whether bottle reached >= 50% of real vertical lift height
    reached_half_real_lift = bool(max_lift_m >= 0.5 * cycle.lift_dz_m)

    res: dict[str, Any] = {
        "cycle_id": cycle.cycle_id,
        "episode_id": cycle.episode_id,
        "label": cycle.label,
        "domain": cycle.domain,
        "split": cycle.split,
        "side": cycle.side,
        "t_grasp": cycle.t_grasp,
        "t_release": cycle.t_release,
        "bottle_radius_mm": round(bottle_radius_m * 1000.0, 2),
        "physical_bin_active": physical_bin_active,
        "ever_touched": ever_touched,
        "ever_pinched": ever_pinched,
        "pinch_coverage": round(pinch_coverage, 4),
        "retained_to_release": retained_to_release,
        "lifted_8cm": lifted,
        "reached_half_real_lift": reached_half_real_lift,
        "max_lift_m": round(max_lift_m, 4),
        "real_lift_dz_m": round(cycle.lift_dz_m, 4),
        "delivered_to_release_zone": released_at_target,
        "in_bin_any": in_bin_any,
        "in_bin_end": in_bin_end,
        "final_bottle_bin_xy_m": round(dropped_near_bin_xy, 4),
        "grip_stall_rmse_mm": round(grip_stall_rmse_mm, 3),
        "grip_stall_bias_real_minus_sim_mm": round(grip_stall_bias_mm, 3),
        "grip_full_rmse_mm": round(grip_full_rmse_mm, 3),
        "real_stall_med_mm": round(real_stall_med_mm, 2),
        "sim_stall_med_mm": round(sim_stall_med_mm, 2),
        "arm_rmse_loaded_deg": round(arm_rmse_loaded_deg, 3),
        "arm_rmse_unloaded_deg": round(arm_rmse_unloaded_deg, 3),
        "bin_contact_steps": bin_contact_steps,
    }
    if record_traces:
        res["traces"] = {
            "t": ts.tolist(),
            "real_grip_mm": real_g.tolist(),
            "sim_grip_mm": sim_g.tolist(),
            "cmd_grip_mm": cmd_g.tolist(),
            "bottle_z_m": bottle_z_trace,
            "pinch_flags": pinch_flags,
        }
    return res


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    n = len(rows)
    return {
        "n": n,
        "touch_rate": round(float(np.mean([r["ever_touched"] for r in rows])), 4),
        "pinch_capture_rate": round(float(np.mean([r["ever_pinched"] for r in rows])), 4),
        "mean_pinch_coverage": round(float(np.mean([r["pinch_coverage"] for r in rows])), 4),
        "retained_to_release_rate": round(float(np.mean([r["retained_to_release"] for r in rows])), 4),
        "lifted_8cm_rate": round(float(np.mean([r["lifted_8cm"] for r in rows])), 4),
        "half_real_lift_rate": round(float(np.mean([r["reached_half_real_lift"] for r in rows])), 4),
        "delivered_to_release_zone_rate": round(float(np.mean([r["delivered_to_release_zone"] for r in rows])), 4),
        "in_bin_end_rate": round(float(np.mean([r["in_bin_end"] for r in rows])), 4),
        "physical_bin_count": int(sum(1 for r in rows if r.get("physical_bin_active"))),
        "physical_bin_in_bin_rate": round(
            float(np.mean([r["in_bin_end"] for r in rows if r.get("physical_bin_active")]))
            if any(r.get("physical_bin_active") for r in rows)
            else 0.0,
            4,
        ),
        "in_bin_any_rate": round(float(np.mean([r["in_bin_any"] for r in rows])), 4),
        "mean_max_lift_m": round(float(np.mean([r["max_lift_m"] for r in rows])), 4),
        "mean_grip_stall_rmse_mm": round(float(np.nanmean([r["grip_stall_rmse_mm"] for r in rows])), 3),
        "median_grip_stall_rmse_mm": round(float(np.nanmedian([r["grip_stall_rmse_mm"] for r in rows])), 3),
        "mean_grip_stall_bias_mm": round(float(np.nanmean([r["grip_stall_bias_real_minus_sim_mm"] for r in rows])), 3),
        "mean_grip_full_rmse_mm": round(float(np.nanmean([r["grip_full_rmse_mm"] for r in rows])), 3),
        "mean_arm_rmse_loaded_deg": round(float(np.nanmean([r["arm_rmse_loaded_deg"] for r in rows])), 3),
        "mean_arm_rmse_unloaded_deg": round(float(np.nanmean([r["arm_rmse_unloaded_deg"] for r in rows])), 3),
        "total_bin_contact_steps": int(sum(r["bin_contact_steps"] for r in rows)),
    }


def run_condition(
    env: ABCBottlesEnv,
    episodes: dict[str, dict[str, Any]],
    cycles: list[GraspCycle],
    *,
    place_objects: bool = True,
    radius_mode: str = "fixed_27mm",  # or "matched_stall" or float
    bottle_mass_kg: float = 0.015,
    bottle_friction: float = 1.0,
    finger_friction: float | None = None,
    xy_offset: tuple[float, float] = (0.0, 0.0),
    record_traces: bool = False,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for c in cycles:
        if radius_mode == "fixed_27mm":
            rad = 0.027
        elif radius_mode == "matched_stall":
            # Clip inferred half-stall width to realistic PET bottle radii [22, 34] mm
            rad = float(np.clip(0.5 * c.stall_median_mm / 1000.0, 0.022, 0.034))
        else:
            rad = float(radius_mode)
        row = replay_cycle_open_loop(
            env,
            episodes[c.episode_id],
            c,
            place_objects=place_objects,
            bottle_radius_m=rad,
            bottle_mass_kg=bottle_mass_kg,
            bottle_friction=bottle_friction,
            finger_friction=finger_friction,
            xy_offset=xy_offset,
            record_traces=record_traces,
        )
        rows.append(row)

    real_rows = [r for r in rows if r["domain"] == "real_put"]
    real_val_rows = [r for r in rows if r["domain"] == "real_put" and r["split"] == "val"]
    sim_rows = [r for r in rows if r["domain"] == "sim_put"]
    return {
        "real_put": summarize_results(real_rows),
        "real_val": summarize_results(real_val_rows),
        "sim_put": summarize_results(sim_rows),
        "per_cycle": rows,
    }


def make_audit_plot(
    audit: dict[str, Any],
    trace_examples: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.suptitle(
        "Phase 1: Contact-Anchored Open-Loop Object-Interaction Replay Audit (ABC-130K)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Main condition comparison on real_put (17 cycles)
    ax = axes[0, 0]
    cond_keys = [
        ("default_layout_cal", "Default XML\n(No Obj Match)"),
        ("baseline_27mm", "Baseline XML\n(29.4Hz, r=27)"),
        ("calibrated_27mm", "Calibrated θ*\n(30Hz, r=27)"),
        ("calibrated_matched_r", "Calibrated θ*\n(Matched r)"),
    ]
    x = np.arange(len(cond_keys))
    w = 0.25
    pinch_vals = [100.0 * audit["conditions"][k]["real_put"]["pinch_capture_rate"] for k, _ in cond_keys]
    lift_vals = [100.0 * audit["conditions"][k]["real_put"]["lifted_8cm_rate"] for k, _ in cond_keys]
    bin_vals = [100.0 * audit["conditions"][k]["real_put"]["delivered_to_release_zone_rate"] for k, _ in cond_keys]
    ax.bar(x - w, pinch_vals, width=w, label="Pinch Captured (%)", color="#2b6cb0")
    ax.bar(x, lift_vals, width=w, label="Lifted ≥8 cm (%)", color="#38a169")
    ax.bar(x + w, bin_vals, width=w, label="Delivered to Release Zone (%)", color="#dd6b20")
    for xi, (pv, lv, bv) in enumerate(zip(pinch_vals, lift_vals, bin_vals)):
        ax.text(xi - w, pv + 1.5, f"{pv:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi, lv + 1.5, f"{lv:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w, bv + 1.5, f"{bv:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cond_keys], fontsize=8.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Success Rate Across Real Grasp Cycles (%)")
    ax.set_title("A. Open-Loop Real-Action Object Interaction (Real Put)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Gripper Stall RMSE (mm) across conditions (real_put vs sim_put)
    ax = axes[0, 1]
    real_rmse = [audit["conditions"][k]["real_put"]["mean_grip_stall_rmse_mm"] for k, _ in cond_keys]
    sim_rmse = [audit["conditions"][k]["sim_put"]["mean_grip_stall_rmse_mm"] for k, _ in cond_keys]
    w2 = 0.34
    n_real = audit["metadata"]["num_real_put_cycles"]
    n_sim = audit["metadata"]["num_sim_put_cycles"]
    ax.bar(x - w2 / 2, real_rmse, width=w2, label=f"Real Put ({n_real} cycles)", color="#c53030")
    ax.bar(x + w2 / 2, sim_rmse, width=w2, label=f"Sim Put Ref ({n_sim} cycles)", color="#805ad5")
    for xi, (rr, sr) in enumerate(zip(real_rmse, sim_rmse)):
        ax.text(xi - w2 / 2, rr + 1.0, f"{rr:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + w2 / 2, sr + 1.0, f"{sr:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cond_keys], fontsize=8.5)
    ax.set_ylim(0, max(max(real_rmse), max(sim_rmse)) * 1.18)
    ax.set_ylabel("Gripper-Stall Aperture RMSE (mm)")
    ax.set_title("B. Gripper Contact-Stall Fidelity (Lower is Better)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Pose-Uncertainty Fragility Curve (0 -> 3 cm XY shift)
    ax = axes[1, 0]
    pose_sweep = audit["pose_uncertainty_sweep"]
    radii_cm = [p["perturbation_cm"] for p in pose_sweep]
    p_pinch = [100.0 * p["real_put"]["pinch_capture_rate"] for p in pose_sweep]
    p_lift = [100.0 * p["real_put"]["lifted_8cm_rate"] for p in pose_sweep]
    p_bin = [100.0 * p["real_put"]["delivered_to_release_zone_rate"] for p in pose_sweep]
    p_rmse = [p["real_put"]["mean_grip_stall_rmse_mm"] for p in pose_sweep]
    ax.plot(radii_cm, p_pinch, "o-", linewidth=2, color="#2b6cb0", label="Pinch Captured (%)")
    ax.plot(radii_cm, p_lift, "s-", linewidth=2, color="#38a169", label="Lifted ≥8 cm (%)")
    ax.plot(radii_cm, p_bin, "^-", linewidth=2, color="#dd6b20", label="Delivered to Release Zone (%)")
    ax.set_xlabel("Initial Bottle XY Perturbation Radius (cm)")
    ax.set_ylabel("Open-Loop Real-Action Rate (%)")
    ax.set_ylim(-3, 108)
    ax.set_xticks(radii_cm)
    ax.set_title("C. Sensitivity to Initial Object Pose Error (θ*, Matched r)")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(radii_cm, p_rmse, "d--", linewidth=1.8, color="#c53030", label="Stall RMSE (mm)")
    ax2.set_ylabel("Gripper-Stall RMSE (mm)", color="#c53030")
    ax2.tick_params(axis="y", labelcolor="#c53030")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center right")

    # Panel D: Example real vs sim gripper-stall waveform (Held-out Real Val cycle)
    ax = axes[1, 1]
    if trace_examples:
        ex = trace_examples[0]
        tr_base = ex["default_layout"]
        tr_cal = ex["calibrated_matched"]
        t_rel = (np.array(tr_cal["t"]) - ex["t_grasp"]) / 30.0
        ax.plot(t_rel, tr_cal["cmd_grip_mm"], ":", color="#718096", linewidth=1.5, label="Real Commanded Action (mm)")
        ax.plot(t_rel, tr_cal["real_grip_mm"], "-", color="#1a202c", linewidth=2.4, label="Real YAM Gripper State (mm)")
        ax.plot(t_rel, tr_base["sim_grip_mm"], "--", color="#e53e3e", linewidth=1.7, label="Sim Default Layout (Empty Air)")
        ax.plot(t_rel, tr_cal["sim_grip_mm"], "-", color="#2b6cb0", linewidth=2.0, label="Sim θ* + Reconstructed Bottle")
        ax.axvspan(0.0, (ex["t_release"] - ex["t_grasp"]) / 30.0, color="#edf2f7", alpha=0.8, zorder=0, label="Real Stall Window")
        ax.set_xlabel("Time Relative to Real Grasp Onset (s)")
        ax.set_ylabel("Gripper Aperture (mm)")
        ax.set_ylim(-4, 102)
        ax.set_title(f"D. Gripper-Stall Waveform: Held-Out Real Val ({ex['cycle_id']})")
        ax.legend(fontsize=7.3, loc="lower right")
        ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_markdown_report(audit: dict[str, Any], out_path: Path) -> None:
    c = audit["conditions"]
    real_n = c["calibrated_27mm"]["real_put"]["n"]
    sim_n = c["calibrated_27mm"]["sim_put"]["n"]
    val_n = c["calibrated_27mm"]["real_val"]["n"]

    lines: list[str] = []
    lines.append("# Phase 1: Contact-Anchored Open-Loop Object-Interaction Replay Audit")
    lines.append("")
    lines.append(
        "> **Epistemic Scope:** Evaluated strictly on local `data/episodes/*/states_actions.bin` "
        "(no physical YAM hardware, no RGB object tracking yet). Initial bottle/bin poses for each "
        "grasp cycle are reconstructed purely from recorded grasp/release kinematics; all rollout "
        "transitions are replayed **strictly open-loop** from recorded actions without feedback. "
        "This audits *local contact/transition credibility*, **not** full zero-shot sim-to-real transfer."
    )
    lines.append("")
    lines.append(f"- **Extracted Tabletop Grasp-Lift-Release Cycles:** `{real_n}` real (`real_put`, `{val_n}` held-out val) + `{sim_n}` sim reference (`sim_put`)")
    lines.append(f"- **Total Runtime:** `{audit['metadata']['runtime_s']:.1f} s`")
    lines.append(f"- **Artifacts:** [object_interaction_audit.json](file://{RESULTS_DIR / 'object_interaction_audit.json'}) · [object_interaction_audit.png](file://{RESULTS_DIR / 'object_interaction_audit.png'})")
    lines.append("")
    lines.append("## 1. Main Open-Loop Object-Interaction Results (Real Put vs. Sim Put)")
    lines.append("")
    lines.append("| Condition | Split | Pinch Captured | Retained to Release | Lifted ≥8 cm | Delivered to Release Zone | Mean Max Lift (m) | Gripper-Stall RMSE (mm) | Stall Bias `real-sim` (mm) | Loaded vs Unloaded Arm RMSE (°) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    cond_order = [
        ("default_layout_cal", "Default XML Layout (θ*, No Obj Match)"),
        ("baseline_27mm", "Baseline XML (29.41 Hz, r=27 mm)"),
        ("calibrated_27mm", "Calibrated θ* (30.00 Hz, r=27 mm)"),
        ("calibrated_matched_r", "Calibrated θ* (30.00 Hz, Stall-Matched r)"),
        ("baseline_matched_r", "Baseline XML (29.41 Hz, Stall-Matched r)"),
    ]
    for key, label in cond_order:
        for split_key, split_lbl in (("real_put", f"real_put ({real_n})"), ("real_val", f"real_val ({val_n})"), ("sim_put", f"sim_put ({sim_n})")):
            m = c[key][split_key]
            lines.append(
                f"| {label} | {split_lbl} | `{100*m['pinch_capture_rate']:.1f}%` | "
                f"`{100*m['retained_to_release_rate']:.1f}%` | `{100*m['lifted_8cm_rate']:.1f}%` | "
                f"`{100*m['delivered_to_release_zone_rate']:.1f}%` | `{m['mean_max_lift_m']:.3f}` | "
                f"`{m['mean_grip_stall_rmse_mm']:.2f}` | `{m['mean_grip_stall_bias_mm']:+.2f}` | "
                f"`{m['mean_arm_rmse_loaded_deg']:.2f}° / {m['mean_arm_rmse_unloaded_deg']:.2f}°` |"
            )

    lines.append("")
    lines.append("## 2. Contact-Physics & Compliance Sensitivity Sweep (Calibrated θ*, Matched Radius, Real Put)")
    lines.append("")
    lines.append("| Physics Perturbation | Pinch Captured | Retained to Release | Lifted ≥8 cm | Delivered to Release Zone | Gripper-Stall RMSE (mm) | Stall Bias `real-sim` (mm) | Loaded Arm RMSE (°) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in audit["contact_physics_sweep"]:
        m = item["real_put"]
        lines.append(
            f"| {item['name']} | `{100*m['pinch_capture_rate']:.1f}%` | "
            f"`{100*m['retained_to_release_rate']:.1f}%` | `{100*m['lifted_8cm_rate']:.1f}%` | "
            f"`{100*m['delivered_to_release_zone_rate']:.1f}%` | `{m['mean_grip_stall_rmse_mm']:.2f}` | "
            f"`{m['mean_grip_stall_bias_mm']:+.2f}` | `{m['mean_arm_rmse_loaded_deg']:.2f}°` |"
        )

    lines.append("")
    lines.append("## 3. Initial Object Pose-Uncertainty Fragility Sweep (Calibrated θ*, Matched Radius)")
    lines.append("")
    lines.append("| Initial Bottle XY Offset | Split | Pinch Captured | Lifted ≥8 cm | Delivered to Release Zone | Gripper-Stall RMSE (mm) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for p in audit["pose_uncertainty_sweep"]:
        for sk in ("real_put", "sim_put"):
            m = p[sk]
            lines.append(
                f"| `±{p['perturbation_cm']:.1f} cm` (4 dirs) | {sk} | `{100*m['pinch_capture_rate']:.1f}%` | "
                f"`{100*m['lifted_8cm_rate']:.1f}%` | `{100*m['delivered_to_release_zone_rate']:.1f}%` | `{m['mean_grip_stall_rmse_mm']:.2f}` |"
            )

    lines.append("")
    lines.append("## 4. Per-Cycle Diagnostic Breakdown (`calibrated_matched_r`, Real Put)")
    lines.append("")
    lines.append("| Cycle ID | Split | Real Stall (mm) | Sim Stall (mm) | Stall RMSE (mm) | Pinch | Retained | Max Lift / Real dZ (m) | Delivered (≤12cm) | Loaded Arm RMSE (°) |")
    lines.append("|---|---|---:|---:|---:|:---:|:---:|---:|:---:|---:|")
    for row in c["calibrated_matched_r"]["per_cycle"]:
        if row["domain"] != "real_put":
            continue
        lines.append(
            f"| `{row['cycle_id']}` | {row['split']} | `{row['real_stall_med_mm']:.1f}` | "
            f"`{row['sim_stall_med_mm']:.1f}` | `{row['grip_stall_rmse_mm']:.1f}` | "
            f"{'YES' if row['ever_pinched'] else 'NO'} | {'YES' if row['retained_to_release'] else 'NO'} | "
            f"`{row['max_lift_m']:.3f} / {row['real_lift_dz_m']:.3f}` | "
            f"{'YES' if row['delivered_to_release_zone'] else 'NO'} | `{row['arm_rmse_loaded_deg']:.2f}°` |"
        )

    lines.append("")
    lines.append("## 5. Honest Interpretation & Exact Missing Data / Hardware Access")
    lines.append("")
    m_def = c["default_layout_cal"]["real_put"]
    m_base = c["baseline_27mm"]["real_put"]
    m_cal = c["calibrated_27mm"]["real_put"]
    m_mat = c["calibrated_matched_r"]["real_put"]
    lines.append(f"- **Object-interaction replay collapses the Gate-1 gripper contact blind spot:** On the `{real_n}` real tabletop pick-and-drop cycles, reconstructing initial bottle placement turns open-loop pinch capture from **`{100*m_def['pinch_capture_rate']:.1f}%` → `{100*m_cal['pinch_capture_rate']:.1f}%`** (`r=27 mm`) and **`{100*m_mat['pinch_capture_rate']:.1f}%`** (stall-matched radius), while dropping gripper-stall RMSE from **`{m_def['mean_grip_stall_rmse_mm']:.1f} mm` → `{m_cal['mean_grip_stall_rmse_mm']:.1f} mm`** (`r=27 mm`) / **`{m_mat['mean_grip_stall_rmse_mm']:.1f} mm`** (stall-matched).")
    lines.append(f"- **Baseline XML vs. Calibrated θ* causal effect:** On fixed XML `r=27 mm`, calibrated θ* achieves **`{100*m_cal['pinch_capture_rate']:.1f}%` pinch / `{100*m_cal['lifted_8cm_rate']:.1f}%` lifted / `{100*m_cal['delivered_to_release_zone_rate']:.1f}%` delivered** (`{m_cal['mean_arm_rmse_loaded_deg']:.2f}°` loaded arm RMSE) vs. Baseline XML's **`{100*m_base['pinch_capture_rate']:.1f}%` pinch / `{100*m_base['lifted_8cm_rate']:.1f}%` lifted / `{100*m_base['delivered_to_release_zone_rate']:.1f}%` delivered** (`{m_base['mean_arm_rmse_loaded_deg']:.2f}°` loaded arm RMSE).")
    lines.append("- **Exact Missing Data & Hardware Access (Blocks Stronger Fidelity Claims):**")
    lines.append("  1. **3-Camera RGB Videos & Ground-Truth Initial Object Poses (`bottles_in_bin_preview.tar`):** Needed to initialize object poses from vision (e.g., FoundationPose / tabletop segmentation) instead of inferring grasp location from future robot kinematics, and to load `initial_qpos.npy` (44D) on `sim_put` episodes for zero-assumption full-episode contact replay.")
    lines.append("  2. **Real Trajectories for the Other 4 Tasks (`lego_sorting`, `dishrack`, `mug_flip`, `sweep`):** Currently `data/episodes/` contains only bottle episodes (`real_put`, `real_throw`, `sim_put`). While robot motor parameters transfer across tasks, **object-interaction fidelity is completely untested on the other 4 tasks** (especially thin plate slot-insertion, mug flipping, and brush-dustpan sweeping).")
    lines.append("  3. **Motor Current / Torque & Tactile/Force Logs:** Without real actuator torque or finger force readings, gripper squeeze compliance vs. bottle crushability (`PET wall deformation` under `kp_grip`) cannot be uniquely separated from object diameter.")
    lines.append("  4. **Physical i2rt YAM Hardware (True Gate 3):** Required to measure closed-loop policy-ranking correlation (Spearman ρ, Pearson r, SIMPLER MMRV) across weak-to-strong RL checkpoints and verify zero-shot or fine-tuned real transfer.")
    lines.append("")
    lines.append(f"![Object-Interaction Replay Audit](file://{RESULTS_DIR / 'object_interaction_audit.png'})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    episodes = load_episodes()

    fk_env = ABCBottlesEnv(config=make_calibrated_cfg())
    cycles, excluded = extract_grasp_cycles(episodes, fk_env)
    fk_env.close()

    real_cycles = [c for c in cycles if c.domain == "real_put"]
    sim_cycles = [c for c in cycles if c.domain == "sim_put"]
    print(f"[phase1] Extracted {len(real_cycles)} real_put and {len(sim_cycles)} sim_put tabletop grasp cycles ({len(excluded)} excluded).")

    env_base = ABCBottlesEnv(config=make_baseline_cfg())
    env_cal = ABCBottlesEnv(config=make_calibrated_cfg())

    conditions: dict[str, Any] = {}
    conditions["default_layout_cal"] = run_condition(
        env_cal, episodes, cycles, place_objects=False, radius_mode="fixed_27mm", record_traces=True
    )
    conditions["baseline_27mm"] = run_condition(
        env_base, episodes, cycles, place_objects=True, radius_mode="fixed_27mm"
    )
    conditions["calibrated_27mm"] = run_condition(
        env_cal, episodes, cycles, place_objects=True, radius_mode="fixed_27mm"
    )
    conditions["calibrated_matched_r"] = run_condition(
        env_cal, episodes, cycles, place_objects=True, radius_mode="matched_stall", record_traces=True
    )
    conditions["baseline_matched_r"] = run_condition(
        env_base, episodes, cycles, place_objects=True, radius_mode="matched_stall"
    )

    # Contact-physics & compliance sweep (on calibrated theta*, matched radius)
    contact_sweep_specs = [
        ("Nominal (m=15g, μ_b=1.0, kp_g=400)", 0.015, 1.0, None, None),
        ("Heavier bottle (m=50g)", 0.050, 1.0, None, None),
        ("Water-weighted bottle (m=120g)", 0.120, 1.0, None, None),
        ("Low bottle friction (μ_b=0.4)", 0.015, 0.4, None, None),
        ("Low finger+bottle friction (μ=0.4)", 0.015, 0.4, 0.4, None),
        ("Softer gripper (kp_g=150, kv_g=8)", 0.015, 1.0, None, (150.0, 8.0)),
        ("Compliant gripper (kp_g=60, kv_g=5)", 0.015, 1.0, None, (60.0, 5.0)),
    ]
    contact_physics_sweep: list[dict[str, Any]] = []
    for name, mass_kg, b_fric, f_fric, g_gains in contact_sweep_specs:
        if g_gains is not None:
            env_tmp = ABCBottlesEnv(config=make_calibrated_cfg(gripper_kp=g_gains[0], gripper_kv=g_gains[1]))
            res = run_condition(
                env_tmp,
                episodes,
                cycles,
                place_objects=True,
                radius_mode="matched_stall",
                bottle_mass_kg=mass_kg,
                bottle_friction=b_fric,
                finger_friction=f_fric,
            )
            env_tmp.close()
        else:
            res = run_condition(
                env_cal,
                episodes,
                cycles,
                place_objects=True,
                radius_mode="matched_stall",
                bottle_mass_kg=mass_kg,
                bottle_friction=b_fric,
                finger_friction=f_fric,
            )
        contact_physics_sweep.append(
            {"name": name, "real_put": res["real_put"], "sim_put": res["sim_put"]}
        )

    # Pose-uncertainty fragility sweep (0, 1, 2, 3 cm XY shifts in 4 cardinal directions)
    pose_uncertainty_sweep: list[dict[str, Any]] = []
    for cm in (0.0, 1.0, 2.0, 3.0):
        d_m = cm / 100.0
        offsets = [(0.0, 0.0)] if cm == 0.0 else [(d_m, 0.0), (-d_m, 0.0), (0.0, d_m), (0.0, -d_m)]
        all_rows: list[dict[str, Any]] = []
        for off in offsets:
            r_off = run_condition(
                env_cal,
                episodes,
                cycles,
                place_objects=True,
                radius_mode="matched_stall",
                xy_offset=off,
            )
            all_rows.extend(r_off["per_cycle"])
        pose_uncertainty_sweep.append(
            {
                "perturbation_cm": cm,
                "num_dirs": len(offsets),
                "real_put": summarize_results([r for r in all_rows if r["domain"] == "real_put"]),
                "sim_put": summarize_results([r for r in all_rows if r["domain"] == "sim_put"]),
            }
        )

    env_base.close()
    env_cal.close()

    # Pick a clean Held-Out Real Val trace example for the plot (63d5* first cycle)
    trace_examples: list[dict[str, Any]] = []
    for idx_c, c in enumerate(cycles):
        if c.domain == "real_put" and c.split == "val":
            r_def = conditions["default_layout_cal"]["per_cycle"][idx_c]
            r_cal = conditions["calibrated_matched_r"]["per_cycle"][idx_c]
            if r_cal["ever_pinched"] and r_cal["lifted_8cm"]:
                trace_examples.append(
                    {
                        "cycle_id": c.cycle_id,
                        "t_grasp": c.t_grasp,
                        "t_release": c.t_release,
                        "default_layout": r_def["traces"],
                        "calibrated_matched": r_cal["traces"],
                    }
                )
                break
    if not trace_examples:
        for idx_c, c in enumerate(cycles):
            if c.domain == "real_put":
                trace_examples.append(
                    {
                        "cycle_id": c.cycle_id,
                        "t_grasp": c.t_grasp,
                        "t_release": c.t_release,
                        "default_layout": conditions["default_layout_cal"]["per_cycle"][idx_c]["traces"],
                        "calibrated_matched": conditions["calibrated_matched_r"]["per_cycle"][idx_c]["traces"],
                    }
                )
                break

    # Strip verbose traces before saving JSON
    for k in ("default_layout_cal", "calibrated_matched_r"):
        for r in conditions[k]["per_cycle"]:
            r.pop("traces", None)

    runtime_s = time.perf_counter() - t0
    audit: dict[str, Any] = {
        "metadata": {
            "script": "scripts/validate_object_interaction.py",
            "runtime_s": round(runtime_s, 2),
            "num_real_put_cycles": len(real_cycles),
            "num_sim_put_cycles": len(sim_cycles),
            "num_excluded_segments": len(excluded),
        },
        "excluded_segments": excluded,
        "conditions": conditions,
        "contact_physics_sweep": contact_physics_sweep,
        "pose_uncertainty_sweep": pose_uncertainty_sweep,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "object_interaction_audit.json"
    png_path = RESULTS_DIR / "object_interaction_audit.png"
    md_path = RESULTS_DIR / "object_interaction_report.md"

    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    make_audit_plot(audit, trace_examples, png_path)
    write_markdown_report(audit, md_path)

    print(f"[phase1] Done in {runtime_s:.1f}s -> {md_path}")
    for key in ("default_layout_cal", "baseline_27mm", "calibrated_27mm", "calibrated_matched_r", "baseline_matched_r"):
        m = conditions[key]["real_put"]
        print(
            f"  {key:22s} | real_put: pinch={100*m['pinch_capture_rate']:5.1f}% "
            f"ret={100*m['retained_to_release_rate']:5.1f}% lift={100*m['lifted_8cm_rate']:5.1f}% "
            f"deliv={100*m['delivered_to_release_zone_rate']:5.1f}% stall_rmse={m['mean_grip_stall_rmse_mm']:5.2f}mm "
            f"bias={m['mean_grip_stall_bias_mm']:+5.2f}mm arm_load={m['mean_arm_rmse_loaded_deg']:.2f}deg"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
