"""Real-to-Sim trajectory alignment verifier for ABC-130K episodes.

Replays recorded real-world (and simulated) 30 Hz YAM bimanual trajectories open-loop
through MuJoCo PD physics and quantifies joint tracking RMSE, fingertip TCP RMSE,
gripper fidelity, action smoothness, and sim-physics evaluator agreement.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from abc_rl import ABC_REPO_ROOT  # noqa: F401 - ensures abc is on sys.path
import abc_sim
from abc_minimal.episode_io import (
    ARM_INDICES,
    GRIPPER_INDICES,
    discover_episodes,
    load_episode,
    load_scene_qpos,
    load_scene_xml,
    seed_initial_state,
)
from abc_rl.kinematics import YAMKinematics


def _replay_real_episode_on_yam(
    env: Any,
    kin: YAMKinematics,
    episode_dir: Path,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Open-loop replay a real ABC-130K episode's 14D commanded actions on MuJoCo YAM."""
    meta, states, actions = load_episode(episode_dir)
    n_steps = len(states) if max_steps is None else min(len(states), max_steps)
    states = states[:n_steps]
    actions = actions[:n_steps]

    # Reset YAM to exact recorded real initial joint state (states[0])
    mujoco.mj_resetData(env.model, env.data)
    env._set_qpos_from_state(states[0].astype(np.float32))
    # Mirror right finger via equality constraint initialization
    for side in ("left", "right"):
        arm = kin.arms[side]
        env.data.qpos[arm.finger_right_qpos] = -env.data.qpos[arm.finger_left_qpos]
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    sim_states = np.zeros_like(states)
    sim_states[0] = env.get_state()

    for t in range(n_steps - 1):
        # Apply real recorded 30 Hz commanded action at 17 physics substeps (dt=0.002s)
        env._step_single(actions[t].astype(np.float32))
        sim_states[t + 1] = env.get_state()

    err = sim_states - states
    arm_rmse_rad = float(np.sqrt(np.mean(err[:, ARM_INDICES] ** 2)))
    left_arm_rmse = float(np.sqrt(np.mean(err[:, 0:6] ** 2)))
    right_arm_rmse = float(np.sqrt(np.mean(err[:, 7:13] ** 2)))
    grip_rmse = float(np.sqrt(np.mean(err[:, GRIPPER_INDICES] ** 2)))

    # Compare TCP fingertip positions every 5 frames via exact YAM FK
    sample_idx = np.arange(0, n_steps, 5)
    left_tcp_errs = []
    right_tcp_errs = []
    for idx in sample_idx:
        rl, rr = kin.fk_pinch_from_policy_state(states[idx])
        sl, sr = kin.fk_pinch_from_policy_state(sim_states[idx])
        left_tcp_errs.append(float(np.linalg.norm(sl - rl)))
        right_tcp_errs.append(float(np.linalg.norm(sr - rr)))

    act_deltas = np.diff(actions, axis=0)
    return {
        "episode": episode_dir.name,
        "task_name": meta.get("task_name", "unknown"),
        "num_steps": int(n_steps),
        "duration_s": round(n_steps / 30.0, 2),
        "arm_joint_rmse_rad": round(arm_rmse_rad, 5),
        "arm_joint_rmse_deg": round(float(np.degrees(arm_rmse_rad)), 3),
        "left_arm_rmse_deg": round(float(np.degrees(left_arm_rmse)), 3),
        "right_arm_rmse_deg": round(float(np.degrees(right_arm_rmse)), 3),
        "gripper_rmse_norm": round(grip_rmse, 5),
        "left_tcp_rmse_mm": round(float(np.sqrt(np.mean(np.square(left_tcp_errs))) * 1000.0), 2),
        "right_tcp_rmse_mm": round(float(np.sqrt(np.mean(np.square(right_tcp_errs))) * 1000.0), 2),
        "mean_action_delta_l2": round(float(np.mean(np.linalg.norm(act_deltas, axis=1))), 5),
        "p95_action_delta_l2": round(float(np.percentile(np.linalg.norm(act_deltas, axis=1), 95)), 5),
    }


def _replay_sim_episode_full_physics(episode_dir: Path) -> dict[str, Any]:
    """Replay a recorded sim episode open-loop in its full MuJoCo scene and verify object/eval fidelity."""
    meta, states, actions = load_episode(episode_dir)
    n_steps = len(states)
    assets_dir = ABC_REPO_ROOT / "abc_sim" / "models" / "assets"

    env = abc_sim.make_env(
        task="put_plastic_bottles_in_bin",
        render_cameras=False,
        max_episode_steps=n_steps + 10,
        terminate_on_success=False,
    )
    scene_xml, source_desc = load_scene_xml(episode_dir, meta, assets_dir)
    if scene_xml is not None:
        env.reload_from_xml(scene_xml)
    env.reset(seed=0, randomize=False)
    seed_desc = seed_initial_state(env, episode_dir, meta, states)
    kin = YAMKinematics(env.model, env.get_init_q())
    scene_qpos = load_scene_qpos(episode_dir, meta, n_steps)

    sim_states = np.zeros_like(states)
    sim_states[0] = env.get_state()
    max_reward = 0.0
    ever_success = False
    for t in range(n_steps - 1):
        _, rew, _, _, info = env.step(actions[t].astype(np.float32), render_obs=False)
        sim_states[t + 1] = env.get_state()
        max_reward = max(max_reward, float(rew))
        ever_success = ever_success or bool(info.get("task_success", False))

    final_eval = env.evaluate_task()
    final_reward = float(final_eval.scalar_reward()) if final_eval is not None else 0.0
    final_success = bool(final_eval.scalar_success()) if final_eval is not None else False

    err = sim_states - states
    arm_rmse_rad = float(np.sqrt(np.mean(err[:, ARM_INDICES] ** 2)))
    grip_rmse = float(np.sqrt(np.mean(err[:, GRIPPER_INDICES] ** 2)))

    sample_idx = np.arange(0, n_steps, 5)
    tcp_errs = []
    for idx in sample_idx:
        rl, rr = kin.fk_pinch_from_policy_state(states[idx])
        sl, sr = kin.fk_pinch_from_policy_state(sim_states[idx])
        tcp_errs.append(0.5 * (float(np.linalg.norm(sl - rl)) + float(np.linalg.norm(sr - rr))))

    env.close()
    return {
        "episode": episode_dir.name,
        "task_name": meta.get("task_name", "unknown"),
        "scene_source": source_desc,
        "seed_source": seed_desc,
        "has_scene_qpos": scene_qpos is not None,
        "num_steps": int(n_steps),
        "arm_joint_rmse_deg": round(float(np.degrees(arm_rmse_rad)), 3),
        "gripper_rmse_norm": round(grip_rmse, 5),
        "mean_tcp_rmse_mm": round(float(np.sqrt(np.mean(np.square(tcp_errs))) * 1000.0), 2),
        "max_task_progress": round(max_reward, 3),
        "final_task_progress": round(final_reward, 3),
        "ever_success": ever_success,
        "final_success": final_success,
    }


def run_alignment_verification(
    cache_root: Path,
    output_json: Path,
    max_real_episodes: int = 16,
) -> dict[str, Any]:
    """Run full real-to-sim and sim-physics alignment audit across downloaded ABC episodes."""
    real_eps = (
        discover_episodes(cache_root / "train_real")
        + discover_episodes(cache_root / "val_real")
    )[:max_real_episodes]
    sim_eps = discover_episodes(cache_root / "train_sim") + discover_episodes(cache_root / "val_sim")

    env = abc_sim.make_env(task="empty", render_cameras=False)
    env.reset(seed=0, randomize=False)
    kin = YAMKinematics(env.model, env.get_init_q())

    real_results = [_replay_real_episode_on_yam(env, kin, ep) for ep in real_eps]
    env.close()

    sim_results = [_replay_sim_episode_full_physics(ep) for ep in sim_eps]

    def _agg(rows: list[dict[str, Any]], key: str) -> float:
        vals = [r[key] for r in rows if key in r]
        return round(float(np.mean(vals)), 3) if vals else 0.0

    report = {
        "summary": {
            "num_real_episodes_audited": len(real_results),
            "real_mean_arm_joint_rmse_deg": _agg(real_results, "arm_joint_rmse_deg"),
            "real_mean_left_tcp_rmse_mm": _agg(real_results, "left_tcp_rmse_mm"),
            "real_mean_right_tcp_rmse_mm": _agg(real_results, "right_tcp_rmse_mm"),
            "real_mean_gripper_rmse": _agg(real_results, "gripper_rmse_norm"),
            "num_sim_episodes_audited": len(sim_results),
            "sim_mean_arm_joint_rmse_deg": _agg(sim_results, "arm_joint_rmse_deg"),
            "sim_mean_tcp_rmse_mm": _agg(sim_results, "mean_tcp_rmse_mm"),
            "sim_replay_ever_success_rate": round(
                float(np.mean([1.0 if r["ever_success"] else 0.0 for r in sim_results])), 3
            )
            if sim_results
            else 0.0,
        },
        "real_episodes": real_results,
        "sim_episodes": sim_results,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n")
    return report
