"""Comprehensive Policy Quality Evaluation Suite for all 5 ABC-130K RL tasks.

Evaluates trained PPO policies alongside Random and ScriptedExpert baselines strictly
from official `abc_sim` randomized initial states (`eval_mode=True`, `omnireset_prob=0.0`)
on both:
  1. Standard Benchmark Tier (20 held-out seeds)
  2. Full-Clutter Unmodified `abc_sim` Tier (10 held-out seeds, zero-shot object-count scaling)

Computes:
  - Strict official task success rate + 95% Wilson confidence interval
  - Official `mean_max_progress` and `final_progress` (directly comparable to ABC paper)
  - Execution speed (`mean_time_to_success_s`, `throughput_objs_per_min`)
  - Physical control quality (`mean_joint_vel_rad_s`, `mean_action_jerk`, `actuator_sat_pct`, `mean_ik_err_mm`)
  - Sorting error rate (`wrong_bin_rate`)
  - Composite Policy Quality Score (0-100)
  - Multi-camera MP4 rollout videos & summary charts
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from abc_rl.baselines import RandomPolicy, ScriptedExpertPolicy
from abc_rl.rl_env import ABCRLEnv
from abc_rl.task_adapters import PUBLISHED_ABC_DIT_REFS, SUPPORTED_TASKS


def wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.959964
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


class LoadedPPOPolicy:
    """Loads an SB3 SAC or PPO checkpoint (+ optional VecNormalize observation stats)."""

    def __init__(self, ckpt_dir: Path, task_name: str, prefer_best: bool = True) -> None:
        stem = "best" if (prefer_best and (ckpt_dir / "best_model.zip").exists()) else "final"
        model_path = ckpt_dir / f"{stem}_model.zip"
        meta_path = ckpt_dir / "train_summary.json"
        algo = "sac"
        if meta_path.exists():
            try:
                algo = json.loads(meta_path.read_text()).get("algo", "sac")
            except Exception:
                pass
        if algo == "sac":
            try:
                self.model: Any = SAC.load(str(model_path), device="cpu")
            except Exception:
                self.model = PPO.load(str(model_path), device="cpu")
        else:
            try:
                self.model = PPO.load(str(model_path), device="cpu")
            except Exception:
                self.model = SAC.load(str(model_path), device="cpu")

        vn_path = ckpt_dir / f"{stem}_vecnormalize.pkl"
        if vn_path.exists():
            dummy = DummyVecEnv([lambda: ABCRLEnv(task_name, eval_mode=True)])
            self.vec_norm: VecNormalize | None = VecNormalize.load(str(vn_path), dummy)
            self.vec_norm.training = False
            self.vec_norm.norm_reward = False
            self.obs_rms = self.vec_norm.obs_rms
            self.eps = self.vec_norm.epsilon
            self.clip_obs = self.vec_norm.clip_obs
            dummy.close()
        else:
            self.vec_norm = None
        self.checkpoint_kind = stem

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        if self.vec_norm is not None:
            norm_obs = np.clip(
                (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.eps),
                -self.clip_obs,
                self.clip_obs,
            ).astype(np.float32)
        else:
            norm_obs = np.asarray(obs, dtype=np.float32)
        return self.model.predict(norm_obs, deterministic=deterministic)


def evaluate_policy_on_task(
    task_name: str,
    policy: Any,
    *,
    n_episodes: int = 20,
    seed_offset: int = 50_000,
    benchmark_tier: str = "standard",
    max_episode_steps: int | None = None,
    video_path: Path | None = None,
) -> dict[str, Any]:
    """Run strict evaluation of a policy on `task_name` and return comprehensive quality metrics."""
    env = ABCRLEnv(
        task_name=task_name,
        eval_mode=True,
        benchmark_tier=benchmark_tier,
        max_episode_steps=max_episode_steps,
        record_trajectory=True,
        render_cameras=False,
    )

    ep_records: list[dict[str, Any]] = []
    for ep_idx in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep_idx)
        if hasattr(policy, "reset"):
            policy.reset()
        done = False
        ep_reward = 0.0
        ik_errs = []
        while not done:
            act, _ = policy.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(act)
            ep_reward += float(rew)
            ik_errs.append(float(info.get("ik_err_m", 0.0)))
            done = term or trunc

        # Compute 30 Hz physical smoothness & safety telemetry
        states = np.asarray(env.traj_states_14d, dtype=np.float64)
        actions = np.asarray(env.traj_actions_14d, dtype=np.float64)
        if len(actions) >= 3:
            vel = np.diff(actions, axis=0) * 30.0
            acc = np.diff(vel, axis=0) * 30.0
            jerk = np.diff(acc, axis=0) * 30.0 if len(acc) >= 2 else np.zeros((1, 14))
            mean_act_vel = float(np.mean(np.linalg.norm(vel, axis=1)))
            mean_jerk = float(np.mean(np.linalg.norm(jerk, axis=1)))
        else:
            mean_act_vel = 0.0
            mean_jerk = 0.0

        duration_s = len(states) / 30.0
        succ = bool(info["ever_success"])
        succ_time_s = (
            float(info["success_step"] * env.action_repeat / 30.0)
            if (succ and info.get("success_step") is not None)
            else None
        )
        ep_records.append(
            {
                "seed": seed_offset + ep_idx,
                "success": succ,
                "max_progress": float(info["max_progress"]),
                "final_progress": float(info["task_progress"]),
                "completed_count": int(info["completed_count"]),
                "total_count": int(info["total_count"]),
                "num_wrong_bin": int(info.get("num_wrong_bin", 0)),
                "episode_steps_10hz": int(info["episode_step"]),
                "duration_s": round(duration_s, 2),
                "time_to_success_s": round(succ_time_s, 2) if succ_time_s is not None else None,
                "shaped_return": round(ep_reward, 2),
                "mean_qvel_rad_s": round(float(np.mean(env.traj_qvel_norm)) if env.traj_qvel_norm else 0.0, 3),
                "mean_act_vel": round(mean_act_vel, 3),
                "mean_action_jerk": round(mean_jerk, 1),
                "actuator_sat_pct": round(
                    100.0 * float(np.mean(env.traj_ctrl_sat_frac)) if env.traj_ctrl_sat_frac else 0.0, 2
                ),
                "mean_ik_err_mm": round(float(np.mean(ik_errs)) * 1000.0 if ik_errs else 0.0, 2),
            }
        )
    env.close()

    # Optional rendered video of the best successful rollout (or highest-progress rollout)
    rendered_video_str: str | None = None
    if video_path is not None:
        best_ep = max(
            ep_records,
            key=lambda r: (1 if r["success"] else 0, r["max_progress"], -(r["time_to_success_s"] or 999.0)),
        )
        render_env = ABCRLEnv(
            task_name=task_name,
            eval_mode=True,
            benchmark_tier=benchmark_tier,
            max_episode_steps=max_episode_steps,
            record_trajectory=True,
            render_cameras=True,
            camera_height=180,
            camera_width=240,
        )
        obs, _ = render_env.reset(seed=best_ep["seed"])
        if hasattr(policy, "reset"):
            policy.reset()
        frames = [render_env.render()]
        done = False
        while not done:
            act, _ = policy.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = render_env.step(act)
            done = term or trunc
        frames.extend(render_env.traj_frames)
        render_env.close()
        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(video_path), frames, fps=10)
        rendered_video_str = str(video_path)

    n_succ = sum(1 for r in ep_records if r["success"])
    sr = n_succ / max(1, n_episodes)
    ci_lo, ci_hi = wilson_ci95(n_succ, n_episodes)
    mean_max_prog = float(np.mean([r["max_progress"] for r in ep_records]))
    mean_final_prog = float(np.mean([r["final_progress"] for r in ep_records]))
    succ_times = [r["time_to_success_s"] for r in ep_records if r["time_to_success_s"] is not None]
    mean_tts = float(np.mean(succ_times)) if succ_times else None

    total_completed = sum(r["completed_count"] for r in ep_records)
    total_minutes = max(sum(r["duration_s"] for r in ep_records) / 60.0, 1e-6)
    throughput_per_min = total_completed / total_minutes

    mean_sat = float(np.mean([r["actuator_sat_pct"] for r in ep_records]))
    mean_ik_mm = float(np.mean([r["mean_ik_err_mm"] for r in ep_records]))
    mean_jerk = float(np.mean([r["mean_action_jerk"] for r in ep_records]))
    mean_qvel = float(np.mean([r["mean_qvel_rad_s"] for r in ep_records]))
    wrong_bin_rate = float(np.mean([1.0 if r["num_wrong_bin"] > 0 else 0.0 for r in ep_records]))

    # Transparent 0-100 Composite Policy Quality Score:
    #   50 pts strict success + 25 pts official max progress + 15 pts speed efficiency + 10 pts smoothness/safety
    horizon_s = (max_episode_steps or 220) * 0.1
    speed_score = max(0.0, 1.0 - (mean_tts / horizon_s)) if mean_tts is not None else 0.0
    safety_score = max(0.0, 1.0 - (mean_sat / 25.0)) * max(0.0, 1.0 - wrong_bin_rate)
    composite = 50.0 * sr + 25.0 * mean_max_prog + 15.0 * speed_score + 10.0 * safety_score

    return {
        "task_name": task_name,
        "benchmark_tier": benchmark_tier,
        "n_episodes": n_episodes,
        "num_success": n_succ,
        "success_rate": round(sr, 4),
        "success_ci95": [ci_lo, ci_hi],
        "mean_max_progress": round(mean_max_prog, 4),
        "mean_final_progress": round(mean_final_prog, 4),
        "mean_time_to_success_s": round(mean_tts, 2) if mean_tts is not None else None,
        "throughput_objs_per_min": round(throughput_per_min, 2),
        "wrong_bin_rate": round(wrong_bin_rate, 4),
        "mean_qvel_rad_s": round(mean_qvel, 3),
        "mean_action_jerk": round(mean_jerk, 1),
        "actuator_sat_pct": round(mean_sat, 2),
        "mean_ik_err_mm": round(mean_ik_mm, 2),
        "composite_quality_score": round(composite, 1),
        "video_path": rendered_video_str,
        "episodes": ep_records,
    }


def _eval_single_episode_worker(job: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Subprocess worker evaluating one single episode of (task, policy_bucket, seed)."""
    task = job["task"]
    bucket = job["bucket"]
    seed = job["seed"]
    benchmark_tier = job["benchmark_tier"]
    max_episode_steps = job["max_episode_steps"]

    if bucket == "random_standard":
        policy: Any = RandomPolicy(seed=seed)
    elif bucket == "scripted_standard":
        policy = ScriptedExpertPolicy(task)
    else:
        policy = LoadedPPOPolicy(Path(job["ckpt_dir"]), task, prefer_best=True)

    env = ABCRLEnv(
        task_name=task,
        eval_mode=True,
        benchmark_tier=benchmark_tier,
        max_episode_steps=max_episode_steps,
        record_trajectory=True,
        render_cameras=False,
    )
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    done = False
    ep_reward = 0.0
    ik_errs = []
    while not done:
        act, _ = policy.predict(obs, deterministic=True)
        obs, rew, term, trunc, info = env.step(act)
        ep_reward += float(rew)
        ik_errs.append(float(info.get("ik_err_m", 0.0)))
        done = term or trunc

    states = np.asarray(env.traj_states_14d, dtype=np.float64)
    actions = np.asarray(env.traj_actions_14d, dtype=np.float64)
    if len(actions) >= 3:
        vel = np.diff(actions, axis=0) * 30.0
        acc = np.diff(vel, axis=0) * 30.0
        jerk = np.diff(acc, axis=0) * 30.0 if len(acc) >= 2 else np.zeros((1, 14))
        mean_act_vel = float(np.mean(np.linalg.norm(vel, axis=1)))
        mean_jerk = float(np.mean(np.linalg.norm(jerk, axis=1)))
    else:
        mean_act_vel = 0.0
        mean_jerk = 0.0

    duration_s = len(states) / 30.0
    succ = bool(info["ever_success"])
    succ_time_s = (
        float(info["success_step"] * env.action_repeat / 30.0)
        if (succ and info.get("success_step") is not None)
        else None
    )
    rec = {
        "seed": seed,
        "success": succ,
        "max_progress": float(info["max_progress"]),
        "final_progress": float(info["task_progress"]),
        "completed_count": int(info["completed_count"]),
        "total_count": int(info["total_count"]),
        "num_wrong_bin": int(info.get("num_wrong_bin", 0)),
        "episode_steps_10hz": int(info["episode_step"]),
        "duration_s": round(duration_s, 2),
        "time_to_success_s": round(succ_time_s, 2) if succ_time_s is not None else None,
        "shaped_return": round(ep_reward, 2),
        "mean_qvel_rad_s": round(float(np.mean(env.traj_qvel_norm)) if env.traj_qvel_norm else 0.0, 3),
        "mean_act_vel": round(mean_act_vel, 3),
        "mean_action_jerk": round(mean_jerk, 1),
        "actuator_sat_pct": round(
            100.0 * float(np.mean(env.traj_ctrl_sat_frac)) if env.traj_ctrl_sat_frac else 0.0, 2
        ),
        "mean_ik_err_mm": round(float(np.mean(ik_errs)) * 1000.0 if ik_errs else 0.0, 2),
    }
    env.close()
    return task, bucket, rec


def _aggregate_bucket_records(
    task_name: str,
    benchmark_tier: str,
    ep_records: list[dict[str, Any]],
    max_episode_steps: int | None = None,
) -> dict[str, Any]:
    ep_records = sorted(ep_records, key=lambda r: r["seed"])
    n_episodes = len(ep_records)
    n_succ = sum(1 for r in ep_records if r["success"])
    sr = n_succ / max(1, n_episodes)
    ci_lo, ci_hi = wilson_ci95(n_succ, n_episodes)
    mean_max_prog = float(np.mean([r["max_progress"] for r in ep_records]))
    mean_final_prog = float(np.mean([r["final_progress"] for r in ep_records]))
    succ_times = [r["time_to_success_s"] for r in ep_records if r["time_to_success_s"] is not None]
    mean_tts = float(np.mean(succ_times)) if succ_times else None

    total_completed = sum(r["completed_count"] for r in ep_records)
    total_minutes = max(sum(r["duration_s"] for r in ep_records) / 60.0, 1e-6)
    throughput_per_min = total_completed / total_minutes

    mean_sat = float(np.mean([r["actuator_sat_pct"] for r in ep_records]))
    mean_ik_mm = float(np.mean([r["mean_ik_err_mm"] for r in ep_records]))
    mean_jerk = float(np.mean([r["mean_action_jerk"] for r in ep_records]))
    mean_qvel = float(np.mean([r["mean_qvel_rad_s"] for r in ep_records]))
    wrong_bin_rate = float(np.mean([1.0 if r["num_wrong_bin"] > 0 else 0.0 for r in ep_records]))

    horizon_s = (max_episode_steps or 220) * 0.1
    speed_score = max(0.0, 1.0 - (mean_tts / horizon_s)) if mean_tts is not None else 0.0
    safety_score = max(0.0, 1.0 - (mean_sat / 25.0)) * max(0.0, 1.0 - wrong_bin_rate)
    composite = 50.0 * sr + 25.0 * mean_max_prog + 15.0 * speed_score + 10.0 * safety_score

    return {
        "task_name": task_name,
        "benchmark_tier": benchmark_tier,
        "n_episodes": n_episodes,
        "num_success": n_succ,
        "success_rate": round(sr, 4),
        "success_ci95": [ci_lo, ci_hi],
        "mean_max_progress": round(mean_max_prog, 4),
        "mean_final_progress": round(mean_final_prog, 4),
        "mean_time_to_success_s": round(mean_tts, 2) if mean_tts is not None else None,
        "throughput_objs_per_min": round(throughput_per_min, 2),
        "wrong_bin_rate": round(wrong_bin_rate, 4),
        "mean_qvel_rad_s": round(mean_qvel, 3),
        "mean_action_jerk": round(mean_jerk, 1),
        "actuator_sat_pct": round(mean_sat, 2),
        "mean_ik_err_mm": round(mean_ik_mm, 2),
        "composite_quality_score": round(composite, 1),
        "video_path": None,
        "episodes": ep_records,
    }


def _render_best_video(
    task_name: str,
    ckpt_dir: Path,
    ep_records: list[dict[str, Any]],
    video_path: Path,
    benchmark_tier: str = "standard",
    max_episode_steps: int | None = None,
) -> str:
    """Render 3-camera MP4 of the best rollout in the main process (safe for macOS MuJoCo GL)."""
    best_ep = max(
        ep_records,
        key=lambda r: (1 if r["success"] else 0, r["max_progress"], -(r["time_to_success_s"] or 999.0)),
    )
    policy = LoadedPPOPolicy(ckpt_dir, task_name, prefer_best=True)
    render_env = ABCRLEnv(
        task_name=task_name,
        eval_mode=True,
        benchmark_tier=benchmark_tier,
        max_episode_steps=max_episode_steps,
        record_trajectory=True,
        render_cameras=True,
        camera_height=180,
        camera_width=240,
    )
    obs, _ = render_env.reset(seed=best_ep["seed"])
    policy.reset()
    frames = [render_env.render()]
    done = False
    while not done:
        act, _ = policy.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = render_env.step(act)
        done = term or trunc
    frames.extend(render_env.traj_frames)
    render_env.close()
    video_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(video_path), frames, fps=10)
    return str(video_path)


def run_full_eval_suite(
    checkpoint_root: Path,
    output_dir: Path,
    *,
    tasks: tuple[str, ...] = SUPPORTED_TASKS,
    n_standard_episodes: int = 20,
    n_clutter_episodes: int = 10,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Run complete benchmark across all 5 tasks (episode-parallel across all CPU cores)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = output_dir / "videos"
    results: dict[str, Any] = {
        "eval_config": {
            "n_standard_episodes": n_standard_episodes,
            "n_clutter_episodes": n_clutter_episodes,
        },
        "tasks": {
            task: {"published_abc_dit_ref": PUBLISHED_ABC_DIT_REFS.get(task, {})}
            for task in tasks
        },
    }

    ep_jobs: list[dict[str, Any]] = []
    bucket_meta: dict[tuple[str, str], tuple[str, int | None]] = {}
    for task in tasks:
        ckpt_dir = checkpoint_root / task
        has_ckpt = (ckpt_dir / "best_model.zip").exists() or (ckpt_dir / "final_model.zip").exists()
        n_rand = min(3, n_standard_episodes)
        bucket_meta[(task, "random_standard")] = ("standard", None)
        for i in range(n_rand):
            ep_jobs.append(
                {
                    "task": task,
                    "bucket": "random_standard",
                    "seed": 50_000 + i,
                    "benchmark_tier": "standard",
                    "max_episode_steps": None,
                    "ckpt_dir": str(ckpt_dir),
                }
            )
        bucket_meta[(task, "scripted_standard")] = ("standard", None)
        for i in range(n_standard_episodes):
            ep_jobs.append(
                {
                    "task": task,
                    "bucket": "scripted_standard",
                    "seed": 50_000 + i,
                    "benchmark_tier": "standard",
                    "max_episode_steps": None,
                    "ckpt_dir": str(ckpt_dir),
                }
            )
        if has_ckpt:
            bucket_meta[(task, "ppo_standard")] = ("standard", None)
            for i in range(n_standard_episodes):
                ep_jobs.append(
                    {
                        "task": task,
                        "bucket": "ppo_standard",
                        "seed": 50_000 + i,
                        "benchmark_tier": "standard",
                        "max_episode_steps": None,
                        "ckpt_dir": str(ckpt_dir),
                    }
                )
            if n_clutter_episodes > 0:
                clut_steps = 260 if task == "sort_nuts_and_bolts" else 360
                bucket_meta[(task, "ppo_full_clutter")] = ("full_clutter", clut_steps)
                for i in range(n_clutter_episodes):
                    ep_jobs.append(
                        {
                            "task": task,
                            "bucket": "ppo_full_clutter",
                            "seed": 70_000 + i,
                            "benchmark_tier": "full_clutter",
                            "max_episode_steps": clut_steps,
                            "ckpt_dir": str(ckpt_dir),
                        }
                    )

    # Schedule slowest episodes first for near-perfect multi-core load balance
    priority = {
        "sort_nuts_and_bolts": 0,
        "sweep_away_paper_scraps_from_table": 1,
        "sort_lego_blocks": 2,
        "put_plastic_bottles_in_bin": 3,
        "turn_mug_right_side_up": 4,
    }
    ep_jobs.sort(key=lambda j: (priority.get(j["task"], 9), 0 if "clutter" in j["bucket"] else 1))

    collected: dict[tuple[str, str], list[dict[str, Any]]] = {k: [] for k in bucket_meta}
    print(f"Running {len(ep_jobs)} episodes across {max_workers} parallel workers...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_eval_single_episode_worker, job) for job in ep_jobs]
        for fut in as_completed(futs):
            task, bucket, rec = fut.result()
            collected[(task, bucket)].append(rec)

    for (task, bucket), (tier, max_steps) in bucket_meta.items():
        agg = _aggregate_bucket_records(task, tier, collected[(task, bucket)], max_steps)
        results["tasks"][task][bucket] = agg
        print(
            f"  [DONE] {task:36s} | {bucket:17s} | SR={agg['success_rate']:5.1%} "
            f"prog={agg['mean_max_progress']:.3f} Q={agg['composite_quality_score']:4.1f}",
            flush=True,
        )

    for task in tasks:
        ppo_std = results["tasks"][task].get("ppo_standard")
        if ppo_std and ppo_std.get("episodes"):
            vpath = videos_dir / f"{task}_ppo.mp4"
            ppo_std["video_path"] = _render_best_video(
                task,
                checkpoint_root / task,
                ppo_std["episodes"],
                vpath,
                benchmark_tier="standard",
            )
            print(f"  [VIDEO] {vpath.name}", flush=True)

    summary_path = output_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    return results
