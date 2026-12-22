#!/usr/bin/env python3
"""Phase 2 Overnight Suite: Pure-RL Checkpoint Ladder, Sim2Sim Gate 3 Proxy (MMRV/rho/r),
Anti-Exploit Audit, and Real ABC-130K Proprioceptive Alignment (Wasserstein/MMD).

Designed to run unattended overnight (resumable, checkpointed, progress logged) on Apple M5 CPU.

Stages:
  A. Pure RL from scratch (Nominal -> Bucket 1+2 DR) across:
       - PPO on Gate-1 Calibrated theta* (3 seeds)
       - PPO on Uncalibrated Baseline XML (3 seeds)  [causal SysID ablation]
       - SAC on Gate-1 Calibrated theta* (2 seeds)   [off-policy diversity]
     All trained with `reward_version="gate3_clean"`, `anti_exploit_penalties=True`,
     `include_extra_obs=True`, and `VecNormalize`.
  B. Sim-to-Surrogate-Real Gate 3 Proxy (12+ checkpoint weak-to-strong ladder):
       - Evaluates every checkpoint in Baseline XML (DR), Calibrated theta* (DR),
         and an unseen Surrogate-Real holdout physics domain (RK4, dt/2, unmodeled
         joint stiction/frictionloss, shifted delay/LPF/gravcomp, Phase-1 PET bottle
         size r=29.5mm, m=35g, mu=0.55, softer gripper kp=220).
       - Computes Spearman rho, Pearson r, Kendall tau, SIMPLER MMRV, failure-mode
         breakdown, and anti-exploit red-team metrics.
  C. Real ABC-130K Proprioceptive Distribution Alignment:
       - Compares closed-loop RL rollouts against all 6 real ABC-130K episodes in
         `data/episodes/` via 1D Wasserstein-1 distance, multi-bandwidth RBF-MMD,
         and RL_HANDOFF_DESIGN.md hardware safety envelope checks.

Usage:
  python scripts/run_gate3_overnight.py                    # full overnight run (~5-6.5h)
  python scripts/run_gate3_overnight.py --smoke            # fast 3-min end-to-end test
  python scripts/run_gate3_overnight.py --eval-only        # re-run Stage B/C on saved ckpts
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr, wasserstein_distance
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.abc_bottles_env import ABCBottlesEnv, SimPhysicsConfig, TABLE_SURFACE_Z
from env.stage1_rl_wrapper import (
    CALIBRATED_ACTION_DELAY_STEPS,
    CALIBRATED_ACTION_LPF_ALPHA,
    CALIBRATED_ARM_GRAVCOMP,
    CALIBRATED_ARM_KP,
    CALIBRATED_ARM_KV,
    CALIBRATED_CONTROL_DECIMATION,
    CALIBRATED_PHYSICS_DT,
    Stage1BottlesRLEnv,
    make_calibrated_physics_config,
)
from scripts.run_gate2_rl_eval import (
    JacobianIKOracle,
    compute_iqm,
    evaluate_policy_episodes,
    stratified_bootstrap_iqm,
)

RESULTS_DIR = REPO_ROOT / "results"
WORK_DIR = RESULTS_DIR / "gate3_overnight"
CKPT_DIR = WORK_DIR / "checkpoints"
EPISODES_DIR = REPO_ROOT / "data" / "episodes"

REAL_EPISODE_IDS = [
    "episode_65b962d1-cebc-469a-8827-99b19d2fdb95",
    "episode_182286a1-c86f-4c2c-836e-615430f8ac25",
    "episode_843ced35-5c30-4987-ae54-8d7197df52c3",
    "episode_1cda42f1-ae04-49c9-a67d-22e475efe13d",
    "episode_c23c6368-ca82-4a91-babc-6a0ed7650ff9",
    "episode_63d58f2b-eb63-4410-831a-18acf1aa411c",
]


# =============================================================================
# 1. Environment Factories (Baseline XML, Calibrated theta*, Unseen Surrogate-Real)
# =============================================================================


def make_baseline_xml_config(randomize: bool = False) -> SimPhysicsConfig:
    return SimPhysicsConfig(
        physics_dt=0.002,
        control_decimation=17,
        arm_gravcomp=1.0,
        action_delay_steps=0.0,
        action_lpf_alpha=1.0,
        randomize=randomize,
    )


def make_surrogate_real_config(randomize: bool = True) -> SimPhysicsConfig:
    """Unseen held-out 'Surrogate-Real' physics domain (never seen during RL training).

    Combines RK4 integration at halved timestep (1/1200s, dec=40 -> 30 Hz) with
    unmodeled hardware perturbations anchored to Gate-1 & Phase-1 residuals:
      - Unmodeled joint stiction/frictionloss (0.18 proximal, 0.08 wrist)
      - Slightly shifted motor gains (-7% prox, +6% wrist), gravcomp (0.91)
      - Shifted control latency (0.65 ticks) & LPF (0.58)
      - Softer gripper (kp=220, kv=10)
    """
    kp_sur = (
        CALIBRATED_ARM_KP[0] * 0.93,
        CALIBRATED_ARM_KP[1] * 0.93,
        CALIBRATED_ARM_KP[2] * 0.93,
        CALIBRATED_ARM_KP[3] * 1.06,
        CALIBRATED_ARM_KP[4] * 1.06,
        CALIBRATED_ARM_KP[5] * 1.06,
    )
    kv_sur = (
        CALIBRATED_ARM_KV[0] * 1.10,
        CALIBRATED_ARM_KV[1] * 1.10,
        CALIBRATED_ARM_KV[2] * 1.10,
        CALIBRATED_ARM_KV[3] * 0.92,
        CALIBRATED_ARM_KV[4] * 0.92,
        CALIBRATED_ARM_KV[5] * 0.92,
    )
    return SimPhysicsConfig(
        physics_dt=1.0 / 1200.0,
        control_decimation=40,
        arm_kp=kp_sur,
        arm_kv=kv_sur,
        gripper_kp=220.0,
        gripper_kv=10.0,
        arm_frictionloss=(0.18, 0.18, 0.18, 0.08, 0.08, 0.08),
        arm_gravcomp=0.91,
        action_delay_steps=0.65,
        action_lpf_alpha=0.58,
        randomize=randomize,
    )


class SurrogateRealStage1Env(Stage1BottlesRLEnv):
    """Stage1BottlesRLEnv with unseen Surrogate-Real physics + Phase-1 PET bottle priors."""

    def __init__(self, randomize: bool = True, max_episode_steps: int = 150) -> None:
        super().__init__(
            randomize=randomize,
            max_episode_steps=max_episode_steps,
            physics_config=make_surrogate_real_config(randomize=randomize),
            integrator=int(mujoco.mjtIntegrator.mjINT_RK4),
            reward_version="gate3_clean",
            anti_exploit_penalties=True,
            include_extra_obs=True,
        )
        self._b1_body_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "b1_body")

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        # Apply unseen Phase-1 real-bottle priors: slightly wider PET diameter (59 mm),
        # heavier (~35 g), lower bottle-table friction (0.55), and 2 mm table offset.
        b1_bid = self._bottle1_body_id
        self.model.geom_size[self._b1_body_gid, 0] = 0.0295
        mass_mult = 0.035 / 0.015
        self.model.body_mass[b1_bid] *= mass_mult
        self.model.body_inertia[b1_bid] *= mass_mult
        for gid in self.base_env._bottle_geom_ids:
            if int(self.model.geom_bodyid[gid]) == b1_bid:
                self.model.geom_friction[gid, 0] = 0.55
        mujoco.mj_setConst(self.model, self.base_env._fk_data)
        # Lift bottle_1 slightly to match larger radius cleanly on tabletop
        adr = self.base_env._bottle_jnt_qpos_adr["bottle_1"]
        self.data.qpos[adr + 2] = TABLE_SURFACE_Z + 0.030
        mujoco.mj_forward(self.model, self.data)
        base_obs = self.base_env._get_obs()
        contacts = self.base_env.get_gripper_bottle_contacts()
        obs = self._build_obs(
            base_obs,
            pinched="bottle_1" in contacts["left_both_fingers"],
            touched="bottle_1" in contacts["left"],
        )
        return obs, info


def make_train_env(sim_mode: str, randomize: bool) -> Stage1BottlesRLEnv:
    if sim_mode == "baseline_xml":
        cfg = make_baseline_xml_config(randomize=randomize)
    elif sim_mode == "theta_star":
        cfg = make_calibrated_physics_config(randomize=randomize)
    else:
        raise ValueError(f"Unknown sim_mode={sim_mode!r}")
    return Stage1BottlesRLEnv(
        randomize=randomize,
        max_episode_steps=150,
        physics_config=cfg,
        reward_version="gate3_clean",
        anti_exploit_penalties=True,
        include_extra_obs=True,
    )


# =============================================================================
# 2. Training Workers (Resumable, Periodic Checkpointing + Curve Logging)
# =============================================================================


class MilestoneEvalCallback(BaseCallback):
    """Save milestones + log periodic deterministic nominal/DR evaluations."""

    def __init__(
        self,
        *,
        run_id: str,
        sim_mode: str,
        randomize_eval: bool,
        milestone_steps: list[int],
        eval_freq: int,
        eval_episodes: int,
        ckpt_dir: Path,
        phase_offset: int = 0,
    ) -> None:
        super().__init__(verbose=0)
        self.run_id = run_id
        self.sim_mode = sim_mode
        self.randomize_eval = randomize_eval
        self.milestone_steps = sorted(milestone_steps)
        self.saved_milestones: set[int] = set()
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.ckpt_dir = ckpt_dir
        self.phase_offset = phase_offset
        self.last_eval_step = -eval_freq
        self.history: list[dict[str, Any]] = []
        self.t_start = time.perf_counter()

    def _eval_and_log(self, step: int, save_tag: str | None = None) -> None:
        env_eval = make_train_env(self.sim_mode, randomize=self.randomize_eval)
        vec_norm = self.training_env
        assert isinstance(vec_norm, VecNormalize)

        def act_fn(obs: np.ndarray, _env: Stage1BottlesRLEnv) -> np.ndarray:
            o_n = vec_norm.normalize_obs(obs[None, :])
            return self.model.predict(o_n, deterministic=True)[0][0]

        res = evaluate_policy_episodes(
            env_eval, act_fn, n_episodes=self.eval_episodes, seed_offset=2000, collect_audit=True
        )
        env_eval.close()
        ae = res["anti_exploit"]
        elapsed = time.perf_counter() - self.t_start
        rec = {
            "step": int(step + self.phase_offset),
            "elapsed_s": round(elapsed, 1),
            "released_success_rate": round(res["released_success_rate"], 4),
            "ever_lifted_rate": round(res["ever_lifted_rate"], 4),
            "ever_pinched_rate": round(res["ever_pinched_rate"], 4),
            "mean_max_lift_m": round(res["mean_max_bottle_lift_m"], 4),
            "mean_return": round(res["mean_episode_return"], 3),
            "pct_pen_gt_5mm": round(ae["pct_steps_pen_gt_5mm"], 2),
            "pct_torque_sat": round(ae["pct_steps_any_torque_sat_95"], 2),
        }
        self.history.append(rec)
        print(
            f"[{self.run_id}] step={rec['step']:>7d} ({elapsed/60:5.1f}m) | "
            f"succ={100*rec['released_success_rate']:5.1f}% lift={100*rec['ever_lifted_rate']:5.1f}% "
            f"pinch={100*rec['ever_pinched_rate']:5.1f}% ret={rec['mean_return']:6.2f} "
            f"pen5={rec['pct_pen_gt_5mm']:4.1f}% sat={rec['pct_torque_sat']:4.1f}%",
            flush=True,
        )
        if save_tag is not None:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.ckpt_dir / f"{self.run_id}_{save_tag}.zip"))
            vec_norm.save(str(self.ckpt_dir / f"{self.run_id}_{save_tag}_vecnorm.pkl"))

    def _on_step(self) -> bool:
        cur = int(self.num_timesteps)
        saved_now = False
        for ms in self.milestone_steps:
            if cur >= ms and ms not in self.saved_milestones:
                self.saved_milestones.add(ms)
                self._eval_and_log(cur, save_tag=f"step{cur + self.phase_offset}")
                self.last_eval_step = cur
                saved_now = True
        if (not saved_now) and (cur - self.last_eval_step >= self.eval_freq):
            self._eval_and_log(cur, save_tag=None)
            self.last_eval_step = cur
        return True


def train_single_run(task: dict[str, Any]) -> dict[str, Any]:
    """Train one (algo, sim_mode, seed) run: Nominal -> DR curriculum (resumable)."""
    torch.set_num_threads(1)
    run_id: str = task["run_id"]
    algo: str = task["algo"]
    sim_mode: str = task["sim_mode"]
    seed: int = int(task["seed"])
    nom_steps: int = int(task["nom_steps"])
    dr_steps: int = int(task["dr_steps"])
    n_envs: int = int(task["n_envs"])
    eval_episodes: int = int(task["eval_episodes"])
    milestones_nom: list[int] = list(task["milestones_nom"])
    milestones_dr: list[int] = list(task["milestones_dr"])

    run_dir = CKPT_DIR / run_id
    done_marker = run_dir / "run_summary.json"
    if done_marker.is_file():
        print(f"[{run_id}] Resuming: already completed -> {done_marker}", flush=True)
        return json.loads(done_marker.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(
        f"[{run_id}] Starting {algo.upper()} ({sim_mode}, seed={seed}): "
        f"nom={nom_steps:,} -> dr={dr_steps:,} (n_envs={n_envs})",
        flush=True,
    )

    # Phase A1: Nominal training from scratch
    vec_nom = VecNormalize(
        DummyVecEnv([lambda m=sim_mode: make_train_env(m, randomize=False) for _ in range(n_envs)]),
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    if algo == "ppo":
        model: PPO | SAC = PPO(
            "MlpPolicy",
            vec_nom,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs={"net_arch": [256, 256]},
            seed=seed,
            verbose=0,
            device="cpu",
        )
    elif algo == "sac":
        model = SAC(
            "MlpPolicy",
            vec_nom,
            learning_rate=3e-4,
            buffer_size=200_000,
            learning_starts=5_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            policy_kwargs={"net_arch": [256, 256]},
            seed=seed,
            verbose=0,
            device="cpu",
        )
    else:
        raise ValueError(f"Unsupported algo={algo!r}")

    cb_nom = MilestoneEvalCallback(
        run_id=f"{run_id}_nom",
        sim_mode=sim_mode,
        randomize_eval=False,
        milestone_steps=milestones_nom,
        eval_freq=max(nom_steps // 8, 10_000),
        eval_episodes=eval_episodes,
        ckpt_dir=run_dir,
        phase_offset=0,
    )
    model.learn(total_timesteps=nom_steps, callback=cb_nom, reset_num_timesteps=True)
    model.save(str(run_dir / f"{run_id}_nom_final.zip"))
    vec_nom.save(str(run_dir / f"{run_id}_nom_final_vecnorm.pkl"))

    # Phase A2: DR fine-tuning (carrying over obs/reward normalization statistics cleanly)
    history_dr: list[dict[str, Any]] = []
    if dr_steps > 0:
        vec_dr_raw = DummyVecEnv(
            [lambda m=sim_mode: make_train_env(m, randomize=True) for _ in range(n_envs)]
        )
        vec_dr = VecNormalize.load(str(run_dir / f"{run_id}_nom_final_vecnorm.pkl"), vec_dr_raw)
        vec_dr.training = True
        vec_dr.norm_reward = True
        model.set_env(vec_dr)
        # Slightly lower LR for stable DR adaptation
        if algo == "ppo":
            model.learning_rate = 1.5e-4
        cb_dr = MilestoneEvalCallback(
            run_id=f"{run_id}_dr",
            sim_mode=sim_mode,
            randomize_eval=True,
            milestone_steps=milestones_dr,
            eval_freq=max(dr_steps // 6, 10_000),
            eval_episodes=eval_episodes,
            ckpt_dir=run_dir,
            phase_offset=nom_steps,
        )
        model.learn(total_timesteps=dr_steps, callback=cb_dr, reset_num_timesteps=True)
        model.save(str(run_dir / f"{run_id}_dr_final.zip"))
        vec_dr.save(str(run_dir / f"{run_id}_dr_final_vecnorm.pkl"))
        history_dr = cb_dr.history
        vec_dr.close()

    vec_nom.close()
    total_s = time.perf_counter() - t0
    summary = {
        "run_id": run_id,
        "algo": algo,
        "sim_mode": sim_mode,
        "seed": seed,
        "nom_steps": nom_steps,
        "dr_steps": dr_steps,
        "runtime_s": round(total_s, 1),
        "history_nom": cb_nom.history,
        "history_dr": history_dr,
        "checkpoints": sorted(p.name for p in run_dir.glob("*.zip")),
    }
    done_marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{run_id}] Finished in {total_s/60:.1f}m", flush=True)
    return summary


# =============================================================================
# 3. Stage B: Sim-to-Surrogate-Real Gate 3 Proxy (MMRV, Spearman rho, Pearson r)
# =============================================================================


def compute_simpler_mmrv(sim_scores: np.ndarray, target_scores: np.ndarray) -> float:
    """SIMPLER Mean Maximum Rank Violation (Li et al., RSS 2024).

    For each policy i, finds max_j (target[j] - target[i]) over all j where sim ranks
    i >= j (sim[i] >= sim[j]) yet target ranks j > i (target[j] > target[i]), and averages
    across i. Lower is better (0.0 = perfect monotonic ranking).
    """
    s = np.asarray(sim_scores, dtype=np.float64)
    t = np.asarray(target_scores, dtype=np.float64)
    n = len(s)
    if n < 2:
        return 0.0
    max_viols: list[float] = []
    for i in range(n):
        v = 0.0
        for j in range(n):
            if i == j:
                continue
            if (s[i] >= s[j]) and (t[j] > t[i]):
                v = max(v, float(t[j] - t[i]))
            elif (s[j] >= s[i]) and (t[i] > t[j]):
                v = max(v, float(t[i] - t[j]))
        max_viols.append(v)
    return float(np.mean(max_viols))


def classify_episode_failure(ep_info: dict[str, Any]) -> str:
    if ep_info["released_success"] > 0.5:
        return "clean_success"
    if ep_info["ever_pinched"] < 0.5:
        return "miss_grasp"
    if ep_info["ever_lifted"] < 0.5:
        return "grasp_no_lift"
    if ep_info["min_bottle_to_bin_xy"] > 0.14:
        return "lift_no_transport"
    if ep_info["in_bin"] > 0.5:
        return "in_bin_not_released"
    return "rim_or_drop_miss"


def load_policy_actor(
    ckpt_zip: Path,
    vecnorm_pkl: Path,
    algo: str,
) -> Callable[[np.ndarray, Stage1BottlesRLEnv], np.ndarray]:
    dummy_raw = DummyVecEnv([lambda: make_train_env("theta_star", randomize=False)])
    vn = VecNormalize.load(str(vecnorm_pkl), dummy_raw)
    vn.training = False
    vn.norm_reward = False
    cls = PPO if algo == "ppo" else SAC
    model = cls.load(str(ckpt_zip), device="cpu")
    dummy_raw.close()

    def act_fn(obs: np.ndarray, _env: Stage1BottlesRLEnv) -> np.ndarray:
        o_n = vn.normalize_obs(obs[None, :])
        return model.predict(o_n, deterministic=True)[0][0]

    return act_fn


def evaluate_policy_on_domain(
    policy_spec: dict[str, Any],
    domain_name: str,
    n_episodes: int,
    seed_offset: int = 5000,
    collect_kinematics: bool = False,
) -> dict[str, Any]:
    if domain_name == "baseline_xml_dr":
        env: Stage1BottlesRLEnv = make_train_env("baseline_xml", randomize=True)
    elif domain_name == "theta_star_dr":
        env = make_train_env("theta_star", randomize=True)
    elif domain_name == "surrogate_real":
        env = SurrogateRealStage1Env(randomize=True)
    elif domain_name == "theta_star_nom":
        env = make_train_env("theta_star", randomize=False)
    else:
        raise ValueError(f"Unknown domain_name={domain_name!r}")

    reset_hook: Callable[[], None] | None = None
    if policy_spec["kind"] == "zero":
        act_fn: Callable[[np.ndarray, Stage1BottlesRLEnv], np.ndarray] = (
            lambda _o, _e: np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32)
        )
    elif policy_spec["kind"] == "oracle":
        oracle = JacobianIKOracle(env)
        reset_hook = oracle.reset
        act_fn = lambda o, _e: oracle.act(o)
    else:
        act_fn = load_policy_actor(
            Path(policy_spec["ckpt_zip"]),
            Path(policy_spec["vecnorm_pkl"]),
            policy_spec["algo"],
        )

    res = evaluate_policy_episodes(
        env,
        act_fn,
        n_episodes=n_episodes,
        seed_offset=seed_offset,
        reset_hook=reset_hook,
        collect_audit=True,
    )

    # Failure mode counts
    pe = res["per_episode"]
    fail_counts: dict[str, int] = {}
    for i in range(n_episodes):
        ep_rec = {
            "released_success": pe["released_success"][i],
            "in_bin": 1.0 if pe["released_success"][i] > 0.5 else 0.0,
            "ever_pinched": pe["ever_pinched"][i],
            "ever_lifted": pe["ever_lifted"][i],
            "min_bottle_to_bin_xy": pe["min_bottle_to_bin_xy"][i],
        }
        mode = classify_episode_failure(ep_rec)
        fail_counts[mode] = fail_counts.get(mode, 0) + 1

    kin_stats: dict[str, Any] | None = None
    if collect_kinematics:
        kin_stats = collect_proprioceptive_rollout_stats(
            env, act_fn, n_episodes=min(10, n_episodes), seed_offset=seed_offset + 500, reset_hook=reset_hook
        )

    env.close()
    ae = res["anti_exploit"]
    return {
        "policy_id": policy_spec["policy_id"],
        "domain": domain_name,
        "released_success_rate": round(res["released_success_rate"], 4),
        "ever_lifted_rate": round(res["ever_lifted_rate"], 4),
        "ever_pinched_rate": round(res["ever_pinched_rate"], 4),
        "mean_return": round(res["mean_episode_return"], 3),
        "mean_max_lift_m": round(res["mean_max_bottle_lift_m"], 4),
        "unstable_episodes": int(res["unstable_episodes"]),
        "failure_modes": fail_counts,
        "anti_exploit": {
            "max_pen_mm": round(ae["max_penetration_mm"], 2),
            "p95_pen_mm": round(ae["p95_step_penetration_mm"], 2),
            "pct_pen_gt_5mm": round(ae["pct_steps_pen_gt_5mm"], 2),
            "worst_pen_pair": ae["worst_penetration_pair"],
            "nyquist_psd_pct": round(ae["nyquist_upper25_psd_pct"], 2),
            "pct_torque_sat_95": round(ae["pct_steps_any_torque_sat_95"], 2),
            "max_torque_ratio": round(ae["max_torque_ratio"], 3),
        },
        "kinematics": kin_stats,
    }


# =============================================================================
# 4. Stage C: Real ABC-130K Proprioceptive Alignment (Wasserstein-1 & RBF-MMD)
# =============================================================================


def load_real_proprioceptive_features() -> dict[str, np.ndarray]:
    """Extract left-arm dynamic features from all 6 real ABC-130K episodes."""
    vel_list: list[np.ndarray] = []
    acc_list: list[np.ndarray] = []
    slew_list: list[np.ndarray] = []
    grip_list: list[np.ndarray] = []

    for ep_id in REAL_EPISODE_IDS:
        arr = np.fromfile(EPISODES_DIR / ep_id / "states_actions.bin", dtype=np.float64).reshape(-1, 28)
        s_left = arr[:, 0:6]
        a_left = arr[:, 14:20]
        g_left = arr[:, 6]
        dq = np.diff(s_left, axis=0) * 30.0
        ddq = np.diff(dq, axis=0) * 30.0
        da = np.diff(a_left, axis=0)
        vel_list.append(np.abs(dq))
        acc_list.append(np.abs(ddq))
        slew_list.append(np.abs(da))
        grip_list.append(g_left)

    vel = np.vstack(vel_list)
    acc = np.vstack(acc_list)
    slew = np.vstack(slew_list)
    grip = np.concatenate(grip_list)
    # Compact 13D per-step dynamic feature vector for RBF-MMD: |dq|(6), |da|(6), grip(1)
    n_min = min(len(vel), len(slew), len(grip) - 1)
    feat = np.hstack([vel[:n_min], slew[:n_min], grip[1 : n_min + 1, None]])
    return {"abs_vel": vel, "abs_acc": acc, "abs_slew": slew, "grip": grip, "feat_13d": feat}


def collect_proprioceptive_rollout_stats(
    env: Stage1BottlesRLEnv,
    act_fn: Callable[[np.ndarray, Stage1BottlesRLEnv], np.ndarray],
    n_episodes: int,
    seed_offset: int,
    reset_hook: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Collect closed-loop left-arm proprioceptive distributions & safety envelope compliance."""
    vel_all: list[np.ndarray] = []
    acc_all: list[np.ndarray] = []
    slew_all: list[np.ndarray] = []
    grip_all: list[np.ndarray] = []
    feat_all: list[np.ndarray] = []

    total_steps = 0
    safe_slew_steps = 0
    safe_torque_steps = 0
    safe_z_steps = 0

    left_dof = env.base_env._left_arm_dof_adr
    torque_lim = env._left_torque_limits

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        if reset_hook is not None:
            reset_hook()
        q_traj = [env.base_env.get_arm_state()[0:7]]
        cmd_traj = [env._left_target_q.copy()]
        for _ in range(env.max_episode_steps):
            a = np.asarray(act_fn(obs, env), dtype=np.float32)
            prev_cmd = env._left_target_q.copy()
            obs, _, term, trunc, _ = env.step(a)
            st = env.base_env.get_arm_state()[0:7]
            q_traj.append(st)
            cmd_traj.append(env._left_target_q.copy())

            total_steps += 1
            step_slew = float(np.max(np.abs(env._left_target_q - prev_cmd)))
            if step_slew <= 0.081:
                safe_slew_steps += 1
            t_ratio = float(np.max(np.abs(env.data.qfrc_actuator[left_dof]) / torque_lim))
            if t_ratio <= 0.70:
                safe_torque_steps += 1
            tcp_z = float(env.data.site_xpos[env.base_env._left_grasp_site_id][2])
            if tcp_z >= TABLE_SURFACE_Z - 0.005:
                safe_z_steps += 1
            if term or trunc:
                break

        Q = np.asarray(q_traj, dtype=np.float64)
        C = np.asarray(cmd_traj, dtype=np.float64)
        if len(Q) >= 4:
            dq = np.abs(np.diff(Q[:, :6], axis=0) * 30.0)
            ddq = np.abs(np.diff(np.diff(Q[:, :6], axis=0) * 30.0, axis=0) * 30.0)
            da = np.abs(np.diff(C, axis=0))
            g = Q[1:, 6]
            vel_all.append(dq)
            acc_all.append(ddq)
            slew_all.append(da)
            grip_all.append(g)
            feat_all.append(np.hstack([dq, da, g[:, None]]))

    if not vel_all:
        return {}
    vel = np.vstack(vel_all)
    acc = np.vstack(acc_all)
    slew = np.vstack(slew_all)
    grip = np.concatenate(grip_all)
    feat = np.vstack(feat_all)
    return {
        "abs_vel": vel,
        "abs_acc": acc,
        "abs_slew": slew,
        "grip": grip,
        "feat_13d": feat,
        "safety_envelope": {
            "pct_slew_le_008": round(100.0 * safe_slew_steps / max(total_steps, 1), 2),
            "pct_torque_le_70": round(100.0 * safe_torque_steps / max(total_steps, 1), 2),
            "pct_tcp_z_above_table": round(100.0 * safe_z_steps / max(total_steps, 1), 2),
            "mean_rms_accel_rad_s2": round(float(np.sqrt(np.mean(acc**2))), 3),
            "p95_vel_rad_s": round(float(np.percentile(vel, 95)), 3),
        },
    }


def compute_rbf_mmd2(X: np.ndarray, Y: np.ndarray, max_samples: int = 800, seed: int = 0) -> float:
    """Multi-bandwidth unbiased RBF MMD^2 on standardized 13D proprioceptive features."""
    rng = np.random.default_rng(seed)
    X_s = X[rng.choice(len(X), size=min(len(X), max_samples), replace=False)]
    Y_s = Y[rng.choice(len(Y), size=min(len(Y), max_samples), replace=False)]
    mu = np.mean(X_s, axis=0, keepdims=True)
    sd = np.std(X_s, axis=0, keepdims=True) + 1e-6
    Xn = (X_s - mu) / sd
    Yn = (Y_s - mu) / sd

    def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        aa = np.sum(A * A, axis=1, keepdims=True)
        bb = np.sum(B * B, axis=1, keepdims=True).T
        return np.maximum(0.0, aa + bb - 2.0 * (A @ B.T))

    d_xx = _sq_dists(Xn, Xn)
    d_yy = _sq_dists(Yn, Yn)
    d_xy = _sq_dists(Xn, Yn)
    med = float(np.median(d_xy))
    if med < 1e-6:
        med = 1.0
    mmd2 = 0.0
    for scale in (0.5, 1.0, 2.0, 4.0):
        gamma = 1.0 / (2.0 * scale * med)
        Kxx = np.exp(-gamma * d_xx)
        Kyy = np.exp(-gamma * d_yy)
        Kxy = np.exp(-gamma * d_xy)
        np.fill_diagonal(Kxx, 0.0)
        np.fill_diagonal(Kyy, 0.0)
        n_x, n_y = len(Xn), len(Yn)
        term = (
            Kxx.sum() / max(n_x * (n_x - 1), 1)
            + Kyy.sum() / max(n_y * (n_y - 1), 1)
            - 2.0 * Kxy.mean()
        )
        mmd2 += float(term)
    return float(max(0.0, mmd2 / 4.0))


def compute_alignment_vs_real(
    real_feats: dict[str, np.ndarray], sim_kin: dict[str, Any]
) -> dict[str, Any]:
    if not sim_kin:
        return {}
    w1_vel = float(
        np.mean(
            [
                wasserstein_distance(real_feats["abs_vel"][:, j], sim_kin["abs_vel"][:, j])
                for j in range(6)
            ]
        )
    )
    w1_slew = float(
        np.mean(
            [
                wasserstein_distance(real_feats["abs_slew"][:, j], sim_kin["abs_slew"][:, j])
                for j in range(6)
            ]
        )
    )
    w1_grip = float(wasserstein_distance(real_feats["grip"], sim_kin["grip"]))
    mmd = math.sqrt(compute_rbf_mmd2(real_feats["feat_13d"], sim_kin["feat_13d"]))
    return {
        "w1_joint_vel_rad_s": round(w1_vel, 4),
        "w1_action_slew_rad": round(w1_slew, 4),
        "w1_grip_norm": round(w1_grip, 4),
        "rbf_mmd": round(mmd, 4),
        "safety_envelope": sim_kin["safety_envelope"],
    }


# =============================================================================
# 5. Checkpoint Ladder Assembly, Plotting & Reporting
# =============================================================================


def build_checkpoint_ladder(run_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect a diverse weak-to-strong checkpoint ladder across algos, sims, and stages."""
    ladder: list[dict[str, Any]] = [
        {"policy_id": "floor_zero", "kind": "zero", "group": "Floor", "algo": "zero", "sim_mode": "none"},
        {"policy_id": "ceiling_ik_oracle", "kind": "oracle", "group": "Oracle", "algo": "oracle", "sim_mode": "none"},
    ]
    for rs in run_summaries:
        run_id = rs["run_id"]
        run_dir = CKPT_DIR / run_id
        # Pick up to 3 representative checkpoints per seed0 (early, nom_final, dr_final)
        # and dr_final for seeds 1..2 to create a rich 12-16 policy spectrum.
        zips = sorted(run_dir.glob("*.zip"))
        chosen: list[Path] = []
        if rs["seed"] == 0:
            step_zips = [z for z in zips if "_step" in z.name and "_nom_" in z.name]
            if step_zips:
                chosen.append(step_zips[0])
                if len(step_zips) >= 2:
                    chosen.append(step_zips[-1])
            nom_fin = run_dir / f"{run_id}_nom_final.zip"
            dr_fin = run_dir / f"{run_id}_dr_final.zip"
            if nom_fin.is_file():
                chosen.append(nom_fin)
            if dr_fin.is_file():
                chosen.append(dr_fin)
        else:
            dr_fin = run_dir / f"{run_id}_dr_final.zip"
            nom_fin = run_dir / f"{run_id}_nom_final.zip"
            if dr_fin.is_file():
                chosen.append(dr_fin)
            elif nom_fin.is_file():
                chosen.append(nom_fin)

        seen: set[str] = set()
        for zp in chosen:
            if zp.name in seen:
                continue
            seen.add(zp.name)
            vn = zp.with_name(zp.stem + "_vecnorm.pkl")
            if not vn.is_file():
                continue
            tag = zp.stem.replace(f"{run_id}_", "")
            ladder.append(
                {
                    "policy_id": f"{run_id}_{tag}",
                    "kind": "rl",
                    "group": f"{rs['algo'].upper()}_{rs['sim_mode']}",
                    "algo": rs["algo"],
                    "sim_mode": rs["sim_mode"],
                    "seed": rs["seed"],
                    "ckpt_zip": str(zp),
                    "vecnorm_pkl": str(vn),
                }
            )
    return ladder


def compute_ranking_metrics(
    eval_table: list[dict[str, Any]], sim_domain: str, target_domain: str = "surrogate_real"
) -> dict[str, Any]:
    s_vals = np.array([row[sim_domain]["released_success_rate"] for row in eval_table], dtype=np.float64)
    t_vals = np.array([row[target_domain]["released_success_rate"] for row in eval_table], dtype=np.float64)
    s_ret = np.array([row[sim_domain]["mean_return"] for row in eval_table], dtype=np.float64)
    t_ret = np.array([row[target_domain]["mean_return"] for row in eval_table], dtype=np.float64)

    def _safe_corr(fn: Callable[..., Any], a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return float("nan")
        val = fn(a, b)[0]
        return float(val) if np.isfinite(val) else float("nan")

    return {
        "n_policies": int(len(eval_table)),
        "success_spearman_rho": round(_safe_corr(spearmanr, s_vals, t_vals), 4),
        "success_pearson_r": round(_safe_corr(pearsonr, s_vals, t_vals), 4),
        "success_kendall_tau": round(_safe_corr(kendalltau, s_vals, t_vals), 4),
        "success_simpler_mmrv": round(compute_simpler_mmrv(s_vals, t_vals), 4),
        "success_mae": round(float(np.mean(np.abs(s_vals - t_vals))), 4),
        "return_spearman_rho": round(_safe_corr(spearmanr, s_ret, t_ret), 4),
        "return_pearson_r": round(_safe_corr(pearsonr, s_ret, t_ret), 4),
    }


def make_gate3_plots(metrics: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=160)
    fig.suptitle(
        "Phase 2: Pure-RL Gate 2.5 Ladder, Sim-to-Surrogate-Real Gate 3 Proxy & Real Proprioceptive Alignment",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Training learning curves (binary released_success %)
    ax = axes[0, 0]
    group_colors = {
        "ppo_theta_star": "#2b6cb0",
        "ppo_baseline_xml": "#dd6b20",
        "sac_theta_star": "#805ad5",
    }
    group_labels = {
        "ppo_theta_star": "PPO (Calibrated θ*)",
        "ppo_baseline_xml": "PPO (Baseline XML)",
        "sac_theta_star": "SAC (Calibrated θ*)",
    }
    plotted_groups: set[str] = set()
    for rs in metrics["training_runs"]:
        gk = f"{rs['algo']}_{rs['sim_mode']}"
        hist = rs["history_nom"] + rs["history_dr"]
        if not hist:
            continue
        xs = [h["step"] / 1e6 for h in hist]
        ys = [100.0 * h["released_success_rate"] for h in hist]
        lbl = group_labels.get(gk, gk) if gk not in plotted_groups else None
        plotted_groups.add(gk)
        ax.plot(xs, ys, "-o", markersize=3.5, alpha=0.8, color=group_colors.get(gk, "#4a5568"), label=lbl)
    ax.set_xlabel("Environment Steps (Millions, Nom → DR)")
    ax.set_ylabel("Binary released_success (%)")
    ax.set_ylim(-3, 108)
    ax.set_title("A. Pure-RL From Scratch Learning Curves (All Seeds)")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel B: Gate 3 Sim-to-Surrogate-Real Policy Ranking Scatter
    ax = axes[0, 1]
    ev = metrics["ladder_eval"]
    rk_base = metrics["ranking"]["baseline_xml_dr_vs_surrogate_real"]
    rk_cal = metrics["ranking"]["theta_star_dr_vs_surrogate_real"]
    x_base = [100.0 * r["baseline_xml_dr"]["released_success_rate"] for r in ev]
    x_cal = [100.0 * r["theta_star_dr"]["released_success_rate"] for r in ev]
    y_sur = [100.0 * r["surrogate_real"]["released_success_rate"] for r in ev]
    ax.plot([0, 100], [0, 100], "--", color="#a0aec0", linewidth=1.2, label="Ideal y = x")
    ax.scatter(
        x_base,
        y_sur,
        s=55,
        alpha=0.8,
        marker="s",
        color="#dd6b20",
        label=f"Baseline XML (ρ={rk_base['success_spearman_rho']:.2f}, MMRV={rk_base['success_simpler_mmrv']:.3f})",
    )
    ax.scatter(
        x_cal,
        y_sur,
        s=65,
        alpha=0.85,
        marker="o",
        color="#2b6cb0",
        label=f"Calibrated θ* (ρ={rk_cal['success_spearman_rho']:.2f}, MMRV={rk_cal['success_simpler_mmrv']:.3f})",
    )
    ax.set_xlabel("Evaluation Simulator Success Rate (%)")
    ax.set_ylabel("Unseen Surrogate-Real Success Rate (%)")
    ax.set_xlim(-4, 106)
    ax.set_ylim(-4, 106)
    ax.set_title("B. Gate 3 Proxy: Policy-Ranking Correlation vs. Surrogate-Real")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    # Panel C: Anti-Exploit Audit Across Trained RL Checkpoints (theta_star_dr)
    ax = axes[1, 0]
    rl_rows = [r for r in ev if r["kind"] == "rl"]
    if rl_rows:
        labels_c = [r["policy_id"].replace("ppo_", "P:").replace("sac_", "S:").replace("theta_star", "θ*").replace("baseline_xml", "B")[:18] for r in rl_rows]
        pen5 = [r["theta_star_dr"]["anti_exploit"]["pct_pen_gt_5mm"] for r in rl_rows]
        sat95 = [r["theta_star_dr"]["anti_exploit"]["pct_torque_sat_95"] for r in rl_rows]
        xi = np.arange(len(rl_rows))
        w = 0.36
        ax.bar(xi - w / 2, pen5, width=w, color="#e53e3e", label="Steps >5 mm Pen (%)")
        ax.bar(xi + w / 2, sat95, width=w, color="#d69e2e", label="Steps ≥95% Torque Sat (%)")
        ax.axhline(14.7, linestyle=":", color="#c53030", linewidth=1.3, label="Gate-2 Unpenalized PPO (14.7%)")
        ax.set_xticks(xi)
        ax.set_xticklabels(labels_c, rotation=35, ha="right", fontsize=7.2)
    ax.set_ylabel("Violation Rate (% of Steps)")
    ax.set_title("C. Anti-Exploit Red-Team Audit Across RL Ladder")
    ax.legend(fontsize=7.8)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Real ABC-130K Proprioceptive Alignment (Wasserstein-1 & RBF-MMD)
    ax = axes[1, 1]
    al_rows = [r for r in ev if r.get("real_alignment")]
    if al_rows:
        labels_d = [r["policy_id"].replace("ppo_", "P:").replace("sac_", "S:").replace("theta_star", "θ*").replace("baseline_xml", "B").replace("ceiling_ik_oracle", "IK Oracle").replace("floor_zero", "Zero")[:16] for r in al_rows]
        w1_v = [r["real_alignment"]["w1_joint_vel_rad_s"] for r in al_rows]
        mmd_v = [r["real_alignment"]["rbf_mmd"] for r in al_rows]
        xi = np.arange(len(al_rows))
        w = 0.38
        ax.bar(xi - w / 2, w1_v, width=w, color="#319795", label="W1 Joint Vel vs Real (rad/s)")
        ax.bar(xi + w / 2, mmd_v, width=w, color="#5a67d8", label="13D RBF-MMD vs Real")
        ax.set_xticks(xi)
        ax.set_xticklabels(labels_d, rotation=35, ha="right", fontsize=7.2)
    ax.set_ylabel("Distance to Real ABC-130K (Lower = Closer)")
    ax.set_title("D. Proprioceptive Alignment vs. Real YAM Episodes")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_gate3_report(metrics: dict[str, Any], out_path: Path) -> None:
    rk_b = metrics["ranking"]["baseline_xml_dr_vs_surrogate_real"]
    rk_c = metrics["ranking"]["theta_star_dr_vs_surrogate_real"]
    ev = metrics["ladder_eval"]

    lines: list[str] = []
    lines.append("# Phase 2 Overnight Report: Pure-RL Ladder, Sim2Sim Gate 3 Proxy & Real Proprioceptive Alignment")
    lines.append("")
    lines.append(
        "> **Epistemic Scope:** All RL training and Gate 3 ranking metrics below are **Sim-to-Surrogate-Real** "
        "(evaluated against an unseen RK4 + unmodeled stiction/delay/compliance/PET-size holdout simulator), "
        "**not physical YAM hardware transfer**. Only Section 4 (Wasserstein-1 / RBF-MMD proprioceptive alignment) "
        "compares directly against recorded physical YAM trajectories (`data/episodes/`)."
    )
    lines.append("")
    lines.append(f"- **Total Wall-Clock Runtime:** `{metrics['metadata']['total_runtime_s']/60.0:.1f} min` (`{metrics['metadata']['mode']}` mode)")
    lines.append(f"- **Artifacts:** [gate3_sim2sim_metrics.json](file://{RESULTS_DIR / 'gate3_sim2sim_metrics.json'}) · [gate3_sim2sim_plots.png](file://{RESULTS_DIR / 'gate3_sim2sim_plots.png'})")
    lines.append("")
    lines.append("## 1. Gate 3 Proxy: Policy-Ranking Predictive Validity (`Eval Sim` vs. `Unseen Surrogate-Real`)")
    lines.append("")
    lines.append("| Evaluation Simulator | Policies Ranked | Success Spearman ρ | Success Pearson r | Success Kendall τ | SIMPLER MMRV (↓) | Success MAE (↓) | Return Spearman ρ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **Baseline XML (29.41 Hz, uncalibrated, DR)** | `{rk_b['n_policies']}` | `{rk_b['success_spearman_rho']:.3f}` | "
        f"`{rk_b['success_pearson_r']:.3f}` | `{rk_b['success_kendall_tau']:.3f}` | **`{rk_b['success_simpler_mmrv']:.4f}`** | "
        f"`{rk_b['success_mae']:.3f}` | `{rk_b['return_spearman_rho']:.3f}` |"
    )
    lines.append(
        f"| **Calibrated θ* (30.00 Hz, Gate-1 SysID, DR)** | `{rk_c['n_policies']}` | **`{rk_c['success_spearman_rho']:.3f}`** | "
        f"**`{rk_c['success_pearson_r']:.3f}`** | **`{rk_c['success_kendall_tau']:.3f}`** | **`{rk_c['success_simpler_mmrv']:.4f}`** | "
        f"`{rk_c['success_mae']:.3f}` | `{rk_c['return_spearman_rho']:.3f}` |"
    )
    lines.append("")
    lines.append("## 2. Transfer Comparison: Policies Trained on Baseline XML vs. Calibrated θ* (Final DR Checkpoints)")
    lines.append("")
    lines.append("| Training Group | Mean Eval on θ* DR (%) | Mean Eval on Surrogate-Real (%) | Mean Pen >5mm (%) | Mean Torque Sat ≥95% (%) |")
    lines.append("|---|---:|---:|---:|---:|")
    for grp in ("PPO_theta_star", "PPO_baseline_xml", "SAC_theta_star"):
        fin_rows = [r for r in ev if r["group"] == grp and "dr_final" in r["policy_id"]]
        if not fin_rows:
            fin_rows = [r for r in ev if r["group"] == grp]
        if not fin_rows:
            continue
        m_th = 100.0 * float(np.mean([r["theta_star_dr"]["released_success_rate"] for r in fin_rows]))
        m_sr = 100.0 * float(np.mean([r["surrogate_real"]["released_success_rate"] for r in fin_rows]))
        m_pen = float(np.mean([r["theta_star_dr"]["anti_exploit"]["pct_pen_gt_5mm"] for r in fin_rows]))
        m_sat = float(np.mean([r["theta_star_dr"]["anti_exploit"]["pct_torque_sat_95"] for r in fin_rows]))
        lines.append(f"| `{grp}` ({len(fin_rows)} ckpts) | `{m_th:.1f}%` | **`{m_sr:.1f}%`** | `{m_pen:.2f}%` | `{m_sat:.2f}%` |")

    lines.append("")
    lines.append("## 3. Full Weak-to-Strong Checkpoint Ladder & Anti-Exploit Audit")
    lines.append("")
    lines.append("| Policy ID | Group | Baseline DR Succ | θ* DR Succ | Surrogate-Real Succ | Pen >5mm (%) | Torque Sat ≥95% (%) | Nyquist PSD (%) | Top Surrogate-Real Mode |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in ev:
        ae = r["theta_star_dr"]["anti_exploit"]
        fm = r["surrogate_real"]["failure_modes"]
        top_mode = max(fm.items(), key=lambda kv: kv[1])[0] if fm else "none"
        lines.append(
            f"| `{r['policy_id']}` | `{r['group']}` | `{100*r['baseline_xml_dr']['released_success_rate']:.1f}%` | "
            f"`{100*r['theta_star_dr']['released_success_rate']:.1f}%` | **`{100*r['surrogate_real']['released_success_rate']:.1f}%`** | "
            f"`{ae['pct_pen_gt_5mm']:.2f}%` | `{ae['pct_torque_sat_95']:.2f}%` | `{ae['nyquist_psd_pct']:.2f}%` | `{top_mode}` |"
        )

    lines.append("")
    lines.append("## 4. Real ABC-130K Proprioceptive Distribution Alignment & Hardware Safety Envelope")
    lines.append("")
    lines.append("| Policy ID | W1 Joint Vel (rad/s) | W1 Slew (rad) | W1 Grip (norm) | 13D RBF-MMD | Safe Slew ≤0.08 (%) | Safe Torque ≤70% (%) | Safe TCP Z (%) | RMS Accel (rad/s²) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in ev:
        al = r.get("real_alignment")
        if not al:
            continue
        se = al["safety_envelope"]
        lines.append(
            f"| `{r['policy_id']}` | `{al['w1_joint_vel_rad_s']:.3f}` | `{al['w1_action_slew_rad']:.4f}` | "
            f"`{al['w1_grip_norm']:.3f}` | `{al['rbf_mmd']:.3f}` | `{se['pct_slew_le_008']:.1f}%` | "
            f"`{se['pct_torque_le_70']:.1f}%` | `{se['pct_tcp_z_above_table']:.1f}%` | `{se['mean_rms_accel_rad_s2']:.2f}` |"
        )

    lines.append("")
    lines.append(f"![Gate 3 Overnight Results](file://{RESULTS_DIR / 'gate3_sim2sim_plots.png'})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 6. Main Orchestrator
# =============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (~2-3 min) to verify full pipeline.")
    p.add_argument("--eval-only", action="store_true", help="Skip training and run Stage B/C on saved checkpoints.")
    p.add_argument("--max-workers", type=int, default=3, help="Parallel training worker processes.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        tasks = [
            {
                "run_id": "ppo_theta_star_s0",
                "algo": "ppo",
                "sim_mode": "theta_star",
                "seed": 0,
                "nom_steps": 60_000,
                "dr_steps": 30_000,
                "n_envs": 4,
                "eval_episodes": 6,
                "milestones_nom": [30_000],
                "milestones_dr": [30_000],
            },
            {
                "run_id": "ppo_baseline_xml_s0",
                "algo": "ppo",
                "sim_mode": "baseline_xml",
                "seed": 0,
                "nom_steps": 60_000,
                "dr_steps": 30_000,
                "n_envs": 4,
                "eval_episodes": 6,
                "milestones_nom": [30_000],
                "milestones_dr": [30_000],
            },
        ]
        eval_eps_stage_b = 10
    else:
        # Full overnight schedule (~3.5-5.0h on Apple M5 10-core CPU)
        tasks = []
        for sim_mode in ("theta_star", "baseline_xml"):
            for seed in (0, 1, 2):
                tasks.append(
                    {
                        "run_id": f"ppo_{sim_mode}_s{seed}",
                        "algo": "ppo",
                        "sim_mode": sim_mode,
                        "seed": seed,
                        "nom_steps": 3_000_000,
                        "dr_steps": 2_000_000,
                        "n_envs": 6,
                        "eval_episodes": 15,
                        "milestones_nom": [300_000, 1_000_000, 2_000_000],
                        "milestones_dr": [500_000, 1_200_000],
                    }
                )
        for seed in (0, 1):
            tasks.append(
                {
                    "run_id": f"sac_theta_star_s{seed}",
                    "algo": "sac",
                    "sim_mode": "theta_star",
                    "seed": seed,
                    "nom_steps": 800_000,
                    "dr_steps": 400_000,
                    "n_envs": 2,
                    "eval_episodes": 15,
                    "milestones_nom": [250_000, 500_000],
                    "milestones_dr": [200_000],
                }
            )
        eval_eps_stage_b = 40

    # Stage A: Pure RL Training
    run_summaries: list[dict[str, Any]] = []
    if args.eval_only:
        for t in tasks:
            marker = CKPT_DIR / t["run_id"] / "run_summary.json"
            if marker.is_file():
                run_summaries.append(json.loads(marker.read_text(encoding="utf-8")))
    else:
        print(f"[gate3] Stage A: Launching {len(tasks)} training runs (max_workers={args.max_workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(train_single_run, t): t["run_id"] for t in tasks}
            for fut in as_completed(futs):
                rid = futs[fut]
                try:
                    run_summaries.append(fut.result())
                except Exception as exc:
                    print(f"[gate3] ERROR in {rid}: {exc!r}", file=sys.stderr, flush=True)
                    raise
        run_summaries.sort(key=lambda r: r["run_id"])

    # Stage B & C: Gate 3 Proxy Evaluation + Real ABC-130K Proprioceptive Alignment
    ladder = build_checkpoint_ladder(run_summaries)
    print(f"[gate3] Stage B/C: Evaluating {len(ladder)} policies across 3 domains ({eval_eps_stage_b} eps each)...", flush=True)
    real_feats = load_real_proprioceptive_features()

    eval_table: list[dict[str, Any]] = []
    for pspec in ladder:
        pid = pspec["policy_id"]
        r_base = evaluate_policy_on_domain(pspec, "baseline_xml_dr", eval_eps_stage_b, seed_offset=5000)
        r_cal = evaluate_policy_on_domain(
            pspec, "theta_star_dr", eval_eps_stage_b, seed_offset=5000, collect_kinematics=True
        )
        r_sur = evaluate_policy_on_domain(pspec, "surrogate_real", eval_eps_stage_b, seed_offset=6000)
        real_align = compute_alignment_vs_real(real_feats, r_cal["kinematics"] or {})
        r_cal.pop("kinematics", None)
        r_base.pop("kinematics", None)
        r_sur.pop("kinematics", None)
        row = {
            "policy_id": pid,
            "kind": pspec["kind"],
            "group": pspec["group"],
            "algo": pspec["algo"],
            "sim_mode": pspec["sim_mode"],
            "baseline_xml_dr": r_base,
            "theta_star_dr": r_cal,
            "surrogate_real": r_sur,
            "real_alignment": real_align,
        }
        eval_table.append(row)
        print(
            f"  [eval] {pid:32s} | base={100*r_base['released_success_rate']:5.1f}% "
            f"theta*={100*r_cal['released_success_rate']:5.1f}% sur={100*r_sur['released_success_rate']:5.1f}% "
            f"pen5={r_cal['anti_exploit']['pct_pen_gt_5mm']:4.1f}% sat={r_cal['anti_exploit']['pct_torque_sat_95']:4.1f}% "
            f"mmd={real_align.get('rbf_mmd', float('nan')):.3f}",
            flush=True,
        )

    ranking = {
        "baseline_xml_dr_vs_surrogate_real": compute_ranking_metrics(eval_table, "baseline_xml_dr", "surrogate_real"),
        "theta_star_dr_vs_surrogate_real": compute_ranking_metrics(eval_table, "theta_star_dr", "surrogate_real"),
    }

    total_runtime_s = time.perf_counter() - t0
    metrics = {
        "metadata": {
            "script": "scripts/run_gate3_overnight.py",
            "mode": "smoke" if args.smoke else "overnight_full",
            "total_runtime_s": round(total_runtime_s, 1),
            "eval_episodes_stage_b": eval_eps_stage_b,
        },
        "training_runs": run_summaries,
        "ranking": ranking,
        "ladder_eval": eval_table,
    }

    json_path = RESULTS_DIR / "gate3_sim2sim_metrics.json"
    png_path = RESULTS_DIR / "gate3_sim2sim_plots.png"
    md_path = RESULTS_DIR / "gate3_sim2sim_report.md"

    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_gate3_plots(metrics, png_path)
    write_gate3_report(metrics, md_path)

    print(f"[gate3] COMPLETE in {total_runtime_s/60.0:.1f} min -> {md_path}", flush=True)
    print(f"  Ranking Baseline XML vs Surrogate-Real: {ranking['baseline_xml_dr_vs_surrogate_real']}", flush=True)
    print(f"  Ranking Calibrated θ* vs Surrogate-Real: {ranking['theta_star_dr_vs_surrogate_real']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
