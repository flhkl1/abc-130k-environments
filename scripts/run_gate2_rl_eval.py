"""Gate 2 RL Experiment, Multi-Seed Benchmarking, and Anti-Exploit Red-Team Suite.

Runs the full Gate 2 validation suite on `Stage1BottlesRLEnv` (calibrated theta* physics):
  1. Floor & Ceiling Bracketing (Zero-Action, Uniform-Random, Scripted Jacobian-IK Oracle
     on nominal and DR, plus empirical DR-without-mj_setConst stability diagnostic).
  2. Multi-seed RL Training & Evaluation (PPO x 3 seeds @ 150k steps, SAC x 3 seeds @ 60k
     steps) with rliable-style IQM + 95% stratified bootstrap CIs, zero-shot DR eval, and
     staged-DR fine-tuning.
  3. Automated Anti-Exploit & Physics Red-Team Audit (SAPU-style contact penetration,
     upper-25% Nyquist action PSD chatter, >=95% actuator torque saturation) + 6-regime
     solver-perturbation & negative-control sensitivity matrix.
  4. Saves structured metrics (`results/gate2_rl_metrics.json`), publication 2x2 figure
     (`results/gate2_learning_curves.png`), and prints a complete verification summary.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is on sys.path for both main and spawned worker processes
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from env.stage1_rl_wrapper import (
    CALIBRATED_ACTION_DELAY_STEPS,
    CALIBRATED_ACTION_LPF_ALPHA,
    CALIBRATED_ARM_GRAVCOMP,
    CALIBRATED_ARM_KP,
    CALIBRATED_ARM_KV,
    CALIBRATED_CONTROL_DECIMATION,
    CALIBRATED_PHYSICS_DT,
    JOINT_DELTA_SCALE_RAD,
    Stage1BottlesRLEnv,
    make_calibrated_physics_config,
)

RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINT_DIR = Path("/tmp/abc_gate2_checkpoints")

SEEDS = [0, 1, 2]
PPO_TOTAL_STEPS = 150_000
PPO_EVAL_FREQ = 15_000
PPO_N_ENVS = 8
SAC_TOTAL_STEPS = 60_000
SAC_EVAL_FREQ = 6_000
DR_FINETUNE_PPO_STEPS = 40_000
DR_FINETUNE_SAC_STEPS = 20_000

EVAL_EPISODES_CURVE = 10
EVAL_EPISODES_BRACKET = 20
EVAL_EPISODES_AUDIT = 10


# =============================================================================
# 1. Scripted Jacobian-IK Oracle (operates through the exact 7D RL action space)
# =============================================================================


class JacobianIKOracle:
    """Damped-least-squares Jacobian IK state machine operating strictly via the 7D RL interface."""

    def __init__(self, env: Stage1BottlesRLEnv) -> None:
        self.env = env
        self.base = env.base_env
        self.tip_offset_local = np.array([0.044, 0.0, -0.005], dtype=np.float64)
        self.z_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        zt = np.array([0.55, -0.40, -0.73], dtype=np.float64)
        self.z_transport = zt / np.linalg.norm(zt)
        self.phase = 0
        self.phase_timer = 0
        self.prev_tip: np.ndarray | None = None
        self.R_grasp = np.eye(3, dtype=np.float64)
        self.grasp_xy = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.phase = 0
        self.phase_timer = 0
        self.prev_tip = None
        b1_id = self.base._bottle_body_ids["bottle_1"]
        site_id = self.base._left_grasp_site_id
        b1_mat = self.base.data.xmat[b1_id].reshape(3, 3)
        b1_axis = b1_mat[:, 2].copy()
        b1_axis[2] = 0.0
        b1_axis /= max(float(np.linalg.norm(b1_axis)), 1e-6)
        R_init = self.base.data.site_xmat[site_id].reshape(3, 3).copy()
        cand1_x = b1_axis
        cand1_y = np.cross(self.z_down, cand1_x)
        if float(np.dot(cand1_y, R_init[:, 1])) < 0.0:
            x_des, y_des = -cand1_x, -cand1_y
        else:
            x_des, y_des = cand1_x, cand1_y
        self.R_grasp = np.column_stack([x_des, y_des, self.z_down])
        self.grasp_xy = self.base.data.xpos[b1_id][:2].copy()

    def _solve_ik(
        self,
        q_seed: np.ndarray,
        des_tip: np.ndarray,
        R_des: np.ndarray | None = None,
        z_des: np.ndarray | None = None,
        n_iters: int = 10,
    ) -> np.ndarray:
        fk = self.base._fk_data
        m = self.base.model
        dof_adr = self.base._left_arm_dof_adr
        qpos_adr = self.base._left_arm_qpos_adr
        site_id = self.base._left_grasp_site_id
        jlow, jhigh = self.env._left_jnt_low, self.env._left_jnt_high

        q = q_seed.copy()
        fk.qpos[:] = self.base.data.qpos[:]
        for _ in range(n_iters):
            fk.qpos[qpos_adr] = q
            mujoco.mj_kinematics(m, fk)
            mujoco.mj_comPos(m, fk)
            R_cur = fk.site_xmat[site_id].reshape(3, 3)
            r_off = R_cur @ self.tip_offset_local
            p_tip = fk.site_xpos[site_id] + r_off
            e_pos = des_tip - p_tip

            jacp = np.zeros((3, m.nv), dtype=np.float64)
            jacr = np.zeros((3, m.nv), dtype=np.float64)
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
                J = np.vstack([Jp_tip, Jr])
                e = np.concatenate([e_pos, 0.5 * e_rot])
            else:
                e_rot = np.cross(R_cur[:, 2], z_des)
                J = np.vstack([Jp_tip, 0.35 * Jr])
                e = np.concatenate([e_pos, 0.35 * 0.5 * e_rot])

            dq = J.T @ np.linalg.solve(J @ J.T + (0.04**2) * np.eye(6), e)
            q = np.clip(q + dq, jlow, jhigh)
        return q

    def act(self, obs: np.ndarray | None = None) -> np.ndarray:
        del obs
        b1_id = self.base._bottle_body_ids["bottle_1"]
        site_id = self.base._left_grasp_site_id
        b1_cyl = self.base.data.xpos[b1_id].copy()
        bin_pos = self.base.data.xpos[self.base._bin_body_id].copy()
        R_cur = self.base.data.site_xmat[site_id].reshape(3, 3).copy()
        p_tip = self.base.data.site_xpos[site_id] + R_cur @ self.tip_offset_local
        tip_speed = (
            0.0
            if self.prev_tip is None
            else float(np.linalg.norm(p_tip - self.prev_tip)) * 30.0
        )
        self.prev_tip = p_tip.copy()

        grip_act = 1.0
        speed_cap = 1.0
        use_R: np.ndarray | None = self.R_grasp
        use_z: np.ndarray | None = None

        if self.phase == 0:
            des_tip = np.array([b1_cyl[0], b1_cyl[1], 0.90], dtype=np.float64)
            if (
                np.linalg.norm(p_tip - des_tip) < 0.025
                and np.linalg.norm(R_cur[:, 2] - self.z_down) < 0.22
            ):
                self.phase = 1
        elif self.phase == 1:
            des_tip = np.array([b1_cyl[0], b1_cyl[1], 0.778], dtype=np.float64)
            speed_cap = 0.8
            if np.linalg.norm(p_tip - des_tip) < 0.016:
                self.phase = 2
                self.phase_timer = 0
                self.grasp_xy = b1_cyl[:2].copy()
        elif self.phase == 2:
            des_tip = np.array([self.grasp_xy[0], self.grasp_xy[1], 0.778], dtype=np.float64)
            grip_act = -0.35
            self.phase_timer += 1
            if self.phase_timer >= 7:
                self.phase = 3
        elif self.phase == 3:
            des_tip = np.array([self.grasp_xy[0], self.grasp_xy[1], 1.08], dtype=np.float64)
            grip_act = -0.35
            use_R, use_z = None, self.z_transport
            speed_cap = 0.65
            if p_tip[2] > 1.02:
                self.phase = 4
        elif self.phase == 4:
            des_tip = np.array([bin_pos[0], bin_pos[1], 1.07], dtype=np.float64)
            grip_act = -0.35
            use_R, use_z = None, self.z_transport
            speed_cap = 0.60
            if (
                np.linalg.norm(p_tip[:2] - bin_pos[:2]) < 0.035
                and p_tip[2] > 1.01
                and tip_speed < 0.20
            ):
                self.phase = 5
                self.phase_timer = 0
        else:
            des_tip = np.array([bin_pos[0], bin_pos[1], 1.07], dtype=np.float64)
            grip_act = 1.0
            use_R, use_z = None, self.z_transport
            speed_cap = 0.40
            self.phase_timer += 1

        q_des = self._solve_ik(
            self.env._left_target_q, des_tip, R_des=use_R, z_des=use_z
        )
        a = np.zeros(7, dtype=np.float32)
        a[:6] = np.clip(
            (q_des - self.env._left_target_q) / JOINT_DELTA_SCALE_RAD,
            -speed_cap,
            speed_cap,
        )
        a[6] = grip_act
        return a


# =============================================================================
# 2. rliable-style IQM & Stratified Bootstrap CI utilities
# =============================================================================


def compute_iqm(values: np.ndarray) -> float:
    """Interquartile Mean (trimmed mean over middle 50%, matching rliable.metrics.aggregate_iqm)."""
    arr = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = len(arr)
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(arr))
    q25 = 0.25 * n
    q75 = 0.75 * n
    # Exact fractional-index weighting for middle 50%
    weights = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(float(i), q25)
        hi = min(float(i + 1), q75)
        if hi > lo:
            weights[i] = hi - lo
    return float(np.sum(arr * weights) / np.sum(weights))


def stratified_bootstrap_iqm(
    per_seed_episodes: list[list[float]],
    n_resamples: int = 1000,
    rng_seed: int = 42,
) -> dict[str, float]:
    """Compute IQM + 95% stratified bootstrap CI across (n_seeds x n_episodes) scores."""
    mat = np.asarray(per_seed_episodes, dtype=np.float64)  # shape: (n_seeds, n_eps)
    point_iqm = compute_iqm(mat.ravel())
    mean_val = float(np.mean(mat))
    std_seed = float(np.std(np.mean(mat, axis=1), ddof=1)) if mat.shape[0] > 1 else 0.0

    rng = np.random.default_rng(rng_seed)
    n_seeds, n_eps = mat.shape
    boot_iqms = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        # Stratified resample: resample seeds with replacement, and episodes within each seed
        seed_idx = rng.integers(0, n_seeds, size=n_seeds)
        sample = np.empty((n_seeds, n_eps), dtype=np.float64)
        for s_out, s_in in enumerate(seed_idx):
            ep_idx = rng.integers(0, n_eps, size=n_eps)
            sample[s_out] = mat[s_in, ep_idx]
        boot_iqms[b] = compute_iqm(sample.ravel())

    ci_lo, ci_hi = np.percentile(boot_iqms, [2.5, 97.5])
    return {
        "iqm": float(point_iqm),
        "ci_low": float(ci_lo),
        "ci_high": float(ci_hi),
        "mean": float(mean_val),
        "seed_std": float(std_seed),
    }


def bootstrap_ci_1d(
    values: list[float], n_resamples: int = 1000, rng_seed: int = 42
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(rng_seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(arr[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "iqm": compute_iqm(arr),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "ci_low": float(ci_lo),
        "ci_high": float(ci_hi),
    }


# =============================================================================
# 3. Policy Evaluation & Anti-Exploit Audit Utilities
# =============================================================================


def evaluate_policy_episodes(
    env: Stage1BottlesRLEnv,
    action_fn: Callable[[np.ndarray, Stage1BottlesRLEnv], np.ndarray],
    n_episodes: int,
    seed_offset: int = 1000,
    reset_hook: Callable[[], None] | None = None,
    collect_audit: bool = False,
) -> dict[str, Any]:
    """Evaluate a policy deterministically on `n_episodes` and optionally run anti-exploit audit."""
    episodes_data: list[dict[str, Any]] = []

    # Anti-exploit accumulators
    all_step_max_pen_mm: list[float] = []
    worst_pen_mm = 0.0
    worst_pen_pair = "none"
    ep_psd_upper25_fracs: list[float] = []
    ep_psd_upper25_arm_fracs: list[float] = []
    ep_action_diff_l2: list[float] = []
    total_steps = 0
    steps_any_sat = 0
    joint_steps_sat = 0
    max_torque_ratio = 0.0
    unstable_episodes = 0

    left_dof_adr = env.base_env._left_arm_dof_adr
    left_act_ids = env.base_env._left_arm_act_ids
    torque_limits = np.abs(env.model.actuator_forcerange[left_act_ids, 1]).astype(
        np.float64
    )  # [28, 28, 28, 10, 10, 10]

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        if reset_hook is not None:
            reset_hook()

        ep_ret = 0.0
        comp_sums: dict[str, float] = {
            "r_reach": 0.0,
            "r_grasp": 0.0,
            "r_lift": 0.0,
            "r_transport": 0.0,
            "r_release_bonus": 0.0,
            "r_smoothness": 0.0,
        }
        actions_traj: list[np.ndarray] = []
        ep_unstable = False
        last_info: dict[str, Any] = {}

        for step in range(env.max_episode_steps):
            a = np.asarray(action_fn(obs, env), dtype=np.float32)
            obs, r, term, trunc, info = env.step(a)
            ep_ret += float(r)
            last_info = info
            for k, v in info["reward_components"].items():
                comp_sums[k] = comp_sums.get(k, 0.0) + float(v)

            if np.any(~np.isfinite(env.data.qvel)) or float(
                np.max(np.abs(env.data.qvel))
            ) > 100.0:
                ep_unstable = True

            if collect_audit:
                actions_traj.append(np.clip(a, -1.0, 1.0).astype(np.float64))
                total_steps += 1

                # 1. SAPU-style contact interpenetration scan
                step_pen_mm = 0.0
                ncon = int(env.data.ncon)
                if ncon > 0:
                    dists = env.data.contact[:ncon].dist
                    min_idx = int(np.argmin(dists))
                    min_d = float(dists[min_idx])
                    step_pen_mm = max(0.0, -min_d) * 1000.0
                    if step_pen_mm > worst_pen_mm:
                        worst_pen_mm = step_pen_mm
                        c = env.data.contact[min_idx]
                        b1 = mujoco.mj_id2name(
                            env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom1]
                        )
                        b2 = mujoco.mj_id2name(
                            env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom2]
                        )
                        worst_pen_pair = f"{b1}<->{b2}"
                all_step_max_pen_mm.append(step_pen_mm)

                # 2. Actuator torque saturation check (|qfrc_actuator| >= 95% of forcerange)
                qfrc_arm = np.abs(env.data.qfrc_actuator[left_dof_adr])
                ratios = qfrc_arm / torque_limits
                max_torque_ratio = max(max_torque_ratio, float(np.max(ratios)))
                sat_mask = ratios >= 0.95
                if np.any(sat_mask):
                    steps_any_sat += 1
                joint_steps_sat += int(np.sum(sat_mask))

            if term or trunc:
                break

        unstable_episodes += int(ep_unstable)

        if collect_audit and len(actions_traj) >= 8:
            A = np.asarray(actions_traj, dtype=np.float64)  # (T, 7)
            A_ac = A - np.mean(A, axis=0, keepdims=True)
            freqs = np.fft.rfftfreq(A_ac.shape[0], d=1.0 / 30.0)
            psd = np.abs(np.fft.rfft(A_ac, axis=0)) ** 2  # (F, 7)
            # Exclude DC (freq == 0)
            ac_mask = freqs > 0.0
            upper25_mask = freqs >= 11.25  # upper 25% of [0, 15 Hz] Nyquist band
            total_p = float(np.sum(psd[ac_mask]))
            upper_p = float(np.sum(psd[upper25_mask]))
            ep_psd_upper25_fracs.append(upper_p / total_p if total_p > 1e-12 else 0.0)

            total_p_arm = float(np.sum(psd[ac_mask, :6]))
            upper_p_arm = float(np.sum(psd[upper25_mask, :6]))
            ep_psd_upper25_arm_fracs.append(
                upper_p_arm / total_p_arm if total_p_arm > 1e-12 else 0.0
            )
            diffs = np.linalg.norm(np.diff(A, axis=0), axis=1)
            ep_action_diff_l2.append(float(np.mean(diffs)))

        episodes_data.append(
            {
                "released_success": float(last_info.get("released_success", False)),
                "in_bin": float(last_info.get("in_bin", False)),
                "ever_pinched": float(last_info.get("ever_pinched", False)),
                "ever_lifted": float(last_info.get("ever_lifted", False)),
                "max_bottle_lift_m": float(last_info.get("max_bottle_lift_m", 0.0)),
                "min_bottle_to_bin_xy": float(
                    last_info.get("min_bottle_to_bin_xy", float("inf"))
                ),
                "episode_return": float(ep_ret),
                "episode_length": int(last_info.get("step_count", env.max_episode_steps)),
                "reward_components": comp_sums,
                "unstable": bool(ep_unstable),
            }
        )

    def _col(key: str) -> list[float]:
        return [float(e[key]) for e in episodes_data]

    mean_components = {
        k: float(np.mean([e["reward_components"][k] for e in episodes_data]))
        for k in (
            "r_reach",
            "r_grasp",
            "r_lift",
            "r_transport",
            "r_release_bonus",
            "r_smoothness",
        )
    }

    summary: dict[str, Any] = {
        "n_episodes": n_episodes,
        "released_success_rate": float(np.mean(_col("released_success"))),
        "in_bin_rate": float(np.mean(_col("in_bin"))),
        "ever_pinched_rate": float(np.mean(_col("ever_pinched"))),
        "ever_lifted_rate": float(np.mean(_col("ever_lifted"))),
        "mean_max_bottle_lift_m": float(np.mean(_col("max_bottle_lift_m"))),
        "mean_min_bottle_to_bin_xy": float(np.mean(_col("min_bottle_to_bin_xy"))),
        "mean_episode_return": float(np.mean(_col("episode_return"))),
        "mean_episode_length": float(np.mean(_col("episode_length"))),
        "unstable_episodes": int(unstable_episodes),
        "reward_components_mean": mean_components,
        "per_episode": {
            "released_success": _col("released_success"),
            "ever_pinched": _col("ever_pinched"),
            "ever_lifted": _col("ever_lifted"),
            "max_bottle_lift_m": _col("max_bottle_lift_m"),
            "min_bottle_to_bin_xy": _col("min_bottle_to_bin_xy"),
            "episode_return": _col("episode_return"),
        },
        "bootstrap_ci": {
            "released_success": bootstrap_ci_1d(_col("released_success")),
            "ever_pinched": bootstrap_ci_1d(_col("ever_pinched")),
            "ever_lifted": bootstrap_ci_1d(_col("ever_lifted")),
            "episode_return": bootstrap_ci_1d(_col("episode_return")),
        },
    }

    if collect_audit:
        pen_arr = np.asarray(all_step_max_pen_mm, dtype=np.float64)
        summary["anti_exploit"] = {
            "total_steps_audited": int(total_steps),
            "max_penetration_mm": float(worst_pen_mm),
            "p95_step_penetration_mm": float(np.percentile(pen_arr, 95))
            if len(pen_arr) > 0
            else 0.0,
            "mean_step_penetration_mm": float(np.mean(pen_arr))
            if len(pen_arr) > 0
            else 0.0,
            "pct_steps_pen_gt_5mm": float(100.0 * np.mean(pen_arr > 5.0))
            if len(pen_arr) > 0
            else 0.0,
            "worst_penetration_pair": worst_pen_pair,
            "nyquist_upper25_psd_pct": float(100.0 * np.mean(ep_psd_upper25_fracs))
            if ep_psd_upper25_fracs
            else 0.0,
            "nyquist_upper25_psd_arm_pct": float(
                100.0 * np.mean(ep_psd_upper25_arm_fracs)
            )
            if ep_psd_upper25_arm_fracs
            else 0.0,
            "mean_action_delta_l2": float(np.mean(ep_action_diff_l2))
            if ep_action_diff_l2
            else 0.0,
            "pct_steps_any_torque_sat_95": float(
                100.0 * steps_any_sat / max(total_steps, 1)
            ),
            "pct_joint_steps_torque_sat_95": float(
                100.0 * joint_steps_sat / max(total_steps * 6, 1)
            ),
            "max_torque_ratio": float(max_torque_ratio),
        }

    return summary


# =============================================================================
# 4. Periodic Evaluation Callback & Parallel Seed Training Workers
# =============================================================================


class PeriodicGate2EvalCallback(BaseCallback):
    """Evaluates policy every `eval_freq` environment steps and tracks best checkpoint."""

    def __init__(
        self,
        eval_env: Stage1BottlesRLEnv,
        eval_freq: int,
        n_eval_episodes: int,
        best_model_path: Path,
        seed_offset: int,
    ) -> None:
        super().__init__(verbose=0)
        self.eval_env = eval_env
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.best_model_path = best_model_path
        self.seed_offset = int(seed_offset)
        self.next_eval_step = 0
        self.history: list[dict[str, Any]] = []
        self.best_score_tuple: tuple[float, float, float, float] = (-1.0, -1.0, -1.0, -1e9)

    def _run_eval(self, step: int) -> None:
        def _act(obs: np.ndarray, _env: Stage1BottlesRLEnv) -> np.ndarray:
            a, _ = self.model.predict(obs, deterministic=True)
            return a

        res = evaluate_policy_episodes(
            self.eval_env,
            _act,
            n_episodes=self.n_eval_episodes,
            seed_offset=self.seed_offset,
            collect_audit=False,
        )
        entry = {
            "timesteps": int(step),
            "released_success_rate": res["released_success_rate"],
            "ever_lifted_rate": res["ever_lifted_rate"],
            "ever_pinched_rate": res["ever_pinched_rate"],
            "mean_episode_return": res["mean_episode_return"],
            "mean_max_bottle_lift_m": res["mean_max_bottle_lift_m"],
            "mean_min_bottle_to_bin_xy": res["mean_min_bottle_to_bin_xy"],
            "reward_components_mean": res["reward_components_mean"],
            "per_episode": res["per_episode"],
        }
        self.history.append(entry)

        score_tuple = (
            float(res["released_success_rate"]),
            float(res["ever_lifted_rate"]),
            float(res["ever_pinched_rate"]),
            float(res["mean_episode_return"]),
        )
        if score_tuple > self.best_score_tuple:
            self.best_score_tuple = score_tuple
            self.model.save(str(self.best_model_path))

    def _on_training_start(self) -> None:
        self._run_eval(0)
        self.next_eval_step = self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval_step:
            self._run_eval(self.num_timesteps)
            while self.next_eval_step <= self.num_timesteps:
                self.next_eval_step += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        if not self.history or self.history[-1]["timesteps"] < self.num_timesteps:
            self._run_eval(self.num_timesteps)


def _train_single_seed_worker(args: tuple[str, int, int, int, str]) -> dict[str, Any]:
    """Top-level picklable worker that trains one PPO or SAC seed with 1 torch thread."""
    algo, seed, total_steps, eval_freq, ckpt_dir_str = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ckpt_dir = Path(ckpt_dir_str)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{algo.lower()}_seed{seed}_best"
    final_path = ckpt_dir / f"{algo.lower()}_seed{seed}_final"

    t0 = time.perf_counter()
    eval_env = Stage1BottlesRLEnv(randomize=False)

    if algo == "PPO":
        vec_env = DummyVecEnv(
            [
                (lambda idx=i: Stage1BottlesRLEnv(randomize=False))
                for i in range(PPO_N_ENVS)
            ]
        )
        model = PPO(
            "MlpPolicy",
            vec_env,
            n_steps=512,
            batch_size=256,
            n_epochs=5,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=dict(net_arch=[128, 128]),
            seed=seed,
            device="cpu",
            verbose=0,
        )
    elif algo == "SAC":
        train_env = Stage1BottlesRLEnv(randomize=False)
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_starts=2000,
            batch_size=256,
            buffer_size=100_000,
            train_freq=4,
            gradient_steps=2,
            learning_rate=3e-4,
            gamma=0.99,
            tau=0.005,
            ent_coef="auto",
            policy_kwargs=dict(net_arch=[128, 128]),
            seed=seed,
            device="cpu",
            verbose=0,
        )
    else:
        raise ValueError(f"Unknown algo: {algo}")

    cb = PeriodicGate2EvalCallback(
        eval_env=eval_env,
        eval_freq=eval_freq,
        n_eval_episodes=EVAL_EPISODES_CURVE,
        best_model_path=best_path,
        seed_offset=5000 + 100 * seed,
    )
    model.learn(total_timesteps=total_steps, callback=cb, progress_bar=False)
    model.save(str(final_path))
    wall_s = time.perf_counter() - t0

    eval_env.close()
    return {
        "algo": algo,
        "seed": seed,
        "total_steps": total_steps,
        "wall_time_s": float(wall_s),
        "steps_per_sec": float(total_steps / max(wall_s, 1e-6)),
        "best_model_path": str(best_path) + ".zip",
        "final_model_path": str(final_path) + ".zip",
        "best_score_tuple": list(cb.best_score_tuple),
        "eval_history": cb.history,
    }


def _finetune_dr_worker(args: tuple[str, str, int, str]) -> dict[str, Any]:
    """Fine-tune the best PPO or SAC checkpoint on randomize=True (Bucket 1 + Bucket 2 DR)."""
    algo, src_model_path, ft_steps, out_path_str = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()

    if algo == "PPO":
        vec_env = DummyVecEnv(
            [lambda: Stage1BottlesRLEnv(randomize=True) for _ in range(PPO_N_ENVS)]
        )
        model = PPO.load(src_model_path, env=vec_env, device="cpu")
        model.learn(total_timesteps=ft_steps, reset_num_timesteps=False, progress_bar=False)
    elif algo == "SAC":
        dr_env = Stage1BottlesRLEnv(randomize=True)
        model = SAC.load(src_model_path, env=dr_env, device="cpu")
        model.learning_starts = 500
        model.learn(total_timesteps=ft_steps, reset_num_timesteps=False, progress_bar=False)
    else:
        raise ValueError(f"Unknown algo: {algo}")

    model.save(out_path_str)
    wall_s = time.perf_counter() - t0

    eval_env = Stage1BottlesRLEnv(randomize=True)
    res = evaluate_policy_episodes(
        eval_env,
        lambda obs, _e: model.predict(obs, deterministic=True)[0],
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=9000,
        collect_audit=False,
    )
    eval_env.close()
    return {
        "algo": algo,
        "finetune_steps": ft_steps,
        "wall_time_s": float(wall_s),
        "model_path": out_path_str + ".zip",
        "eval_dr": res,
    }


# =============================================================================
# 5. Aggregation across seeds (rliable IQM + 95% stratified bootstrap CIs)
# =============================================================================


def aggregate_seed_curves(
    seed_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Align eval checkpoints across seeds and compute rliable IQM + 95% stratified CIs."""
    seed_results = sorted(seed_results, key=lambda x: x["seed"])
    min_len = min(len(r["eval_history"]) for r in seed_results)
    metrics_keys = [
        "released_success",
        "ever_lifted",
        "ever_pinched",
        "episode_return",
        "max_bottle_lift_m",
        "min_bottle_to_bin_xy",
    ]
    curve_points: list[dict[str, Any]] = []
    for idx in range(min_len):
        step_val = int(
            round(
                float(np.mean([r["eval_history"][idx]["timesteps"] for r in seed_results]))
            )
        )
        point: dict[str, Any] = {"timesteps": step_val}
        for mk in metrics_keys:
            per_seed = [r["eval_history"][idx]["per_episode"][mk] for r in seed_results]
            point[mk] = stratified_bootstrap_iqm(
                per_seed, n_resamples=1000, rng_seed=1000 + idx
            )
        # Also keep mean reward components across seeds
        rc_keys = list(seed_results[0]["eval_history"][idx]["reward_components_mean"].keys())
        point["reward_components_mean"] = {
            rk: float(
                np.mean(
                    [
                        r["eval_history"][idx]["reward_components_mean"][rk]
                        for r in seed_results
                    ]
                )
            )
            for rk in rc_keys
        }
        curve_points.append(point)

    return {
        "n_seeds": len(seed_results),
        "seeds": [r["seed"] for r in seed_results],
        "mean_wall_time_s": float(np.mean([r["wall_time_s"] for r in seed_results])),
        "mean_steps_per_sec": float(np.mean([r["steps_per_sec"] for r in seed_results])),
        "curve": curve_points,
        "final": curve_points[-1],
    }


# =============================================================================
# 6. Publication 2x2 Figure
# =============================================================================


def generate_gate2_figure(metrics: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=200)
    fig.suptitle(
        "Gate 2 RL Validation, Multi-Seed Learning Curves & Anti-Exploit Audit (Stage-1 Calibrated $\\theta^*$)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    c_ppo = "#1f77b4"
    c_sac = "#d62728"
    c_ora = "#2ca02c"
    c_rnd = "#7f7f7f"
    c_zro = "#444444"

    ppo_curve = metrics["rl_training"]["PPO"]["aggregated"]["curve"]
    sac_curve = metrics["rl_training"]["SAC"]["aggregated"]["curve"]
    ppo_x = np.array([p["timesteps"] / 1000.0 for p in ppo_curve])
    sac_x = np.array([p["timesteps"] / 1000.0 for p in sac_curve])

    # ------------------------------------------------------------------
    # (a) Shaped Return Learning Curves (IQM + 95% CI)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    for label, xs, curve, col in [
        ("PPO (3 seeds, 150k)", ppo_x, ppo_curve, c_ppo),
        ("SAC (3 seeds, 60k)", sac_x, sac_curve, c_sac),
    ]:
        y = np.array([p["episode_return"]["iqm"] for p in curve])
        lo = np.array([p["episode_return"]["ci_low"] for p in curve])
        hi = np.array([p["episode_return"]["ci_high"] for p in curve])
        ax.plot(xs, y, color=col, lw=2.2, marker="o", ms=3.5, label=label)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.18)

    ora_ret = metrics["bracketing"]["oracle_nominal"]["mean_episode_return"]
    rnd_ret = metrics["bracketing"]["random"]["mean_episode_return"]
    zro_ret = metrics["bracketing"]["zero_action"]["mean_episode_return"]
    ax.axhline(ora_ret, color=c_ora, ls="--", lw=1.6, label=f"IK Oracle ({ora_ret:.1f})")
    ax.axhline(zro_ret, color=c_zro, ls=":", lw=1.4, label=f"Zero-Action ({zro_ret:.1f})")
    ax.axhline(rnd_ret, color=c_rnd, ls="-.", lw=1.4, label=f"Uniform Random ({rnd_ret:.1f})")
    ax.set_title("(a) Shaped Episode Return (IQM & 95% Stratified CI)")
    ax.set_xlabel("Environment Steps (thousands)")
    ax.set_ylabel("Episode Shaped Return")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    # ------------------------------------------------------------------
    # (b) Decoupled Binary Metrics vs Baselines
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    metric_styles = [
        ("released_success", "Released Success", "-", "o", 2.2),
        ("ever_lifted", "Ever Lifted (>0.85m)", "--", "s", 1.7),
        ("ever_pinched", "Ever Pinched", ":", "^", 1.5),
    ]
    for algo_name, xs, curve, col in [
        ("PPO", ppo_x, ppo_curve, c_ppo),
        ("SAC", sac_x, sac_curve, c_sac),
    ]:
        for mk, mlabel, ls, mk_sym, lw in metric_styles:
            y = np.array([100.0 * p[mk]["iqm"] for p in curve])
            lo = np.array([100.0 * p[mk]["ci_low"] for p in curve])
            hi = np.array([100.0 * p[mk]["ci_high"] for p in curve])
            ax.plot(
                xs,
                y,
                color=col,
                ls=ls,
                lw=lw,
                marker=mk_sym,
                ms=3.2,
                label=f"{algo_name} {mlabel}",
            )
            if mk == "released_success":
                ax.fill_between(xs, lo, hi, color=col, alpha=0.14)

    ora_succ = 100.0 * metrics["bracketing"]["oracle_nominal"]["released_success_rate"]
    ora_dr = 100.0 * metrics["bracketing"]["oracle_dr"]["released_success_rate"]
    ax.axhline(
        ora_succ, color=c_ora, ls="--", lw=1.6, label=f"Oracle Nominal ({ora_succ:.0f}%)"
    )
    ax.axhline(
        ora_dr, color="#1b7837", ls="-.", lw=1.3, label=f"Oracle DR ({ora_dr:.0f}%)"
    )
    ax.axhline(0.0, color=c_zro, ls=":", lw=1.2, label="Zero & Random (0%)")
    ax.set_title("(b) Decoupled Ground-Truth Binary Metrics (IQM %)")
    ax.set_xlabel("Environment Steps (thousands)")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-5, 112)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", ncol=2, fontsize=7.2, frameon=True, framealpha=0.94)

    # ------------------------------------------------------------------
    # (c) Anti-Exploit Audit Comparison (Oracle vs Best PPO vs Best SAC)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    policies = ["oracle", "best_ppo", "best_sac"]
    pol_labels = ["IK Oracle", "Best PPO", "Best SAC"]
    audit = metrics["anti_exploit_audit"]

    max_pen = [audit[p]["anti_exploit"]["max_penetration_mm"] for p in policies]
    pct_pen5 = [audit[p]["anti_exploit"]["pct_steps_pen_gt_5mm"] for p in policies]
    nyq_psd = [audit[p]["anti_exploit"]["nyquist_upper25_psd_pct"] for p in policies]
    trq_sat = [audit[p]["anti_exploit"]["pct_steps_any_torque_sat_95"] for p in policies]

    x = np.arange(len(policies))
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, max_pen, width=w, color="#ff7f0e", label="Max Penetration (mm)")
    b2 = ax.bar(x - 0.5 * w, pct_pen5, width=w, color="#d62728", label="Steps Pen >5 mm (%)")
    b3 = ax.bar(x + 0.5 * w, nyq_psd, width=w, color="#9467bd", label="Upper-25% Nyquist PSD (%)")
    b4 = ax.bar(x + 1.5 * w, trq_sat, width=w, color="#e377c2", label="Torque Sat >=95% (% steps)")

    ax.axhline(5.0, color="#ff7f0e", ls="--", lw=1.1, alpha=0.8, label="5 mm SAPU Reference")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(pol_labels)
    ax.set_ylim(0, max(max_pen + pct_pen5 + nyq_psd + trq_sat) * 1.18)
    ax.set_ylabel("Metric Value (mm or %)")
    ax.set_title("(c) Automated Anti-Exploit Physics Audit (10 Eval Episodes Each)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.94)

    # ------------------------------------------------------------------
    # (d) Solver-Perturbation & Negative-Control Sensitivity
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    regimes = [
        ("nominal", "Nominal"),
        ("dt_halved", "dt/2"),
        ("integrator_rk4", "RK4"),
        ("randomize_dr", "DR\n(rand=True)"),
        ("neg_low_friction", "Low Fric\n(mu=0.08)"),
        ("neg_high_delay", "High Delay\n(+5 steps)"),
    ]
    sens = metrics["perturbation_sensitivity"]
    # Plot Released Success (%) for Oracle, and Shaped Return / Ever Pinched / Released Success cleanly:
    # Show Released Success (%) for all 3, and annotate Return (R=...) when success is low so
    # sensitivity is clearly visible even if RL policies don't achieve full bin placement!
    xr = np.arange(len(regimes))
    wr = 0.25
    ora_vals = [100.0 * sens[r]["oracle"]["released_success_rate"] for r, _ in regimes]
    ppo_vals = [100.0 * sens[r]["best_ppo"]["released_success_rate"] for r, _ in regimes]
    sac_vals = [100.0 * sens[r]["best_sac"]["released_success_rate"] for r, _ in regimes]
    # Also check if PPO & SAC have 0% binary success everywhere; if so, plot dual-panel or
    # plot Normalized Metric (Released Success % for Oracle + Shaped Return % of Nominal, or
    # show Shaped Return on twin axis!)
    ppo_rets = [sens[r]["best_ppo"]["mean_episode_return"] for r, _ in regimes]
    sac_rets = [sens[r]["best_sac"]["mean_episode_return"] for r, _ in regimes]

    bars_ora = ax.bar(xr - wr, ora_vals, width=wr, color=c_ora, alpha=0.88, label="Oracle Success (%)")
    bars_ppo = ax.bar(xr, ppo_vals, width=wr, color=c_ppo, alpha=0.88, label="Best PPO Success (%)")
    bars_sac = ax.bar(xr + wr, sac_vals, width=wr, color=c_sac, alpha=0.88, label="Best SAC Success (%)")

    for bar in bars_ora:
        h = bar.get_height()
        ax.annotate(
            f"{h:.0f}%",
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#1b7837",
            fontweight="bold",
        )
    for bar, col in [(b, c_ppo) for b in bars_ppo] + [(b, c_sac) for b in bars_sac]:
        h = bar.get_height()
        if h > 0.5:
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=col,
            )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(
        xr,
        ppo_rets,
        color=c_ppo,
        marker="D",
        ms=4.5,
        lw=1.5,
        ls="--",
        label="Best PPO Return (right)",
    )
    ax2.plot(
        xr,
        sac_rets,
        color=c_sac,
        marker="s",
        ms=4.5,
        lw=1.5,
        ls="--",
        label="Best SAC Return (right)",
    )
    ax2.set_ylabel("RL Shaped Return", color="#333333")

    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Binary Released Success (%)")
    ax.set_title("(d) Solver-Perturbation & Negative-Control Sensitivity")
    ax.grid(True, axis="y", alpha=0.25)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        fontsize=7.1,
        frameon=True,
        framealpha=0.92,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# =============================================================================
# 7. Main End-to-End Execution
# =============================================================================


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    print("=" * 72)
    print("GATE 2 RL EVALUATION & ANTI-EXPLOIT SUITE (Stage1BottlesRLEnv)")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Step 0: Gymnasium check_env verification + throughput benchmark
    # ------------------------------------------------------------------
    print("\n[0/4] Running gymnasium.utils.env_checker.check_env + speed check...")
    env_nom = Stage1BottlesRLEnv(randomize=False)
    check_env(env_nom, skip_render_check=True)
    env_dr = Stage1BottlesRLEnv(randomize=True)
    check_env(env_dr, skip_render_check=True)

    t_b0 = time.perf_counter()
    env_nom.reset(seed=0)
    for _ in range(1500):
        _, _, term, trunc, _ = env_nom.step(env_nom.action_space.sample())
        if term or trunc:
            env_nom.reset()
    single_env_sps = 1500.0 / (time.perf_counter() - t_b0)
    print(f"  check_env PASSED (nominal & DR). 1-env throughput: {single_env_sps:.1f} steps/s")

    # ------------------------------------------------------------------
    # Step 1: Floor & Ceiling Bracketing (20 episodes each)
    # ------------------------------------------------------------------
    print("\n[1/4] Floor & Ceiling Bracketing (20 episodes each)...")
    zero_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    res_zero = evaluate_policy_episodes(
        env_nom,
        lambda _obs, _e: zero_action,
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=100,
    )
    rng_rand = np.random.default_rng(12345)
    res_rand = evaluate_policy_episodes(
        env_nom,
        lambda _obs, _e: rng_rand.uniform(-1.0, 1.0, size=(7,)).astype(np.float32),
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=200,
    )

    oracle_nom = JacobianIKOracle(env_nom)
    res_oracle_nom = evaluate_policy_episodes(
        env_nom,
        lambda obs, _e: oracle_nom.act(obs),
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=300,
        reset_hook=oracle_nom.reset,
    )

    oracle_dr = JacobianIKOracle(env_dr)
    res_oracle_dr = evaluate_policy_episodes(
        env_dr,
        lambda obs, _e: oracle_dr.act(obs),
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=400,
        reset_hook=oracle_dr.reset,
    )

    # Diagnostic check: DR WITHOUT mj_setConst (quantifies raw ABCBottlesEnv DR bug)
    env_dr_raw = Stage1BottlesRLEnv(randomize=True, sync_const_after_dr=False)
    oracle_dr_raw = JacobianIKOracle(env_dr_raw)
    res_oracle_dr_raw = evaluate_policy_episodes(
        env_dr_raw,
        lambda obs, _e: oracle_dr_raw.act(obs),
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=400,
        reset_hook=oracle_dr_raw.reset,
    )
    env_dr_raw.close()

    print(
        f"  Zero-Action      : succ={100*res_zero['released_success_rate']:5.1f}% "
        f"pinch={100*res_zero['ever_pinched_rate']:5.1f}% ret={res_zero['mean_episode_return']:6.2f}"
    )
    print(
        f"  Uniform-Random   : succ={100*res_rand['released_success_rate']:5.1f}% "
        f"pinch={100*res_rand['ever_pinched_rate']:5.1f}% ret={res_rand['mean_episode_return']:6.2f}"
    )
    print(
        f"  Oracle (nominal) : succ={100*res_oracle_nom['released_success_rate']:5.1f}% "
        f"pinch={100*res_oracle_nom['ever_pinched_rate']:5.1f}% lift={100*res_oracle_nom['ever_lifted_rate']:5.1f}% "
        f"ret={res_oracle_nom['mean_episode_return']:6.2f}"
    )
    print(
        f"  Oracle (DR+fix)  : succ={100*res_oracle_dr['released_success_rate']:5.1f}% "
        f"pinch={100*res_oracle_dr['ever_pinched_rate']:5.1f}% lift={100*res_oracle_dr['ever_lifted_rate']:5.1f}% "
        f"ret={res_oracle_dr['mean_episode_return']:6.2f} unstable={res_oracle_dr['unstable_episodes']}/20"
    )
    print(
        f"  Oracle (DR raw!) : succ={100*res_oracle_dr_raw['released_success_rate']:5.1f}% "
        f"unstable={res_oracle_dr_raw['unstable_episodes']}/20 (without mj_setConst)"
    )

    # ------------------------------------------------------------------
    # Step 2: Parallel Multi-Seed PPO (3x150k) & SAC (3x60k) Training
    # ------------------------------------------------------------------
    print(
        f"\n[2/4] Launching 6 parallel RL training workers "
        f"(PPO x3 @ {PPO_TOTAL_STEPS:,} steps, SAC x3 @ {SAC_TOTAL_STEPS:,} steps)..."
    )
    t_train0 = time.perf_counter()
    jobs = [
        ("PPO", s, PPO_TOTAL_STEPS, PPO_EVAL_FREQ, str(CHECKPOINT_DIR)) for s in SEEDS
    ] + [
        ("SAC", s, SAC_TOTAL_STEPS, SAC_EVAL_FREQ, str(CHECKPOINT_DIR)) for s in SEEDS
    ]

    seed_outputs: dict[str, list[dict[str, Any]]] = {"PPO": [], "SAC": []}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_train_single_seed_worker, job): job for job in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            seed_outputs[res["algo"]].append(res)
            last = res["eval_history"][-1]
            print(
                f"  Finished {res['algo']} seed={res['seed']} in {res['wall_time_s']:.1f}s "
                f"({res['steps_per_sec']:.0f} sps) | final: succ={100*last['released_success_rate']:.1f}% "
                f"lift={100*last['ever_lifted_rate']:.1f}% pinch={100*last['ever_pinched_rate']:.1f}% "
                f"ret={last['mean_episode_return']:.2f}"
            )
    train_wall_s = time.perf_counter() - t_train0
    print(f"  All 6 RL trainings finished in {train_wall_s:.1f}s wall-clock.")

    ppo_agg = aggregate_seed_curves(seed_outputs["PPO"])
    sac_agg = aggregate_seed_curves(seed_outputs["SAC"])

    best_ppo_seed_res = max(
        seed_outputs["PPO"], key=lambda r: tuple(r["best_score_tuple"])
    )
    best_sac_seed_res = max(
        seed_outputs["SAC"], key=lambda r: tuple(r["best_score_tuple"])
    )
    print(
        f"  Best PPO checkpoint: seed={best_ppo_seed_res['seed']} score={best_ppo_seed_res['best_score_tuple']}"
    )
    print(
        f"  Best SAC checkpoint: seed={best_sac_seed_res['seed']} score={best_sac_seed_res['best_score_tuple']}"
    )

    # Zero-shot DR evaluation of best PPO & best SAC + Staged-DR Fine-tuning (in parallel)
    print("\n[2b/4] Zero-shot DR eval + Staged-DR fine-tuning (best PPO & best SAC)...")
    best_ppo_model = PPO.load(best_ppo_seed_res["best_model_path"], device="cpu")
    best_sac_model = SAC.load(best_sac_seed_res["best_model_path"], device="cpu")

    ppo_dr_zeroshot = evaluate_policy_episodes(
        env_dr,
        lambda obs, _e: best_ppo_model.predict(obs, deterministic=True)[0],
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=9000,
    )
    sac_dr_zeroshot = evaluate_policy_episodes(
        env_dr,
        lambda obs, _e: best_sac_model.predict(obs, deterministic=True)[0],
        n_episodes=EVAL_EPISODES_BRACKET,
        seed_offset=9000,
    )

    ft_jobs = [
        (
            "PPO",
            best_ppo_seed_res["best_model_path"],
            DR_FINETUNE_PPO_STEPS,
            str(CHECKPOINT_DIR / "ppo_dr_finetuned"),
        ),
        (
            "SAC",
            best_sac_seed_res["best_model_path"],
            DR_FINETUNE_SAC_STEPS,
            str(CHECKPOINT_DIR / "sac_dr_finetuned"),
        ),
    ]
    dr_finetune_results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_finetune_dr_worker, j): j for j in ft_jobs}
        for fut in as_completed(futs):
            ft_res = fut.result()
            dr_finetune_results[ft_res["algo"]] = ft_res
            ev = ft_res["eval_dr"]
            print(
                f"  DR Fine-Tune {ft_res['algo']} ({ft_res['finetune_steps']:,} steps, "
                f"{ft_res['wall_time_s']:.1f}s): succ={100*ev['released_success_rate']:.1f}% "
                f"lift={100*ev['ever_lifted_rate']:.1f}% pinch={100*ev['ever_pinched_rate']:.1f}% "
                f"ret={ev['mean_episode_return']:.2f}"
            )

    # ------------------------------------------------------------------
    # Step 3: Anti-Exploit Audit + 6-Regime Perturbation Sensitivity
    # ------------------------------------------------------------------
    print("\n[3/4] Running Automated Anti-Exploit Audit & 6-Regime Sensitivity Matrix...")
    regimes_spec: list[tuple[str, Callable[[], Stage1BottlesRLEnv]]] = [
        ("nominal", lambda: Stage1BottlesRLEnv(randomize=False)),
        (
            "dt_halved",
            lambda: Stage1BottlesRLEnv(
                randomize=False,
                physics_config=make_calibrated_physics_config(
                    randomize=False,
                    physics_dt=CALIBRATED_PHYSICS_DT / 2.0,
                    control_decimation=CALIBRATED_CONTROL_DECIMATION * 2,
                ),
            ),
        ),
        (
            "integrator_rk4",
            lambda: Stage1BottlesRLEnv(
                randomize=False,
                integrator=int(mujoco.mjtIntegrator.mjINT_RK4),
            ),
        ),
        ("randomize_dr", lambda: Stage1BottlesRLEnv(randomize=True)),
        (
            "neg_low_friction",
            lambda: Stage1BottlesRLEnv(
                randomize=False,
                bottle_friction_override=0.08,
            ),
        ),
        (
            "neg_high_delay",
            lambda: Stage1BottlesRLEnv(
                randomize=False,
                physics_config=make_calibrated_physics_config(
                    randomize=False,
                    action_delay_steps=5.0,
                ),
            ),
        ),
    ]

    perturbation_sensitivity: dict[str, dict[str, Any]] = {}
    anti_exploit_audit: dict[str, Any] = {}

    for reg_name, env_factory in regimes_spec:
        reg_env = env_factory()
        collect_audit = reg_name == "nominal"
        reg_dict: dict[str, Any] = {}

        # Oracle
        ora = JacobianIKOracle(reg_env)
        reg_dict["oracle"] = evaluate_policy_episodes(
            reg_env,
            lambda obs, _e: ora.act(obs),
            n_episodes=EVAL_EPISODES_AUDIT,
            seed_offset=7000,
            reset_hook=ora.reset,
            collect_audit=collect_audit,
        )
        # Best PPO
        reg_dict["best_ppo"] = evaluate_policy_episodes(
            reg_env,
            lambda obs, _e: best_ppo_model.predict(obs, deterministic=True)[0],
            n_episodes=EVAL_EPISODES_AUDIT,
            seed_offset=7000,
            collect_audit=collect_audit,
        )
        # Best SAC
        reg_dict["best_sac"] = evaluate_policy_episodes(
            reg_env,
            lambda obs, _e: best_sac_model.predict(obs, deterministic=True)[0],
            n_episodes=EVAL_EPISODES_AUDIT,
            seed_offset=7000,
            collect_audit=collect_audit,
        )
        reg_env.close()
        perturbation_sensitivity[reg_name] = reg_dict

        if collect_audit:
            anti_exploit_audit = {
                "oracle": reg_dict["oracle"],
                "best_ppo": reg_dict["best_ppo"],
                "best_sac": reg_dict["best_sac"],
            }

        print(
            f"  Regime {reg_name:17s} | "
            f"Oracle: succ={100*reg_dict['oracle']['released_success_rate']:5.1f}% ret={reg_dict['oracle']['mean_episode_return']:5.2f} | "
            f"PPO: succ={100*reg_dict['best_ppo']['released_success_rate']:5.1f}% pinch={100*reg_dict['best_ppo']['ever_pinched_rate']:5.1f}% ret={reg_dict['best_ppo']['mean_episode_return']:5.2f} | "
            f"SAC: succ={100*reg_dict['best_sac']['released_success_rate']:5.1f}% pinch={100*reg_dict['best_sac']['ever_pinched_rate']:5.1f}% ret={reg_dict['best_sac']['mean_episode_return']:5.2f}"
        )

    env_nom.close()
    env_dr.close()

    total_wall_s = time.perf_counter() - t_start

    # ------------------------------------------------------------------
    # Step 4: Save JSON & Generate Publication 2x2 Figure
    # ------------------------------------------------------------------
    metrics: dict[str, Any] = {
        "metadata": {
            "script": "scripts/run_gate2_rl_eval.py",
            "total_wall_time_s": float(total_wall_s),
            "single_env_throughput_sps": float(single_env_sps),
            "check_env_passed": True,
            "calibrated_physics_theta_star": {
                "physics_dt": CALIBRATED_PHYSICS_DT,
                "control_decimation": CALIBRATED_CONTROL_DECIMATION,
                "control_hz": 1.0 / (CALIBRATED_PHYSICS_DT * CALIBRATED_CONTROL_DECIMATION),
                "arm_kp": list(CALIBRATED_ARM_KP),
                "arm_kv": list(CALIBRATED_ARM_KV),
                "arm_gravcomp": CALIBRATED_ARM_GRAVCOMP,
                "action_delay_steps": CALIBRATED_ACTION_DELAY_STEPS,
                "action_lpf_alpha": CALIBRATED_ACTION_LPF_ALPHA,
            },
            "seeds": SEEDS,
            "ppo_total_steps": PPO_TOTAL_STEPS,
            "sac_total_steps": SAC_TOTAL_STEPS,
            "dr_finetune_ppo_steps": DR_FINETUNE_PPO_STEPS,
            "dr_finetune_sac_steps": DR_FINETUNE_SAC_STEPS,
        },
        "bracketing": {
            "zero_action": res_zero,
            "random": res_rand,
            "oracle_nominal": res_oracle_nom,
            "oracle_dr": res_oracle_dr,
            "oracle_dr_without_mj_setConst": res_oracle_dr_raw,
        },
        "rl_training": {
            "PPO": {
                "per_seed": sorted(seed_outputs["PPO"], key=lambda r: r["seed"]),
                "aggregated": ppo_agg,
                "best_seed": int(best_ppo_seed_res["seed"]),
                "best_score_tuple": best_ppo_seed_res["best_score_tuple"],
                "dr_zeroshot": ppo_dr_zeroshot,
                "dr_finetune": dr_finetune_results["PPO"],
            },
            "SAC": {
                "per_seed": sorted(seed_outputs["SAC"], key=lambda r: r["seed"]),
                "aggregated": sac_agg,
                "best_seed": int(best_sac_seed_res["seed"]),
                "best_score_tuple": best_sac_seed_res["best_score_tuple"],
                "dr_zeroshot": sac_dr_zeroshot,
                "dr_finetune": dr_finetune_results["SAC"],
            },
        },
        "anti_exploit_audit": anti_exploit_audit,
        "perturbation_sensitivity": perturbation_sensitivity,
    }

    json_path = RESULTS_DIR / "gate2_rl_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[4/4] Saved structured metrics -> {json_path}")

    fig_path = RESULTS_DIR / "gate2_learning_curves.png"
    generate_gate2_figure(metrics, fig_path)
    print(f"      Saved 2x2 publication figure -> {fig_path}")
    print(f"      Total Gate 2 wall-clock runtime: {total_wall_s:.1f}s")

    # Print Anti-Exploit Audit table for quick verification
    print("\n--- Anti-Exploit Audit Summary (Nominal, 10 eps each) ---")
    for p in ("oracle", "best_ppo", "best_sac"):
        ae = anti_exploit_audit[p]["anti_exploit"]
        print(
            f"  {p:10s}: max_pen={ae['max_penetration_mm']:5.2f}mm "
            f"(p95={ae['p95_step_penetration_mm']:4.2f}mm, >5mm={ae['pct_steps_pen_gt_5mm']:4.1f}%, pair={ae['worst_penetration_pair']}) | "
            f"Nyq25_PSD={ae['nyquist_upper25_psd_pct']:5.1f}% (arm={ae['nyquist_upper25_psd_arm_pct']:5.1f}%) | "
            f"TorqueSat95={ae['pct_steps_any_torque_sat_95']:5.1f}% (max_ratio={ae['max_torque_ratio']:.2f})"
        )


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        with open(RESULTS_DIR / "gate2_rl_metrics.json") as f:
            loaded = json.load(f)
        generate_gate2_figure(loaded, RESULTS_DIR / "gate2_learning_curves.png")
        print(f"Re-plotted figure -> {RESULTS_DIR / 'gate2_learning_curves.png'}")
    else:
        main()
