#!/usr/bin/env python3
"""Analyze real vs sim YAM bimanual robot dynamics from episode state-action logs.

Reads all episodes in data/episodes/, computes per-episode summaries, joint limit
checks, command-to-state lag sweeps, steady-state errors (including gravity sag),
first-order tracking transfer functions, and gripper behavior, then writes the
structured JSON report to results/real_dynamics_analysis.json and prints a concise
summary table.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EPISODES_DIR = REPO_ROOT / "data" / "episodes"
OUTPUT_JSON = REPO_ROOT / "results" / "real_dynamics_analysis.json"

DIM_NAMES = [
    "left_j1",
    "left_j2",
    "left_j3",
    "left_j4",
    "left_j5",
    "left_j6",
    "left_grip",
    "right_j1",
    "right_j2",
    "right_j3",
    "right_j4",
    "right_j5",
    "right_j6",
    "right_grip",
]

JOINT_TYPES = ["j1", "j2", "j3", "j4", "j5", "j6", "grip"]
JOINT_TYPE_INDICES = {
    "j1": [0, 7],
    "j2": [1, 8],
    "j3": [2, 9],
    "j4": [3, 10],
    "j5": [4, 11],
    "j6": [5, 12],
    "grip": [6, 13],
}

ARM_INDICES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
PROX_INDICES = [0, 1, 2, 7, 8, 9]
WRIST_INDICES = [3, 4, 5, 10, 11, 12]
LEFT_ARM_INDICES = [0, 1, 2, 3, 4, 5]
RIGHT_ARM_INDICES = [7, 8, 9, 10, 11, 12]
GRIP_INDICES = [6, 13]

# YAM MuJoCo joint limits (rad for j1..j6, normalized [0, 1] for grip)
JOINT_LIMITS_BY_TYPE: dict[str, tuple[float, float]] = {
    "j1": (-2.618, 3.054),
    "j2": (0.0, 3.665),
    "j3": (0.0, 3.665),
    "j4": (-1.571, 1.571),
    "j5": (-1.571, 1.571),
    "j6": (-2.094, 2.094),
    "grip": (0.0, 1.0),
}

DIM_LIMITS: list[tuple[float, float]] = [
    JOINT_LIMITS_BY_TYPE[name.split("_", 1)[1]] for name in DIM_NAMES
]

TASK_TO_DOMAIN = {
    "put_the_plastic_bottles_in_the_bin": "real_put",
    "throw_plastic_bottles_in_bin": "real_throw",
    "sim_put_the_plastic_bottles_in_the_bin": "sim_put",
}

LAGS = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
TRANSFER_DELAYS = [-1, 0, 1, 2, 3, 4]
FIR_LAGS = list(range(-1, 11))
STEADY_VEL_THRESH = 0.05  # rad/s


def load_episodes() -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    for ep_dir in sorted(EPISODES_DIR.iterdir()):
        if not ep_dir.is_dir():
            continue
        meta_path = ep_dir / "episode_metadata.json"
        bin_path = ep_dir / "states_actions.bin"
        if not meta_path.exists() or not bin_path.exists():
            continue
        with open(meta_path, "r") as f:
            meta = json.load(f)
        raw = np.fromfile(bin_path, dtype=np.float64)
        if raw.size % 28 != 0:
            raise ValueError(f"{bin_path} has {raw.size} float64 values, not divisible by 28")
        arr = raw.reshape(-1, 28)
        states = arr[:, :14]
        actions = arr[:, 14:]
        task_name = meta["task_name"]
        domain = TASK_TO_DOMAIN.get(task_name, "unknown")
        tick_ns = meta.get("tick_ns")
        if tick_ns is not None:
            dt_s = float(tick_ns) * 1e-9
            fps = 1.0 / dt_s
        else:
            fps = float(meta.get("fps", 30.0))
            dt_s = 1.0 / fps
        episodes.append(
            {
                "episode_id": meta.get("episode_id", ep_dir.name),
                "dir_name": ep_dir.name,
                "task_name": task_name,
                "domain": domain,
                "meta": meta,
                "states": states,
                "actions": actions,
                "num_steps": int(arr.shape[0]),
                "tick_ns": int(tick_ns) if tick_ns is not None else None,
                "fps": fps,
                "dt_s": dt_s,
            }
        )
    return episodes


def lag_error(states: np.ndarray, actions: np.ndarray, k: int) -> np.ndarray:
    """Compute state[t + k] - action[t] over all valid t."""
    T = states.shape[0]
    if k >= 0:
        return states[k:] - actions[: T - k]
    return states[: T + k] - actions[-k:]


def parabolic_min_lag(lags: list[int], values: list[float]) -> tuple[int, float]:
    """Return integer optimal lag k* and continuous parabolic sub-step lag."""
    idx = int(np.argmin(values))
    k_star = lags[idx]
    if 0 < idx < len(lags) - 1:
        y_m = values[idx - 1]
        y_0 = values[idx]
        y_p = values[idx + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if denom > 1e-18:
            delta = 0.5 * (y_m - y_p) / denom
            delta = max(-0.5, min(0.5, delta))
            return k_star, float(k_star + delta)
    return k_star, float(k_star)


def summarize_episode(ep: dict[str, Any]) -> dict[str, Any]:
    s = ep["states"]
    a = ep["actions"]
    T = ep["num_steps"]
    dt = ep["dt_s"]

    dq_dt = np.diff(s, axis=0) / dt
    da_dt = np.diff(a, axis=0) / dt

    nan_s = int(np.isnan(s).sum())
    inf_s = int(np.isinf(s).sum())
    nan_a = int(np.isnan(a).sum())
    inf_a = int(np.isinf(a).sum())

    per_joint: dict[str, Any] = {}
    any_state_violation = False
    any_action_violation = False
    max_state_violation = 0.0
    max_action_violation = 0.0

    for j, name in enumerate(DIM_NAMES):
        lo, hi = DIM_LIMITS[j]
        sj = s[:, j]
        aj = a[:, j]

        s_min, s_max = float(np.min(sj)), float(np.max(sj))
        a_min, a_max = float(np.min(aj)), float(np.max(aj))

        s_below = int((sj < lo).sum())
        s_above = int((sj > hi).sum())
        a_below = int((aj < lo).sum())
        a_above = int((aj > hi).sum())

        s_viol = float(max(0.0, lo - s_min, s_max - hi))
        a_viol = float(max(0.0, lo - a_min, a_max - hi))
        s_margin = float(min(s_min - lo, hi - s_max))
        a_margin = float(min(a_min - lo, hi - a_max))

        if s_viol > 0.0:
            any_state_violation = True
            max_state_violation = max(max_state_violation, s_viol)
        if a_viol > 0.0:
            any_action_violation = True
            max_action_violation = max(max_action_violation, a_viol)

        per_joint[name] = {
            "limit_low": lo,
            "limit_high": hi,
            "state_min": s_min,
            "state_max": s_max,
            "state_below_limit_steps": s_below,
            "state_above_limit_steps": s_above,
            "state_max_violation": s_viol,
            "state_min_margin": s_margin,
            "action_min": a_min,
            "action_max": a_max,
            "action_below_limit_steps": a_below,
            "action_above_limit_steps": a_above,
            "action_max_violation": a_viol,
            "action_min_margin": a_margin,
            "max_abs_dq_dt": float(np.max(np.abs(dq_dt[:, j]))),
            "p99_abs_dq_dt": float(np.percentile(np.abs(dq_dt[:, j]), 99)),
            "rms_dq_dt": float(np.sqrt(np.mean(dq_dt[:, j] ** 2))),
            "max_abs_da_dt": float(np.max(np.abs(da_dt[:, j]))),
            "rms_da_dt": float(np.sqrt(np.mean(da_dt[:, j] ** 2))),
        }

    return {
        "episode_id": ep["episode_id"],
        "task_name": ep["task_name"],
        "domain": ep["domain"],
        "alignment": ep["meta"].get("alignment"),
        "num_steps": T,
        "metadata_num_steps": int(ep["meta"].get("num_steps", -1)),
        "steps_match_metadata": T == int(ep["meta"].get("num_steps", -1)),
        "tick_ns": ep["tick_ns"],
        "fps": ep["fps"],
        "dt_s": dt,
        "duration_s": T * dt,
        "duration_span_s": (T - 1) * dt,
        "nan_count_state": nan_s,
        "inf_count_state": inf_s,
        "nan_count_action": nan_a,
        "inf_count_action": inf_a,
        "any_nan_or_inf": (nan_s + inf_s + nan_a + inf_a) > 0,
        "any_state_limit_violation": any_state_violation,
        "max_state_limit_violation": max_state_violation,
        "any_action_limit_violation": any_action_violation,
        "max_action_limit_violation": max_action_violation,
        "arm_max_abs_dq_dt": float(np.max(np.abs(dq_dt[:, ARM_INDICES]))),
        "arm_p99_abs_dq_dt": float(np.percentile(np.abs(dq_dt[:, ARM_INDICES]), 99)),
        "arm_rms_dq_dt": float(np.sqrt(np.mean(dq_dt[:, ARM_INDICES] ** 2))),
        "arm_max_abs_da_dt": float(np.max(np.abs(da_dt[:, ARM_INDICES]))),
        "per_joint": per_joint,
    }


def compute_lag_sweep_for_episodes(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute pooled MAE and RMSE across lags k in LAGS for a list of episodes."""
    dt_mean = float(np.mean([e["dt_s"] for e in eps]))
    by_lag: dict[str, Any] = {}

    arm_mses: list[float] = []
    grip_mses: list[float] = []
    per_dim_mses: dict[str, list[float]] = {name: [] for name in DIM_NAMES}
    per_type_mses: dict[str, list[float]] = {jt: [] for jt in JOINT_TYPES}

    for k in LAGS:
        errs = [lag_error(e["states"], e["actions"], k) for e in eps]
        all_e = np.concatenate(errs, axis=0)  # (N_total, 14)

        arm_e = all_e[:, ARM_INDICES]
        left_arm_e = all_e[:, LEFT_ARM_INDICES]
        right_arm_e = all_e[:, RIGHT_ARM_INDICES]
        grip_e = all_e[:, GRIP_INDICES]

        arm_mse = float(np.mean(arm_e**2))
        grip_mse = float(np.mean(grip_e**2))
        arm_mses.append(arm_mse)
        grip_mses.append(grip_mse)

        per_dim_mae: dict[str, float] = {}
        per_dim_rmse: dict[str, float] = {}
        for j, name in enumerate(DIM_NAMES):
            ej = all_e[:, j]
            mse_j = float(np.mean(ej**2))
            per_dim_mses[name].append(mse_j)
            per_dim_mae[name] = float(np.mean(np.abs(ej)))
            per_dim_rmse[name] = float(math.sqrt(mse_j))

        per_type_mae: dict[str, float] = {}
        per_type_rmse: dict[str, float] = {}
        for jt, idxs in JOINT_TYPE_INDICES.items():
            et = all_e[:, idxs]
            mse_t = float(np.mean(et**2))
            per_type_mses[jt].append(mse_t)
            per_type_mae[jt] = float(np.mean(np.abs(et)))
            per_type_rmse[jt] = float(math.sqrt(mse_t))

        # Also unweighted mean of per-episode arm RMSE
        ep_arm_rmses = [float(np.sqrt(np.mean(er[:, ARM_INDICES] ** 2))) for er in errs]

        by_lag[str(k)] = {
            "lag_steps": k,
            "lag_ms": k * dt_mean * 1000.0,
            "num_samples": int(all_e.shape[0]),
            "arm_mae": float(np.mean(np.abs(arm_e))),
            "arm_rmse": float(math.sqrt(arm_mse)),
            "arm_rmse_ep_mean": float(np.mean(ep_arm_rmses)),
            "left_arm_mae": float(np.mean(np.abs(left_arm_e))),
            "left_arm_rmse": float(np.sqrt(np.mean(left_arm_e**2))),
            "right_arm_mae": float(np.mean(np.abs(right_arm_e))),
            "right_arm_rmse": float(np.sqrt(np.mean(right_arm_e**2))),
            "grip_mae": float(np.mean(np.abs(grip_e))),
            "grip_rmse": float(math.sqrt(grip_mse)),
            "per_dim_mae": per_dim_mae,
            "per_dim_rmse": per_dim_rmse,
            "per_joint_type_mae": per_type_mae,
            "per_joint_type_rmse": per_type_rmse,
        }

    k_arm, k_arm_cont = parabolic_min_lag(LAGS, arm_mses)
    k_grip, k_grip_cont = parabolic_min_lag(LAGS, grip_mses)

    per_dim_opt: dict[str, Any] = {}
    for name in DIM_NAMES:
        kd, kd_cont = parabolic_min_lag(LAGS, per_dim_mses[name])
        per_dim_opt[name] = {
            "k_star": kd,
            "k_cont": kd_cont,
            "lag_ms": kd * dt_mean * 1000.0,
            "lag_cont_ms": kd_cont * dt_mean * 1000.0,
            "rmse_at_k0": by_lag["0"]["per_dim_rmse"][name],
            "rmse_at_kstar": by_lag[str(kd)]["per_dim_rmse"][name],
            "mae_at_k0": by_lag["0"]["per_dim_mae"][name],
            "mae_at_kstar": by_lag[str(kd)]["per_dim_mae"][name],
        }

    per_type_opt: dict[str, Any] = {}
    for jt in JOINT_TYPES:
        kt, kt_cont = parabolic_min_lag(LAGS, per_type_mses[jt])
        per_type_opt[jt] = {
            "k_star": kt,
            "k_cont": kt_cont,
            "lag_ms": kt * dt_mean * 1000.0,
            "lag_cont_ms": kt_cont * dt_mean * 1000.0,
            "rmse_at_k0": by_lag["0"]["per_joint_type_rmse"][jt],
            "rmse_at_kstar": by_lag[str(kt)]["per_joint_type_rmse"][jt],
            "mae_at_k0": by_lag["0"]["per_joint_type_mae"][jt],
            "mae_at_kstar": by_lag[str(kt)]["per_joint_type_mae"][jt],
        }

    # Cross-check: moving-only (|dq/dt| > 0.1 rad/s) arm lag sweep
    moving_arm_mses: list[float] = []
    moving_by_lag: dict[str, float] = {}
    for k in LAGS:
        sq_errs = []
        for e in eps:
            s, a, dt = e["states"], e["actions"], e["dt_s"]
            dq = np.zeros_like(s)
            dq[1:-1] = (s[2:] - s[:-2]) / (2.0 * dt)
            dq[0] = (s[1] - s[0]) / dt
            dq[-1] = (s[-1] - s[-2]) / dt
            T = s.shape[0]
            if k >= 0:
                err = s[k:] - a[: T - k]
                vel = dq[k:]
            else:
                err = s[: T + k] - a[-k:]
                vel = dq[: T + k]
            mask = np.abs(vel[:, ARM_INDICES]) > 0.1
            if np.any(mask):
                sq_errs.append(err[:, ARM_INDICES][mask] ** 2)
        mse_m = float(np.mean(np.concatenate(sq_errs))) if sq_errs else float("nan")
        moving_arm_mses.append(mse_m)
        moving_by_lag[str(k)] = float(math.sqrt(mse_m))
    k_arm_mov, k_arm_mov_cont = parabolic_min_lag(LAGS, moving_arm_mses)

    arm_rmse_k0 = by_lag["0"]["arm_rmse"]
    arm_rmse_ks = by_lag[str(k_arm)]["arm_rmse"]
    grip_rmse_k0 = by_lag["0"]["grip_rmse"]
    grip_rmse_ks = by_lag[str(k_grip)]["grip_rmse"]

    return {
        "by_lag": by_lag,
        "optimal_arm": {
            "k_star": k_arm,
            "k_cont": k_arm_cont,
            "lag_ms": k_arm * dt_mean * 1000.0,
            "lag_cont_ms": k_arm_cont * dt_mean * 1000.0,
            "rmse_at_k0": arm_rmse_k0,
            "rmse_at_kstar": arm_rmse_ks,
            "mae_at_k0": by_lag["0"]["arm_mae"],
            "mae_at_kstar": by_lag[str(k_arm)]["arm_mae"],
            "rmse_reduction_pct": (1.0 - arm_rmse_ks / arm_rmse_k0) * 100.0 if arm_rmse_k0 > 0 else 0.0,
        },
        "optimal_arm_moving_gt_0p1": {
            "k_star": k_arm_mov,
            "k_cont": k_arm_mov_cont,
            "lag_ms": k_arm_mov * dt_mean * 1000.0,
            "lag_cont_ms": k_arm_mov_cont * dt_mean * 1000.0,
            "rmse_by_lag": moving_by_lag,
        },
        "optimal_grip": {
            "k_star": k_grip,
            "k_cont": k_grip_cont,
            "lag_ms": k_grip * dt_mean * 1000.0,
            "lag_cont_ms": k_grip_cont * dt_mean * 1000.0,
            "rmse_at_k0": grip_rmse_k0,
            "rmse_at_kstar": grip_rmse_ks,
            "mae_at_k0": by_lag["0"]["grip_mae"],
            "mae_at_kstar": by_lag[str(k_grip)]["grip_mae"],
            "rmse_reduction_pct": (1.0 - grip_rmse_ks / grip_rmse_k0) * 100.0 if grip_rmse_k0 > 0 else 0.0,
        },
        "optimal_per_dim": per_dim_opt,
        "optimal_per_joint_type": per_type_opt,
    }


def _err_stats(vals: np.ndarray, total_n: int) -> dict[str, Any]:
    n = int(vals.size)
    if n == 0:
        return {
            "count": 0,
            "fraction": 0.0,
            "mean": None,
            "std": None,
            "median": None,
            "mae": None,
            "rmse": None,
            "p05": None,
            "p95": None,
        }
    return {
        "count": n,
        "fraction": float(n / total_n) if total_n > 0 else 0.0,
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "median": float(np.median(vals)),
        "mae": float(np.mean(np.abs(vals))),
        "rmse": float(np.sqrt(np.mean(vals**2))),
        "p05": float(np.percentile(vals, 5)),
        "p95": float(np.percentile(vals, 95)),
    }


def compute_steady_state_errors(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute steady-state error (state - action) when |dq/dt| < 0.05 rad/s.

    Reports both:
      - steady_q: |dq/dt| < 0.05 rad/s (central difference)
      - steady_qa: |dq/dt| < 0.05 rad/s AND |da/dt| < 0.05 rad/s (strict steady state)
    """
    err_q_by_dim: list[list[np.ndarray]] = [[] for _ in range(14)]
    err_qa_by_dim: list[list[np.ndarray]] = [[] for _ in range(14)]
    state_qa_by_dim: list[list[np.ndarray]] = [[] for _ in range(14)]
    total_steps = 0

    for e in eps:
        s, a, dt = e["states"], e["actions"], e["dt_s"]
        # Central difference on interior points t in [1, T-2]
        dq = (s[2:] - s[:-2]) / (2.0 * dt)
        da = (a[2:] - a[:-2]) / (2.0 * dt)
        err = s[1:-1] - a[1:-1]
        s_mid = s[1:-1]
        total_steps += err.shape[0]

        for j in range(14):
            m_q = np.abs(dq[:, j]) < STEADY_VEL_THRESH
            m_qa = m_q & (np.abs(da[:, j]) < STEADY_VEL_THRESH)
            err_q_by_dim[j].append(err[m_q, j])
            err_qa_by_dim[j].append(err[m_qa, j])
            state_qa_by_dim[j].append(s_mid[m_qa, j])

    def build_block(err_lists: list[list[np.ndarray]], include_corr: bool = False) -> dict[str, Any]:
        per_dim: dict[str, Any] = {}
        for j, name in enumerate(DIM_NAMES):
            vals = np.concatenate(err_lists[j]) if err_lists[j] else np.array([], dtype=np.float64)
            st = _err_stats(vals, total_steps)
            if include_corr and vals.size > 10:
                svals = np.concatenate(state_qa_by_dim[j])
                if np.std(svals) > 1e-9 and np.std(vals) > 1e-9:
                    st["corr_with_q"] = float(np.corrcoef(svals, vals)[0, 1])
                    st["corr_with_sin_q"] = float(np.corrcoef(np.sin(svals), vals)[0, 1])
                    st["corr_with_cos_q"] = float(np.corrcoef(np.cos(svals), vals)[0, 1])
                else:
                    st["corr_with_q"] = None
                    st["corr_with_sin_q"] = None
                    st["corr_with_cos_q"] = None
            per_dim[name] = st

        per_type: dict[str, Any] = {}
        for jt, idxs in JOINT_TYPE_INDICES.items():
            vals = np.concatenate([np.concatenate(err_lists[j]) for j in idxs])
            per_type[jt] = _err_stats(vals, total_steps * len(idxs))

        arm_vals = np.concatenate([np.concatenate(err_lists[j]) for j in ARM_INDICES])
        grip_vals = np.concatenate([np.concatenate(err_lists[j]) for j in GRIP_INDICES])
        return {
            "arm_all": _err_stats(arm_vals, total_steps * len(ARM_INDICES)),
            "grip_all": _err_stats(grip_vals, total_steps * len(GRIP_INDICES)),
            "per_joint_type": per_type,
            "per_dim": per_dim,
        }

    return {
        "velocity_threshold_rad_s": STEADY_VEL_THRESH,
        "steady_q_only": build_block(err_q_by_dim, include_corr=False),
        "steady_q_and_action": build_block(err_qa_by_dim, include_corr=True),
    }


def _fit_first_order(x: np.ndarray, y: np.ndarray, dt: float) -> dict[str, Any]:
    """Fit y = alpha * x (no bias) and y = alpha * x + b (with bias) via OLS.

    Here y = q[t+1] - q[t] (rad/step) and x = a[t-d] - q[t] (rad).
    """
    n = int(x.size)
    if n < 5:
        return {"n": n, "valid": False}

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    xx = float(np.dot(x, x))
    xy = float(np.dot(x, y))

    # Model A: zero intercept y = alpha * x
    alpha_0 = xy / xx if xx > 1e-18 else 0.0
    resid_0 = y - alpha_0 * x
    ss_res_0 = float(np.dot(resid_0, resid_0))
    r2_0 = 1.0 - ss_res_0 / ss_tot if ss_tot > 1e-18 else 0.0
    rmse_0 = math.sqrt(ss_res_0 / n)

    tau_euler_0_ms = (dt / alpha_0) * 1000.0 if alpha_0 > 1e-9 else None
    tau_zoh_0_ms = (-dt / math.log(1.0 - alpha_0)) * 1000.0 if (1e-9 < alpha_0 < 1.0 - 1e-9) else None

    # Model B: with intercept y = alpha * x + b
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    dxx = float(np.dot(dx, dx))
    alpha_b = float(np.dot(dx, dy) / dxx) if dxx > 1e-18 else 0.0
    b = ym - alpha_b * xm
    resid_b = y - (alpha_b * x + b)
    ss_res_b = float(np.dot(resid_b, resid_b))
    r2_b = 1.0 - ss_res_b / ss_tot if ss_tot > 1e-18 else 0.0
    rmse_b = math.sqrt(ss_res_b / n)

    tau_euler_b_ms = (dt / alpha_b) * 1000.0 if alpha_b > 1e-9 else None
    tau_zoh_b_ms = (-dt / math.log(1.0 - alpha_b)) * 1000.0 if (1e-9 < alpha_b < 1.0 - 1e-9) else None
    # Steady state: y = 0 => alpha*(a - q) + b = 0 => q - a = b / alpha
    ss_bias_q_minus_a = (b / alpha_b) if abs(alpha_b) > 1e-9 else None

    return {
        "n": n,
        "valid": True,
        "no_bias": {
            "alpha_step": float(alpha_0),
            "alpha_rate_s_inv": float(alpha_0 / dt),
            "tau_euler_ms": float(tau_euler_0_ms) if tau_euler_0_ms is not None else None,
            "tau_zoh_ms": float(tau_zoh_0_ms) if tau_zoh_0_ms is not None else None,
            "r2": float(r2_0),
            "resid_rmse_rad_step": float(rmse_0),
            "resid_rmse_rad_s": float(rmse_0 / dt),
        },
        "with_bias": {
            "alpha_step": float(alpha_b),
            "alpha_rate_s_inv": float(alpha_b / dt),
            "bias_b_rad_step": float(b),
            "implied_ss_q_minus_a": float(ss_bias_q_minus_a) if ss_bias_q_minus_a is not None else None,
            "tau_euler_ms": float(tau_euler_b_ms) if tau_euler_b_ms is not None else None,
            "tau_zoh_ms": float(tau_zoh_b_ms) if tau_zoh_b_ms is not None else None,
            "r2": float(r2_b),
            "resid_rmse_rad_step": float(rmse_b),
            "resid_rmse_rad_s": float(rmse_b / dt),
        },
    }


def _collect_transfer_pairs(
    eps: list[dict[str, Any]], d: int, indices: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for e in eps:
        s, a = e["states"], e["actions"]
        T = s.shape[0]
        # t such that 0 <= t <= T-2 and 0 <= t - d <= T-1
        t_start = max(0, d)
        t_end = min(T - 1, T + d)  # exclusive upper bound on t
        if t_end <= t_start:
            continue
        q_t = s[t_start:t_end, :][:, indices]
        q_tp1 = s[t_start + 1 : t_end + 1, :][:, indices]
        a_tmd = a[t_start - d : t_end - d, :][:, indices]
        xs.append((a_tmd - q_t).reshape(-1))
        ys.append((q_tp1 - q_t).reshape(-1))
    if not xs:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    return np.concatenate(xs), np.concatenate(ys)


def compute_fir_impulse_response(
    eps: list[dict[str, Any]], indices: list[int]
) -> dict[str, Any]:
    """Fit FIR model dq[t] = sum_{m in FIR_LAGS} h_m * da[t - m]."""
    xs, ys = [], []
    max_lag = max(FIR_LAGS)
    min_lag = min(FIR_LAGS)
    for e in eps:
        dq = np.diff(e["states"][:, indices], axis=0)
        da = np.diff(e["actions"][:, indices], axis=0)
        T = dq.shape[0]
        t0 = max(0, max_lag)
        t1 = min(T, T + min_lag)
        if t1 <= t0:
            continue
        for j in range(len(indices)):
            ys.append(dq[t0:t1, j])
            xs.append(np.column_stack([da[t0 - m : t1 - m, j] for m in FIR_LAGS]))
    if not xs:
        return {"valid": False}
    X = np.vstack(xs)
    y = np.concatenate(ys)
    h, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ h
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    pos_h = np.maximum(h, 0.0)
    centroid_m = float(np.sum(np.array(FIR_LAGS) * pos_h) / np.sum(pos_h)) if np.sum(pos_h) > 1e-9 else None
    peak_idx = int(np.argmax(h))
    return {
        "valid": True,
        "r2": float(r2),
        "dc_gain_sum_h": float(np.sum(h)),
        "peak_lag_m": int(FIR_LAGS[peak_idx]),
        "peak_weight": float(h[peak_idx]),
        "positive_centroid_m": centroid_m,
        "weights": {str(m): float(v) for m, v in zip(FIR_LAGS, h)},
    }


def compute_transfer_function(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit q[t+1] - q[t] ≈ alpha * (a[t-d] - q[t]) across delays d in TRANSFER_DELAYS."""
    dt_mean = float(np.mean([e["dt_s"] for e in eps]))

    arm_by_delay: dict[str, Any] = {}
    prox_by_delay: dict[str, Any] = {}
    wrist_by_delay: dict[str, Any] = {}
    grip_by_delay: dict[str, Any] = {}
    best_arm_d = None
    best_arm_r2 = -1e18
    best_causal_arm_d = None
    best_causal_arm_r2 = -1e18
    best_grip_d = None
    best_grip_r2 = -1e18

    for d in TRANSFER_DELAYS:
        xa, ya = _collect_transfer_pairs(eps, d, ARM_INDICES)
        fit_a = _fit_first_order(xa, ya, dt_mean)
        arm_by_delay[str(d)] = fit_a
        if fit_a.get("valid"):
            r2_val = fit_a["no_bias"]["r2"]
            if r2_val > best_arm_r2:
                best_arm_r2 = r2_val
                best_arm_d = d
            if d >= 0 and r2_val > best_causal_arm_r2:
                best_causal_arm_r2 = r2_val
                best_causal_arm_d = d

        xp, yp = _collect_transfer_pairs(eps, d, PROX_INDICES)
        prox_by_delay[str(d)] = _fit_first_order(xp, yp, dt_mean)

        xw, yw = _collect_transfer_pairs(eps, d, WRIST_INDICES)
        wrist_by_delay[str(d)] = _fit_first_order(xw, yw, dt_mean)

        xg, yg = _collect_transfer_pairs(eps, d, GRIP_INDICES)
        fit_g = _fit_first_order(xg, yg, dt_mean)
        grip_by_delay[str(d)] = fit_g
        if fit_g.get("valid") and fit_g["no_bias"]["r2"] > best_grip_r2:
            best_grip_r2 = fit_g["no_bias"]["r2"]
            best_grip_d = d

    # Per joint type (pooled left + right) best delay (all d and causal d>=0)
    per_joint_type: dict[str, Any] = {}
    for jt, idxs in JOINT_TYPE_INDICES.items():
        best_d = None
        best_r2 = -1e18
        best_causal_d = None
        best_causal_r2 = -1e18
        by_d: dict[str, Any] = {}
        for d in TRANSFER_DELAYS:
            xj, yj = _collect_transfer_pairs(eps, d, idxs)
            fit_j = _fit_first_order(xj, yj, dt_mean)
            by_d[str(d)] = fit_j
            if fit_j.get("valid"):
                r2_j = fit_j["with_bias"]["r2"]
                if r2_j > best_r2:
                    best_r2 = r2_j
                    best_d = d
                if d >= 0 and r2_j > best_causal_r2:
                    best_causal_r2 = r2_j
                    best_causal_d = d
        per_joint_type[jt] = {
            "best_delay_d": best_d,
            "best_fit": by_d[str(best_d)] if best_d is not None else None,
            "best_causal_delay_d": best_causal_d,
            "best_causal_fit": by_d[str(best_causal_d)] if best_causal_d is not None else None,
            "fit_at_d0": by_d["0"],
        }

    # Per individual dim at best_causal_arm_d (for arm) and best_grip_d (for grip)
    per_dim: dict[str, Any] = {}
    for j, name in enumerate(DIM_NAMES):
        d_ref = best_grip_d if j in GRIP_INDICES else best_causal_arm_d
        if d_ref is None:
            continue
        xj, yj = _collect_transfer_pairs(eps, d_ref, [j])
        fit_j = _fit_first_order(xj, yj, dt_mean)
        per_dim[name] = {"delay_d": d_ref, "fit": fit_j}

    fir = {
        "arm_all": compute_fir_impulse_response(eps, ARM_INDICES),
        "prox_j123": compute_fir_impulse_response(eps, PROX_INDICES),
        "wrist_j456": compute_fir_impulse_response(eps, WRIST_INDICES),
    }

    return {
        "best_arm_delay_d": best_arm_d,
        "best_arm_fit": arm_by_delay[str(best_arm_d)] if best_arm_d is not None else None,
        "best_causal_arm_delay_d": best_causal_arm_d,
        "best_causal_arm_fit": arm_by_delay[str(best_causal_arm_d)] if best_causal_arm_d is not None else None,
        "arm_by_delay": arm_by_delay,
        "prox_j123_by_delay": prox_by_delay,
        "wrist_j456_by_delay": wrist_by_delay,
        "best_grip_delay_d": best_grip_d,
        "best_grip_fit": grip_by_delay[str(best_grip_d)] if best_grip_d is not None else None,
        "grip_by_delay": grip_by_delay,
        "per_joint_type": per_joint_type,
        "per_dim_at_best_delay": per_dim,
        "fir_impulse_response": fir,
    }


def detect_gripper_transitions(
    signal: np.ndarray, close_thresh: float, open_thresh: float
) -> dict[str, Any]:
    """Count grasp (open -> closed) and release (closed -> open) transitions using hysteresis."""
    if signal.size == 0:
        return {"grasps": 0, "releases": 0, "grasp_segments": []}
    # Initialize state from first sample crossing either threshold (default open if > midpoint)
    mid = 0.5 * (close_thresh + open_thresh)
    state = "closed" if signal[0] < mid else "open"
    grasps = 0
    releases = 0
    segments: list[dict[str, Any]] = []
    seg_start = 0 if state == "closed" else None

    for t in range(1, signal.size):
        v = float(signal[t])
        if state == "open" and v < close_thresh:
            state = "closed"
            grasps += 1
            seg_start = t
        elif state == "closed" and v > open_thresh:
            state = "open"
            releases += 1
            if seg_start is not None:
                segments.append({"start_t": seg_start, "end_t": t, "length_steps": t - seg_start})
                seg_start = None
    if state == "closed" and seg_start is not None:
        segments.append(
            {
                "start_t": seg_start,
                "end_t": int(signal.size - 1),
                "length_steps": int(signal.size - 1 - seg_start),
                "open_ended": True,
            }
        )
    return {"grasps": grasps, "releases": releases, "grasp_segments": segments}


def _grip_regime_stats(s_vals: np.ndarray, a_vals: np.ndarray, total_n: int) -> dict[str, Any]:
    n = int(s_vals.size)
    if n == 0:
        return {"count": 0, "fraction": 0.0}
    diff = s_vals - a_vals
    return {
        "count": n,
        "fraction": float(n / total_n) if total_n > 0 else 0.0,
        "mean_state": float(np.mean(s_vals)),
        "min_state": float(np.min(s_vals)),
        "mean_action": float(np.mean(a_vals)),
        "min_action": float(np.min(a_vals)),
        "diff_mean": float(np.mean(diff)),
        "diff_std": float(np.std(diff)),
        "diff_median": float(np.median(diff)),
        "diff_min": float(np.min(diff)),
        "diff_max": float(np.max(diff)),
        "diff_mae": float(np.mean(np.abs(diff))),
        "diff_rmse": float(np.sqrt(np.mean(diff**2))),
    }


def analyze_gripper_for_episodes(eps: list[dict[str, Any]], k_lag: int = 0) -> dict[str, Any]:
    """Analyze gripper transitions and state_grip - action_grip across closing/open regimes."""
    all_s_k0, all_a_k0 = [], []
    all_s_kl, all_a_kl = [], []

    total_grasps_hard = 0
    total_releases_hard = 0
    total_grasps_soft = 0
    total_releases_soft = 0

    for e in eps:
        s, a = e["states"], e["actions"]
        T = s.shape[0]
        for idx in GRIP_INDICES:
            tr_hard = detect_gripper_transitions(a[:, idx], close_thresh=0.30, open_thresh=0.70)
            tr_soft = detect_gripper_transitions(a[:, idx], close_thresh=0.65, open_thresh=0.80)
            total_grasps_hard += tr_hard["grasps"]
            total_releases_hard += tr_hard["releases"]
            total_grasps_soft += tr_soft["grasps"]
            total_releases_soft += tr_soft["releases"]

            all_s_k0.append(s[:, idx])
            all_a_k0.append(a[:, idx])
            if k_lag >= 0:
                all_s_kl.append(s[k_lag:, idx])
                all_a_kl.append(a[: T - k_lag, idx])
            else:
                all_s_kl.append(s[: T + k_lag, idx])
                all_a_kl.append(a[-k_lag:, idx])

    s0 = np.concatenate(all_s_k0)
    a0 = np.concatenate(all_a_k0)
    sl = np.concatenate(all_s_kl)
    al = np.concatenate(all_a_kl)

    def regimes(sv: np.ndarray, av: np.ndarray) -> dict[str, Any]:
        tot = int(sv.size)
        m_close_03 = av < 0.3
        m_mid = (av >= 0.3) & (av <= 0.7)
        m_grasp_06 = av < 0.6
        m_open_07 = av > 0.7
        return {
            "closing_a_lt_0p3": _grip_regime_stats(sv[m_close_03], av[m_close_03], tot),
            "intermediate_0p3_to_0p7": _grip_regime_stats(sv[m_mid], av[m_mid], tot),
            "grasping_a_lt_0p6": _grip_regime_stats(sv[m_grasp_06], av[m_grasp_06], tot),
            "open_a_gt_0p7": _grip_regime_stats(sv[m_open_07], av[m_open_07], tot),
            "all": _grip_regime_stats(sv, av, tot),
        }

    return {
        "transitions_hard_0p3_0p7": {
            "grasps": total_grasps_hard,
            "releases": total_releases_hard,
        },
        "transitions_soft_0p65_0p8": {
            "grasps": total_grasps_soft,
            "releases": total_releases_soft,
        },
        "regimes_lag_0": regimes(s0, a0),
        "regimes_at_lag_k": {
            "k_lag": k_lag,
            "stats": regimes(sl, al),
        },
    }


def analyze_episode_gripper(ep: dict[str, Any], k_lag: int) -> dict[str, Any]:
    s, a = ep["states"], ep["actions"]
    sides: dict[str, Any] = {}
    for side, idx in [("left", 6), ("right", 13)]:
        tr_hard = detect_gripper_transitions(a[:, idx], close_thresh=0.30, open_thresh=0.70)
        tr_soft = detect_gripper_transitions(a[:, idx], close_thresh=0.65, open_thresh=0.80)
        sv, av = s[:, idx], a[:, idx]
        tot = int(sv.size)
        sides[side] = {
            "state_min": float(np.min(sv)),
            "state_max": float(np.max(sv)),
            "action_min": float(np.min(av)),
            "action_max": float(np.max(av)),
            "transitions_hard_0p3_0p7": {
                "grasps": tr_hard["grasps"],
                "releases": tr_hard["releases"],
            },
            "transitions_soft_0p65_0p8": {
                "grasps": tr_soft["grasps"],
                "releases": tr_soft["releases"],
                "num_segments": len(tr_soft["grasp_segments"]),
            },
            "closing_a_lt_0p3": _grip_regime_stats(sv[av < 0.3], av[av < 0.3], tot),
            "grasping_a_lt_0p6": _grip_regime_stats(sv[av < 0.6], av[av < 0.6], tot),
            "open_a_gt_0p7": _grip_regime_stats(sv[av > 0.7], av[av > 0.7], tot),
        }
    combined = analyze_gripper_for_episodes([ep], k_lag=k_lag)
    return {"sides": sides, "combined": combined}


def main() -> None:
    episodes = load_episodes()
    if not episodes:
        raise RuntimeError(f"No episodes found in {EPISODES_DIR}")

    domain_groups: dict[str, list[dict[str, Any]]] = {
        "real_put": [e for e in episodes if e["domain"] == "real_put"],
        "real_throw": [e for e in episodes if e["domain"] == "real_throw"],
        "real_all": [e for e in episodes if e["domain"] in ("real_put", "real_throw")],
        "sim_put": [e for e in episodes if e["domain"] == "sim_put"],
    }

    # Per-domain analyses
    domain_results: dict[str, Any] = {}
    for dom, eps in domain_groups.items():
        if not eps:
            continue
        lag_res = compute_lag_sweep_for_episodes(eps)
        steady_res = compute_steady_state_errors(eps)
        tf_res = compute_transfer_function(eps)
        k_grip_opt = lag_res["optimal_grip"]["k_star"]
        grip_res = analyze_gripper_for_episodes(eps, k_lag=k_grip_opt)

        # Aggregate velocity stats per domain
        dq_all = np.concatenate([np.diff(e["states"], axis=0) / e["dt_s"] for e in eps], axis=0)
        da_all = np.concatenate([np.diff(e["actions"], axis=0) / e["dt_s"] for e in eps], axis=0)

        domain_results[dom] = {
            "num_episodes": len(eps),
            "episode_ids": [e["episode_id"] for e in eps],
            "total_steps": int(sum(e["num_steps"] for e in eps)),
            "total_duration_s": float(sum(e["num_steps"] * e["dt_s"] for e in eps)),
            "arm_velocity_stats_rad_s": {
                "max_abs_dq_dt": float(np.max(np.abs(dq_all[:, ARM_INDICES]))),
                "p99_abs_dq_dt": float(np.percentile(np.abs(dq_all[:, ARM_INDICES]), 99)),
                "rms_dq_dt": float(np.sqrt(np.mean(dq_all[:, ARM_INDICES] ** 2))),
                "max_abs_da_dt": float(np.max(np.abs(da_all[:, ARM_INDICES]))),
                "rms_da_dt": float(np.sqrt(np.mean(da_all[:, ARM_INDICES] ** 2))),
            },
            "lag_sweep": lag_res,
            "steady_state_error": steady_res,
            "transfer_function": tf_res,
            "gripper_analysis": grip_res,
        }

    # Per-episode analyses
    episode_results: list[dict[str, Any]] = []
    for e in episodes:
        summary = summarize_episode(e)
        ep_lag = compute_lag_sweep_for_episodes([e])
        ep_steady = compute_steady_state_errors([e])
        ep_tf = compute_transfer_function([e])
        ep_grip = analyze_episode_gripper(e, k_lag=ep_lag["optimal_grip"]["k_star"])
        episode_results.append(
            {
                "summary": summary,
                "lag_sweep": ep_lag,
                "steady_state_error": ep_steady,
                "transfer_function": ep_tf,
                "gripper_analysis": ep_grip,
            }
        )

    report = {
        "metadata": {
            "num_episodes": len(episodes),
            "dim_names": DIM_NAMES,
            "arm_indices": ARM_INDICES,
            "grip_indices": GRIP_INDICES,
            "joint_limits": {name: list(DIM_LIMITS[i]) for i, name in enumerate(DIM_NAMES)},
            "lags_evaluated": LAGS,
            "transfer_delays_evaluated": TRANSFER_DELAYS,
            "steady_state_vel_threshold_rad_s": STEADY_VEL_THRESH,
        },
        "domains": domain_results,
        "episodes": episode_results,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    print_summary(report)


def print_summary(report: dict[str, Any]) -> None:
    print("=" * 100)
    print("1. PER-EPISODE SUMMARY & JOINT LIMIT CHECKS")
    print("=" * 100)
    header = (
        f"{'Episode':<18} {'Domain':<11} {'Steps':>6} {'Dur(s)':>7} {'FPS':>6} "
        f"{'NaN/Inf':>7} {'StLimV':>8} {'ActLimV':>8} {'Max|dq|':>8} {'RMS|dq|':>8}"
    )
    print(header)
    print("-" * len(header))
    for ep in report["episodes"]:
        s = ep["summary"]
        eid = s["episode_id"].replace("episode_", "")[:16]
        print(
            f"{eid:<18} {s['domain']:<11} {s['num_steps']:>6d} {s['duration_s']:>7.2f} "
            f"{s['fps']:>6.2f} {str(s['any_nan_or_inf']):>7} "
            f"{s['max_state_limit_violation']:>8.4f} {s['max_action_limit_violation']:>8.4f} "
            f"{s['arm_max_abs_dq_dt']:>8.3f} {s['arm_rms_dq_dt']:>8.3f}"
        )

    # Print any joint limit violations in detail
    print("\nJoint Limit Violations (if any):")
    found_viol = False
    for ep in report["episodes"]:
        s = ep["summary"]
        eid = s["episode_id"].replace("episode_", "")[:12]
        for jname, jinfo in s["per_joint"].items():
            if jinfo["state_max_violation"] > 0 or jinfo["action_max_violation"] > 0:
                found_viol = True
                print(
                    f"  {eid} ({s['domain']}) {jname}: limit=[{jinfo['limit_low']}, {jinfo['limit_high']}] "
                    f"state=[{jinfo['state_min']:.4f}, {jinfo['state_max']:.4f}] (viol={jinfo['state_max_violation']:.4f}, "
                    f"below={jinfo['state_below_limit_steps']}, above={jinfo['state_above_limit_steps']}) | "
                    f"action=[{jinfo['action_min']:.4f}, {jinfo['action_max']:.4f}] (viol={jinfo['action_max_violation']:.4f}, "
                    f"below={jinfo['action_below_limit_steps']}, above={jinfo['action_above_limit_steps']})"
                )
    if not found_viol:
        print("  None (all states and actions within YAM MuJoCo limits).")

    print("\n" + "=" * 100)
    print("2A. COMMAND-TO-STATE LAG SWEEP: ARM JOINTS (12D) RMSE (rad) vs LAG k (steps @ 30Hz)")
    print("=" * 100)
    lag_hdr = f"{'Domain':<12}" + "".join(f"{'k=' + str(k):>8}" for k in LAGS) + f" | {'k*':>3} {'k_cont':>6} {'ms':>6} {'Red%':>6}"
    print(lag_hdr)
    print("-" * len(lag_hdr))
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        d = report["domains"][dom]["lag_sweep"]
        opt = d["optimal_arm"]
        row = f"{dom:<12}"
        for k in LAGS:
            row += f"{d['by_lag'][str(k)]['arm_rmse']:>8.4f}"
        row += f" | {opt['k_star']:>3d} {opt['k_cont']:>6.2f} {opt['lag_cont_ms']:>6.1f} {opt['rmse_reduction_pct']:>5.1f}%"
        print(row)

    print("\nARM JOINTS (12D) MAE (rad) vs LAG k:")
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        d = report["domains"][dom]["lag_sweep"]
        opt = d["optimal_arm"]
        row = f"{dom:<12}"
        for k in LAGS:
            row += f"{d['by_lag'][str(k)]['arm_mae']:>8.4f}"
        row += f" | k*={opt['k_star']} MAE@0={opt['mae_at_k0']:.4f} MAE@k*={opt['mae_at_kstar']:.4f}"
        print(row)

    print("\nGRIPPERS (2D) RMSE vs LAG k:")
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        d = report["domains"][dom]["lag_sweep"]
        opt = d["optimal_grip"]
        row = f"{dom:<12}"
        for k in LAGS:
            row += f"{d['by_lag'][str(k)]['grip_rmse']:>8.4f}"
        row += f" | {opt['k_star']:>3d} {opt['k_cont']:>6.2f} {opt['lag_cont_ms']:>6.1f} {opt['rmse_reduction_pct']:>5.1f}%"
        print(row)

    print("\nPer-Episode Optimal Arm Lag k*:")
    for ep in report["episodes"]:
        s = ep["summary"]
        opt = ep["lag_sweep"]["optimal_arm"]
        opt_m = ep["lag_sweep"]["optimal_arm_moving_gt_0p1"]
        gopt = ep["lag_sweep"]["optimal_grip"]
        eid = s["episode_id"].replace("episode_", "")[:12]
        print(
            f"  {eid} ({s['domain']:<10}): arm k*={opt['k_star']} (k_cont={opt['k_cont']:.2f}, {opt['lag_cont_ms']:.1f}ms) "
            f"RMSE {opt['rmse_at_k0']:.4f}->{opt['rmse_at_kstar']:.4f} | moving k*={opt_m['k_star']} ({opt_m['k_cont']:.2f}) | "
            f"grip k*={gopt['k_star']} ({gopt['k_cont']:.2f})"
        )

    print("\nOptimal Lag k* per Joint Type (pooled L+R):")
    jhdr = f"{'Domain':<12}" + "".join(f"{jt:>12}" for jt in JOINT_TYPES)
    print(jhdr)
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        opt_jt = report["domains"][dom]["lag_sweep"]["optimal_per_joint_type"]
        row = f"{dom:<12}"
        for jt in JOINT_TYPES:
            row += f"{opt_jt[jt]['k_star']:>4d}({opt_jt[jt]['k_cont']:>4.1f})  "
        print(row)

    print("\n" + "=" * 100)
    print("2B. STEADY-STATE ERROR (state - action, rad) | |dq/dt| < 0.05 rad/s")
    print("=" * 100)
    for mode_key, label in [
        ("steady_q_only", "Condition: |dq/dt| < 0.05 rad/s"),
        ("steady_q_and_action", "Condition: |dq/dt| < 0.05 AND |da/dt| < 0.05 rad/s (strict steady-state)"),
    ]:
        print(f"\n[{label}]")
        shdr = f"{'Domain':<12} {'Joint':<8} {'Frac':>6} {'Mean(s-a)':>11} {'Std':>9} {'MAE':>9} {'RMSE':>9}"
        print(shdr)
        print("-" * len(shdr))
        for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
            blk = report["domains"][dom]["steady_state_error"][mode_key]
            for jt in ["j1", "j2", "j3", "j4", "j5", "j6", "grip"]:
                st = blk["per_joint_type"][jt]
                print(
                    f"{dom:<12} {jt:<8} {st['fraction']:>6.2f} {st['mean']:>+11.5f} "
                    f"{st['std']:>9.5f} {st['mae']:>9.5f} {st['rmse']:>9.5f}"
                )
            st_arm = blk["arm_all"]
            print(
                f"{dom:<12} {'ARM_ALL':<8} {st_arm['fraction']:>6.2f} {st_arm['mean']:>+11.5f} "
                f"{st_arm['std']:>9.5f} {st_arm['mae']:>9.5f} {st_arm['rmse']:>9.5f}"
            )
            print("-" * len(shdr))

    print("\nLeft vs Right J2 & J3 Gravity Sag Check (strict steady-state |dq|<0.05 & |da|<0.05):")
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        pd = report["domains"][dom]["steady_state_error"]["steady_q_and_action"]["per_dim"]
        parts = []
        for jn in ["left_j2", "right_j2", "left_j3", "right_j3"]:
            st = pd[jn]
            parts.append(f"{jn}={st['mean']:+.5f}±{st['std']:.4f} (MAE={st['mae']:.4f}, r_q={st.get('corr_with_q') or 0:+.2f})")
        print(f"  {dom:<11}: " + " | ".join(parts))

    print("\n" + "=" * 100)
    print("2C. FIRST-ORDER TRANSFER FUNCTION: q[t+1] - q[t] = alpha * (a[t-d] - q[t]) (+ b)")
    print("=" * 100)
    thdr = (
        f"{'Domain':<11} {'d':>2} | {'alpha(0)':>8} {'tau_E(ms)':>9} {'tau_Z(ms)':>9} {'R2(0)':>7} | "
        f"{'alpha(b)':>8} {'tau_Z_b':>8} {'ss_bias':>9} {'R2(b)':>7}"
    )
    print(thdr)
    print("-" * len(thdr))
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        tf = report["domains"][dom]["transfer_function"]
        for d in TRANSFER_DELAYS:
            fit = tf["arm_by_delay"][str(d)]
            nb = fit["no_bias"]
            wb = fit["with_bias"]
            star = "*" if d == tf["best_arm_delay_d"] else " "
            te = f"{nb['tau_euler_ms']:9.1f}" if nb["tau_euler_ms"] is not None else "      N/A"
            tz = f"{nb['tau_zoh_ms']:9.1f}" if nb["tau_zoh_ms"] is not None else "      N/A"
            tzb = f"{wb['tau_zoh_ms']:8.1f}" if wb["tau_zoh_ms"] is not None else "     N/A"
            ssb = f"{wb['implied_ss_q_minus_a']:+9.5f}" if wb["implied_ss_q_minus_a"] is not None else "      N/A"
            print(
                f"{dom:<11} {d:>2}{star}| {nb['alpha_step']:>8.4f} {te} {tz} {nb['r2']:>7.4f} | "
                f"{wb['alpha_step']:>8.4f} {tzb} {ssb} {wb['r2']:>7.4f}"
            )
        print("-" * len(thdr))

    print("\nPer-Joint-Type Best Transfer Function (with bias):")
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        pjt = report["domains"][dom]["transfer_function"]["per_joint_type"]
        print(f"  {dom}:")
        for jt in JOINT_TYPES:
            info = pjt[jt]
            d = info["best_delay_d"]
            wb = info["best_fit"]["with_bias"]
            tz = f"{wb['tau_zoh_ms']:.1f}ms" if wb["tau_zoh_ms"] is not None else "N/A"
            ssb = f"{wb['implied_ss_q_minus_a']:+.4f}" if wb["implied_ss_q_minus_a"] is not None else "N/A"
            print(
                f"    {jt:<5}: d*={d:>2d}, alpha={wb['alpha_step']:.4f}, tau_zoh={tz:<8}, "
                f"R2={wb['r2']:.4f}, ss_bias={ssb}"
            )

    print("\nFIR Impulse Response dq[t] = sum h_m * da[t-m] (Proximal j1-3 vs Wrist j4-6):")
    for grp in ["arm_all", "prox_j123", "wrist_j456"]:
        print(f"  [{grp}]")
        for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
            f = report["domains"][dom]["transfer_function"]["fir_impulse_response"][grp]
            w_str = " ".join(f"{m:+d}:{f['weights'][str(m)]:+.2f}" for m in range(-1, 9))
            print(
                f"    {dom:<11} R2={f['r2']:.4f} sum={f['dc_gain_sum_h']:.3f} "
                f"peak_m={f['peak_lag_m']:+d}({f['peak_weight']:.2f}) cent={f['positive_centroid_m']:.2f} | {w_str}"
            )

    print("\n" + "=" * 100)
    print("2D. GRIPPER BEHAVIOR ANALYSIS")
    print("=" * 100)
    print("Per-Episode Grasp/Release Transitions:")
    ghdr = (
        f"{'Episode':<14} {'Domain':<11} {'Soft(0.65/0.8) G/R':>20} {'Hard(0.3/0.7) G/R':>19} "
        f"{'n(a<0.3)':>8} {'s-a(a<0.3)':>11} {'n(a<0.6)':>8} {'s-a(a<0.6)':>11} {'s-a(a>0.7)':>11}"
    )
    print(ghdr)
    print("-" * len(ghdr))
    for ep in report["episodes"]:
        s = ep["summary"]
        g = ep["gripper_analysis"]["combined"]
        eid = s["episode_id"].replace("episode_", "")[:12]
        r0 = g["regimes_lag_0"]
        c03 = r0["closing_a_lt_0p3"]
        c06 = r0["grasping_a_lt_0p6"]
        o07 = r0["open_a_gt_0p7"]
        d03 = f"{c03['diff_mean']:+.4f}" if c03["count"] > 0 else "N/A"
        d06 = f"{c06['diff_mean']:+.4f}" if c06["count"] > 0 else "N/A"
        d07 = f"{o07['diff_mean']:+.4f}" if o07["count"] > 0 else "N/A"
        gs, rs = g["transitions_soft_0p65_0p8"]["grasps"], g["transitions_soft_0p65_0p8"]["releases"]
        gh, rh = g["transitions_hard_0p3_0p7"]["grasps"], g["transitions_hard_0p3_0p7"]["releases"]
        print(
            f"{eid:<14} {s['domain']:<11} {f'{gs}G / {rs}R':>20} {f'{gh}G / {rh}R':>19} "
            f"{c03['count']:>8d} {d03:>11} {c06['count']:>8d} {d06:>11} {d07:>11}"
        )

    print("\nDomain-Pooled Gripper State - Action by Regime (lag=0):")
    for dom in ["real_put", "real_throw", "real_all", "sim_put"]:
        g = report["domains"][dom]["gripper_analysis"]
        r0 = g["regimes_lag_0"]
        print(f"  {dom} (soft={g['transitions_soft_0p65_0p8']['grasps']}G/{g['transitions_soft_0p65_0p8']['releases']}R, hard={g['transitions_hard_0p3_0p7']['grasps']}G/{g['transitions_hard_0p3_0p7']['releases']}R):")
        for rname in ["closing_a_lt_0p3", "intermediate_0p3_to_0p7", "grasping_a_lt_0p6", "open_a_gt_0p7"]:
            st = r0[rname]
            if st["count"] == 0:
                print(f"    {rname:<24}: n=0")
            else:
                print(
                    f"    {rname:<24}: n={st['count']:>4d} ({st['fraction']*100:>5.1f}%), "
                    f"mean_s={st['mean_state']:.3f}, mean_a={st['mean_action']:.3f}, "
                    f"s-a={st['diff_mean']:+.4f}±{st['diff_std']:.4f} (med={st['diff_median']:+.4f}, MAE={st['diff_mae']:.4f})"
                )

    print(f"\nSaved full JSON report to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
