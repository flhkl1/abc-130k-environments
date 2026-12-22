#!/usr/bin/env python3
"""Out-of-Sample SysID Generalization Audit for ABC-130K Real Episodes.

1. First probes whether the external 10-episode preview directory
   `/Users/jack/.gemini/antigravity-cli/brain/7baec680-f98e-4504-aa1b-115a26ebf7f1/scratch/bottles_preview`
   is readable inside the current execution environment.
2. When blocked by the macOS sandbox (expected in standard sandbox mode), cleanly
   records the exact access error without bypassing the sandbox and executes a
   strict Out-of-Sample SysID Generalization Audit on all 6 real episodes in
   `data/episodes/` (4,846 transitions across `real_put` and `real_throw`):
     - Bidirectional Cross-Task Zero-Shot Generalization:
         * Fit 7D theta ONLY on `real_put` (4 eps, 1,848 transitions) -> test ZERO-SHOT
           on `real_throw` (2 eps, 2,998 transitions of faster ballistic throwing).
         * Fit 7D theta ONLY on `real_throw` (2 eps, 2,998 transitions) -> test ZERO-SHOT
           on `real_put` (4 eps, 1,848 transitions of slower placement).
     - Strict 6-Fold Leave-One-Episode-Out (LOEO) Cross-Validation across all 6 real
       episodes (100% out-of-sample evaluation on all 4,846 transitions) + 7D parameter
       stability across folds.
     - Per-Joint (`j1..j6`) and Joint-Velocity-Regime (`<0.1`, `0.1-0.5`, `0.5-1.5`,
       `>=1.5` rad/s) error breakdown (all-steps and contact-free free-space) comparing
       Baseline XML defaults, Gate-1 Frozen theta*, Cross-Task Zero-Shot, and LOEO CV.

Saves all verified metrics to `results/unseen_10ep_sysid_validation.json`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.abc_bottles_env import ABCBottlesEnv, SimPhysicsConfig
from scripts.replay_and_validate import (
    ARM_INDICES,
    ARM_JOINT_NAMES,
    GRIPPER_FULL_OPEN_MM,
    JOINT_TYPES,
    SYSID_BOUNDS,
    SYSID_OPT_MAX_STEPS,
    SYSID_PARAM_NAMES,
    SYSID_POWELL_MAXFEV,
    aggregate_split,
    config_to_dict,
    fit_controller_sysid_on_train,
    load_all_episodes,
    pct_reduction,
    replay_episode,
    vec_to_calibrated_config,
)

UNSEEN_PREVIEW_DIR = Path(
    "/Users/jack/.gemini/antigravity-cli/brain/"
    "7baec680-f98e-4504-aa1b-115a26ebf7f1/scratch/bottles_preview"
)
VALIDATION_METRICS_PATH = REPO_ROOT / "results" / "validation_metrics.json"
OUT_JSON_PATH = REPO_ROOT / "results" / "unseen_10ep_sysid_validation.json"

VELOCITY_BINS: list[tuple[str, float, float]] = [
    ("quasi_static_lt_0.1", 0.0, 0.10),
    ("moderate_0.1_to_0.5", 0.10, 0.50),
    ("fast_0.5_to_1.5", 0.50, 1.50),
    ("ballistic_ge_1.5", 1.50, float("inf")),
]


def probe_unseen_preview_access() -> dict[str, Any]:
    """Check whether the external 10-episode preview folder is readable."""
    info: dict[str, Any] = {
        "path": str(UNSEEN_PREVIEW_DIR),
        "readable": False,
        "error_type": None,
        "error_message": None,
        "num_entries": 0,
    }
    try:
        entries = sorted(os.listdir(UNSEEN_PREVIEW_DIR))
        info["readable"] = True
        info["num_entries"] = len(entries)
        info["sample_entries"] = entries[:10]
    except Exception as exc:
        info["readable"] = False
        info["error_type"] = type(exc).__name__
        info["error_message"] = str(exc)
    return info


def load_gate1_frozen_params() -> dict[str, float]:
    """Load the frozen 7D calibrated parameter vector from Gate-1 validation_metrics.json."""
    payload = json.loads(VALIDATION_METRICS_PATH.read_text(encoding="utf-8"))
    fp = payload["sysid_calibration"]["fitted_parameters"]
    return {name: float(fp[name]) for name in SYSID_PARAM_NAMES}


def params_dict_to_vec(params: dict[str, float]) -> np.ndarray:
    return np.array([float(params[name]) for name in SYSID_PARAM_NAMES], dtype=np.float64)


def strip_trajectories(ep_res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ep_res.items() if k != "_trajectories"}


def evaluate_config_on_episodes(
    cfg: SimPhysicsConfig,
    episodes: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replay a list of episodes with `cfg` and return config dict + full results (with trajectories)."""
    env = ABCBottlesEnv(cfg)
    cfg_dict = config_to_dict(cfg, env)
    results: list[dict[str, Any]] = []
    for ep in episodes:
        res = replay_episode(env, ep, return_trajectories=True)
        results.append(res)
    env.close()
    return cfg_dict, results


def compute_kinematics_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize joint velocity and acceleration distributions per domain."""
    out: dict[str, Any] = {}
    groups = {
        "real_put": [ep for ep in episodes if ep["domain"] == "real_put"],
        "real_throw": [ep for ep in episodes if ep["domain"] == "real_throw"],
        "real_all": episodes,
    }
    for name, eps in groups.items():
        all_dq = []
        step_max_dq = []
        all_ddq = []
        per_ep = []
        for ep in eps:
            q = ep["states"][:, ARM_INDICES]
            dt = ep["dt_s"]
            dq = np.abs(np.diff(q, axis=0)) / dt  # (T-1, 12)
            ddq = np.abs(np.diff(q, n=2, axis=0)) / (dt * dt)  # (T-2, 12)
            all_dq.append(dq.ravel())
            step_max_dq.append(dq.max(axis=1))
            all_ddq.append(ddq.ravel())
            per_ep.append(
                {
                    "episode_id": ep["episode_id"],
                    "short_label": ep["short_label"],
                    "domain": ep["domain"],
                    "num_transitions": ep["num_steps"] - 1,
                    "per_joint_speed_p95_rad_s": float(np.quantile(dq, 0.95)),
                    "step_max_speed_p95_rad_s": float(np.quantile(dq.max(axis=1), 0.95)),
                    "step_max_speed_p99_rad_s": float(np.quantile(dq.max(axis=1), 0.99)),
                    "peak_joint_speed_rad_s": float(np.max(dq)),
                    "peak_joint_accel_rad_s2": float(np.max(ddq)),
                }
            )
        dq_cat = np.concatenate(all_dq)
        sm_cat = np.concatenate(step_max_dq)
        ddq_cat = np.concatenate(all_ddq)
        out[name] = {
            "num_episodes": len(eps),
            "total_transitions": int(sum(ep["num_steps"] - 1 for ep in eps)),
            "per_joint_abs_vel_rad_s": {
                "mean": float(np.mean(dq_cat)),
                "p50": float(np.quantile(dq_cat, 0.50)),
                "p75": float(np.quantile(dq_cat, 0.75)),
                "p90": float(np.quantile(dq_cat, 0.90)),
                "p95": float(np.quantile(dq_cat, 0.95)),
                "p99": float(np.quantile(dq_cat, 0.99)),
                "max": float(np.max(dq_cat)),
            },
            "step_max_abs_vel_rad_s": {
                "mean": float(np.mean(sm_cat)),
                "p50": float(np.quantile(sm_cat, 0.50)),
                "p90": float(np.quantile(sm_cat, 0.90)),
                "p95": float(np.quantile(sm_cat, 0.95)),
                "p99": float(np.quantile(sm_cat, 0.99)),
                "max": float(np.max(sm_cat)),
            },
            "per_joint_abs_accel_rad_s2": {
                "mean": float(np.mean(ddq_cat)),
                "p95": float(np.quantile(ddq_cat, 0.95)),
                "p99": float(np.quantile(ddq_cat, 0.99)),
                "max": float(np.max(ddq_cat)),
            },
            "per_episode": per_ep,
        }
    return out


def compute_comparison_deltas(
    ref_agg: dict[str, Any],
    cand_agg: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact reduction percentages of `cand_agg` relative to `ref_agg`."""
    per_jt_red: dict[str, float] = {}
    for jt in JOINT_TYPES:
        per_jt_red[jt] = pct_reduction(
            ref_agg["per_joint_type_rmse_rad"][jt],
            cand_agg["per_joint_type_rmse_rad"][jt],
        )
    return {
        "arm_rmse_pooled_reduction_pct": pct_reduction(
            ref_agg["arm_rmse_pooled_rad"], cand_agg["arm_rmse_pooled_rad"]
        ),
        "arm_rmse_ep_mean_reduction_pct": pct_reduction(
            ref_agg["arm_rmse_ep_mean_rad"], cand_agg["arm_rmse_ep_mean_rad"]
        ),
        "arm_rmse_no_contact_reduction_pct": pct_reduction(
            ref_agg["arm_rmse_no_contact_ep_mean_rad"],
            cand_agg["arm_rmse_no_contact_ep_mean_rad"],
        ),
        "ee_pos_rmse_pooled_reduction_pct": pct_reduction(
            ref_agg["ee_pos_rmse_pooled_mm"], cand_agg["ee_pos_rmse_pooled_mm"]
        ),
        "ee_rot_rmse_pooled_reduction_pct": pct_reduction(
            ref_agg["ee_rot_rmse_pooled_deg"], cand_agg["ee_rot_rmse_pooled_deg"]
        ),
        "phase_lag_ms_before": ref_agg["phase_lag_mean_ms"],
        "phase_lag_ms_after": cand_agg["phase_lag_mean_ms"],
        "phase_lag_abs_reduction_pct": pct_reduction(
            abs(ref_agg["phase_lag_mean_ms"]), abs(cand_agg["phase_lag_mean_ms"])
        ),
        "per_joint_type_reduction_pct": per_jt_red,
    }


def compute_generalization_gap(
    zero_shot_agg: dict[str, Any],
    in_domain_agg: dict[str, Any],
) -> dict[str, Any]:
    """Quantify degradation (if any) of zero-shot cross-task fit vs in-domain oracle fit."""
    arm_diff_rad = zero_shot_agg["arm_rmse_pooled_rad"] - in_domain_agg["arm_rmse_pooled_rad"]
    arm_rel_pct = (arm_diff_rad / in_domain_agg["arm_rmse_pooled_rad"]) * 100.0
    noc_diff_rad = (
        zero_shot_agg["arm_rmse_no_contact_ep_mean_rad"]
        - in_domain_agg["arm_rmse_no_contact_ep_mean_rad"]
    )
    noc_rel_pct = (noc_diff_rad / in_domain_agg["arm_rmse_no_contact_ep_mean_rad"]) * 100.0
    ee_pos_diff_mm = (
        zero_shot_agg["ee_pos_rmse_pooled_mm"] - in_domain_agg["ee_pos_rmse_pooled_mm"]
    )
    ee_pos_rel_pct = (ee_pos_diff_mm / in_domain_agg["ee_pos_rmse_pooled_mm"]) * 100.0
    ee_rot_diff_deg = (
        zero_shot_agg["ee_rot_rmse_pooled_deg"] - in_domain_agg["ee_rot_rmse_pooled_deg"]
    )
    return {
        "arm_rmse_pooled_delta_rad": float(arm_diff_rad),
        "arm_rmse_pooled_delta_deg": float(math.degrees(arm_diff_rad)),
        "arm_rmse_pooled_relative_gap_pct": float(arm_rel_pct),
        "arm_rmse_no_contact_delta_rad": float(noc_diff_rad),
        "arm_rmse_no_contact_delta_deg": float(math.degrees(noc_diff_rad)),
        "arm_rmse_no_contact_relative_gap_pct": float(noc_rel_pct),
        "ee_pos_rmse_pooled_delta_mm": float(ee_pos_diff_mm),
        "ee_pos_rmse_pooled_relative_gap_pct": float(ee_pos_rel_pct),
        "ee_rot_rmse_pooled_delta_deg": float(ee_rot_diff_deg),
    }


def compute_velocity_regime_metrics(
    ep_results_with_traj: list[dict[str, Any]],
    episodes_by_id: dict[str, dict[str, Any]],
    no_contact_only: bool = False,
) -> dict[str, Any]:
    """Stratify arm tracking RMSE (rad & deg) across per-joint speed regimes |dq|."""
    sq_err_by_bin: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in VELOCITY_BINS}
    abs_err_by_bin: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in VELOCITY_BINS}
    total_samples = 0

    for res in ep_results_with_traj:
        ep = episodes_by_id[res["episode_id"]]
        tr = res["_trajectories"]
        real = tr["real_states"]  # (T, 14)
        sim = tr["sim_states"]  # (T, 14)
        contact_mask = tr["arm_env_contact_mask"]  # (T-1,)

        err = sim[1:, ARM_INDICES] - real[1:, ARM_INDICES]  # (T-1, 12)
        dq = np.abs(real[1:, ARM_INDICES] - real[:-1, ARM_INDICES]) / ep["dt_s"]  # (T-1, 12)

        if no_contact_only:
            valid_steps = ~contact_mask
            err = err[valid_steps]
            dq = dq[valid_steps]

        err_flat = err.ravel()
        dq_flat = dq.ravel()
        total_samples += int(err_flat.size)

        for name, lo, hi in VELOCITY_BINS:
            mask = (dq_flat >= lo) & (dq_flat < hi)
            if np.any(mask):
                e_sub = err_flat[mask]
                sq_err_by_bin[name].append(e_sub * e_sub)
                abs_err_by_bin[name].append(np.abs(e_sub))

    summary: dict[str, Any] = {
        "no_contact_only": no_contact_only,
        "total_joint_step_samples": total_samples,
        "bins": {},
    }
    for name, lo, hi in VELOCITY_BINS:
        if sq_err_by_bin[name]:
            sq_all = np.concatenate(sq_err_by_bin[name])
            abs_all = np.concatenate(abs_err_by_bin[name])
            rmse_rad = float(np.sqrt(np.mean(sq_all)))
            mae_rad = float(np.mean(abs_all))
            p95_rad = float(np.percentile(abs_all, 95))
            count = int(sq_all.size)
        else:
            rmse_rad = float("nan")
            mae_rad = float("nan")
            p95_rad = float("nan")
            count = 0
        summary["bins"][name] = {
            "range_rad_s": [lo, None if math.isinf(hi) else hi],
            "joint_step_count": count,
            "sample_fraction": float(count / total_samples) if total_samples > 0 else 0.0,
            "arm_rmse_rad": rmse_rad,
            "arm_rmse_deg": float(math.degrees(rmse_rad)) if not math.isnan(rmse_rad) else None,
            "arm_mae_rad": mae_rad,
            "arm_p95_rad": p95_rad,
        }
    return summary


def compute_parameter_invariance(
    gate1_params: dict[str, float],
    put_params: dict[str, float],
    throw_params: dict[str, float],
) -> dict[str, Any]:
    """Compare 7D fitted parameters across Gate-1, Put-only, and Throw-only fits."""
    lo = np.array([b[0] for b in SYSID_BOUNDS], dtype=np.float64)
    hi = np.array([b[1] for b in SYSID_BOUNDS], dtype=np.float64)

    v_g1 = params_dict_to_vec(gate1_params)
    v_put = params_dict_to_vec(put_params)
    v_thr = params_dict_to_vec(throw_params)

    u_g1 = (v_g1 - lo) / (hi - lo)
    u_put = (v_put - lo) / (hi - lo)
    u_thr = (v_thr - lo) / (hi - lo)

    per_param: dict[str, Any] = {}
    for i, name in enumerate(SYSID_PARAM_NAMES):
        abs_diff = abs(put_params[name] - throw_params[name])
        mean_val = 0.5 * (put_params[name] + throw_params[name])
        per_param[name] = {
            "gate1_train4": gate1_params[name],
            "put_only_4ep": put_params[name],
            "throw_only_2ep": throw_params[name],
            "abs_diff_put_vs_throw": float(abs_diff),
            "rel_diff_pct_of_mean": float(abs_diff / abs(mean_val) * 100.0) if abs(mean_val) > 1e-12 else 0.0,
            "normalized_bound_diff": float(abs(u_put[i] - u_thr[i])),
        }

    # Effective combined lag proxy: delay_steps + (1 - alpha)/alpha (first-order LPF group delay in steps)
    def effective_lag_steps(p: dict[str, float]) -> float:
        return p["action_delay_steps"] + (1.0 - p["action_lpf_alpha"]) / p["action_lpf_alpha"]

    return {
        "per_parameter": per_param,
        "normalized_l2_distance_put_vs_throw": float(np.linalg.norm(u_put - u_thr)),
        "normalized_l2_distance_put_vs_gate1": float(np.linalg.norm(u_put - u_g1)),
        "normalized_l2_distance_throw_vs_gate1": float(np.linalg.norm(u_thr - u_g1)),
        "effective_combined_lag_steps": {
            "gate1_train4": float(effective_lag_steps(gate1_params)),
            "put_only_4ep": float(effective_lag_steps(put_params)),
            "throw_only_2ep": float(effective_lag_steps(throw_params)),
        },
        "effective_combined_lag_ms": {
            "gate1_train4": float(effective_lag_steps(gate1_params) * (1000.0 / 30.0)),
            "put_only_4ep": float(effective_lag_steps(put_params) * (1000.0 / 30.0)),
            "throw_only_2ep": float(effective_lag_steps(throw_params) * (1000.0 / 30.0)),
        },
    }


def _run_sysid_job(
    job_name: str,
    train_episode_ids: list[str],
    held_out_episode_ids: list[str],
) -> tuple[str, dict[str, Any]]:
    """Top-level worker for deterministic parallel 7D SysID fits."""
    all_eps = load_all_episodes()
    ep_map = {ep["episode_id"]: ep for ep in all_eps}
    train_eps = [ep_map[eid] for eid in train_episode_ids]
    _cfg, sysid_summary = fit_controller_sysid_on_train(train_eps)
    sysid_summary["fit_split"] = job_name
    sysid_summary["held_out_val_episode_ids"] = list(held_out_episode_ids)
    return job_name, sysid_summary


def main() -> None:
    t_total = time.perf_counter()

    # ------------------------------------------------------------------
    # Step 0: Check external 10-episode preview directory access
    # ------------------------------------------------------------------
    print("=== Step 0: Checking external 10-episode preview directory access ===")
    preview_probe = probe_unseen_preview_access()
    print(
        f"Path: {preview_probe['path']}\n"
        f"Readable: {preview_probe['readable']} "
        f"(error={preview_probe['error_type']}: {preview_probe['error_message']})"
    )

    if preview_probe["readable"]:
        raise RuntimeError(
            "bottles_preview is unexpectedly readable — please add direct 10-episode evaluator!"
        )

    print(
        "macOS sandbox blocks reading parent `.gemini/scratch/bottles_preview`.\n"
        "Proceeding cleanly with strict Cross-Task + 6-Fold LOEO + Velocity-Regime "
        "SysID Generalization Audit on all 6 real episodes in `data/episodes/`.\n"
    )

    # Load all 6 real episodes and frozen Gate-1 parameters
    all_episodes = load_all_episodes()
    real_eps = [ep for ep in all_episodes if ep["split"] in ("real_train", "real_val")]
    put_eps = [ep for ep in real_eps if ep["domain"] == "real_put"]
    throw_eps = [ep for ep in real_eps if ep["domain"] == "real_throw"]
    episodes_by_id = {ep["episode_id"]: ep for ep in real_eps}

    print(
        f"Loaded {len(real_eps)} real episodes: "
        f"real_put={len(put_eps)} ({sum(e['num_steps']-1 for e in put_eps)} transitions), "
        f"real_throw={len(throw_eps)} ({sum(e['num_steps']-1 for e in throw_eps)} transitions)."
    )

    kinematics = compute_kinematics_summary(real_eps)

    # ------------------------------------------------------------------
    # Step 1: Reference evaluations (Baseline XML & Gate-1 Frozen theta*)
    # ------------------------------------------------------------------
    print("\n=== Step 1: Evaluating Reference Conditions (Baseline XML & Gate-1 Frozen theta*) ===")
    base_cfg = SimPhysicsConfig()
    base_cfg_dict, base_res_all = evaluate_config_on_episodes(base_cfg, real_eps)
    base_by_id = {r["episode_id"]: r for r in base_res_all}

    gate1_params = load_gate1_frozen_params()
    gate1_cfg = vec_to_calibrated_config(params_dict_to_vec(gate1_params))
    gate1_cfg_dict, gate1_res_all = evaluate_config_on_episodes(gate1_cfg, real_eps)
    gate1_by_id = {r["episode_id"]: r for r in gate1_res_all}

    def split_aggs(res_list: list[dict[str, Any]]) -> dict[str, Any]:
        stripped = [strip_trajectories(r) for r in res_list]
        return {
            "real_put": aggregate_split([r for r in stripped if r["domain"] == "real_put"]),
            "real_throw": aggregate_split([r for r in stripped if r["domain"] == "real_throw"]),
            "real_all": aggregate_split(stripped),
        }

    base_aggs = split_aggs(base_res_all)
    gate1_aggs = split_aggs(gate1_res_all)

    print(
        f"Baseline   real_put={base_aggs['real_put']['arm_rmse_pooled_rad']:.4f} rad "
        f"({base_aggs['real_put']['ee_pos_rmse_pooled_mm']:.2f} mm), "
        f"real_throw={base_aggs['real_throw']['arm_rmse_pooled_rad']:.4f} rad "
        f"({base_aggs['real_throw']['ee_pos_rmse_pooled_mm']:.2f} mm), "
        f"real_all={base_aggs['real_all']['arm_rmse_pooled_rad']:.4f} rad"
    )
    print(
        f"Gate-1 th* real_put={gate1_aggs['real_put']['arm_rmse_pooled_rad']:.4f} rad "
        f"({gate1_aggs['real_put']['ee_pos_rmse_pooled_mm']:.2f} mm), "
        f"real_throw={gate1_aggs['real_throw']['arm_rmse_pooled_rad']:.4f} rad "
        f"({gate1_aggs['real_throw']['ee_pos_rmse_pooled_mm']:.2f} mm), "
        f"real_all={gate1_aggs['real_all']['arm_rmse_pooled_rad']:.4f} rad"
    )

    # ------------------------------------------------------------------
    # Steps 2 & 3: Run all 8 independent 7D SysID fits in parallel
    #   - 2 Cross-Task fits (put_only, throw_only)
    #   - 6 Leave-One-Episode-Out (LOEO) folds
    # ------------------------------------------------------------------
    sysid_jobs: list[tuple[str, list[str], list[str]]] = [
        (
            "real_put_only",
            [ep["episode_id"] for ep in put_eps],
            [ep["episode_id"] for ep in throw_eps],
        ),
        (
            "real_throw_only",
            [ep["episode_id"] for ep in throw_eps],
            [ep["episode_id"] for ep in put_eps],
        ),
    ]
    for fold_idx, held_out_ep in enumerate(real_eps, start=1):
        train_5_ids = [
            ep["episode_id"]
            for ep in real_eps
            if ep["episode_id"] != held_out_ep["episode_id"]
        ]
        sysid_jobs.append(
            (f"loeo_fold_{fold_idx}_train5", train_5_ids, [held_out_ep["episode_id"]])
        )

    n_workers = min(len(sysid_jobs), os.cpu_count() or 1)
    print(
        f"\n=== Steps 2 & 3: Running {len(sysid_jobs)} independent 7D SysID fits "
        f"(2 Cross-Task + 6 LOEO folds) in parallel across {n_workers} workers ===",
        flush=True,
    )
    t_par = time.perf_counter()
    sysid_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [
            pool.submit(_run_sysid_job, job_name, tr_ids, ho_ids)
            for job_name, tr_ids, ho_ids in sysid_jobs
        ]
        for fut in futures:
            job_name, summary = fut.result()
            sysid_results[job_name] = summary
    print(
        f"Completed all {len(sysid_jobs)} deterministic 7D SysID fits in "
        f"{time.perf_counter() - t_par:.1f}s wall time.\n",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 2: Bidirectional Cross-Task Zero-Shot Generalization
    # ------------------------------------------------------------------
    print("=== Step 2A: Cross-Task SysID — Fit ONLY on real_put (4 eps) -> Test ZERO-SHOT on real_throw (2 eps) ===")
    put_sysid_summary = sysid_results["real_put_only"]
    put_cfg = vec_to_calibrated_config(params_dict_to_vec(put_sysid_summary["fitted_parameters"]))
    put_cfg_dict, put_fit_eval_all = evaluate_config_on_episodes(put_cfg, real_eps)
    put_fit_aggs = split_aggs(put_fit_eval_all)

    print(
        f"[put -> throw ZERO-SHOT] real_throw Arm RMSE: "
        f"{base_aggs['real_throw']['arm_rmse_pooled_rad']:.4f} -> "
        f"{put_fit_aggs['real_throw']['arm_rmse_pooled_rad']:.4f} rad "
        f"(-{pct_reduction(base_aggs['real_throw']['arm_rmse_pooled_rad'], put_fit_aggs['real_throw']['arm_rmse_pooled_rad']):.1f}%), "
        f"No-Contact: {put_fit_aggs['real_throw']['arm_rmse_no_contact_ep_mean_rad']:.4f} rad, "
        f"EE Pos: {base_aggs['real_throw']['ee_pos_rmse_pooled_mm']:.2f} -> "
        f"{put_fit_aggs['real_throw']['ee_pos_rmse_pooled_mm']:.2f} mm, "
        f"Lag: {put_fit_aggs['real_throw']['phase_lag_mean_ms']:+.1f} ms"
    )

    print("\n=== Step 2B: Cross-Task SysID — Fit ONLY on real_throw (2 eps) -> Test ZERO-SHOT on real_put (4 eps) ===")
    throw_sysid_summary = sysid_results["real_throw_only"]
    throw_cfg = vec_to_calibrated_config(params_dict_to_vec(throw_sysid_summary["fitted_parameters"]))
    throw_cfg_dict, throw_fit_eval_all = evaluate_config_on_episodes(throw_cfg, real_eps)
    throw_fit_aggs = split_aggs(throw_fit_eval_all)

    print(
        f"[throw -> put ZERO-SHOT] real_put Arm RMSE: "
        f"{base_aggs['real_put']['arm_rmse_pooled_rad']:.4f} -> "
        f"{throw_fit_aggs['real_put']['arm_rmse_pooled_rad']:.4f} rad "
        f"(-{pct_reduction(base_aggs['real_put']['arm_rmse_pooled_rad'], throw_fit_aggs['real_put']['arm_rmse_pooled_rad']):.1f}%), "
        f"No-Contact: {throw_fit_aggs['real_put']['arm_rmse_no_contact_ep_mean_rad']:.4f} rad, "
        f"EE Pos: {base_aggs['real_put']['ee_pos_rmse_pooled_mm']:.2f} -> "
        f"{throw_fit_aggs['real_put']['ee_pos_rmse_pooled_mm']:.2f} mm, "
        f"Lag: {throw_fit_aggs['real_put']['phase_lag_mean_ms']:+.1f} ms"
    )

    # Combine strictly cross-task zero-shot predictions across all 6 real episodes
    cross_task_zs_res: list[dict[str, Any]] = []
    put_fit_by_id = {r["episode_id"]: r for r in put_fit_eval_all}
    throw_fit_by_id = {r["episode_id"]: r for r in throw_fit_eval_all}
    for ep in real_eps:
        eid = ep["episode_id"]
        if ep["domain"] == "real_throw":
            cross_task_zs_res.append(put_fit_by_id[eid])  # predicted by theta_put
        else:
            cross_task_zs_res.append(throw_fit_by_id[eid])  # predicted by theta_throw

    cross_task_zs_aggs = split_aggs(cross_task_zs_res)
    param_invariance = compute_parameter_invariance(
        gate1_params,
        put_sysid_summary["fitted_parameters"],
        throw_sysid_summary["fitted_parameters"],
    )

    # ------------------------------------------------------------------
    # Step 3: Strict 6-Fold Leave-One-Episode-Out (LOEO) Cross-Validation
    # ------------------------------------------------------------------
    print("\n=== Step 3: Evaluating Strict 6-Fold Leave-One-Episode-Out (LOEO) Cross-Validation ===")
    loeo_folds: list[dict[str, Any]] = []
    loeo_oos_res: list[dict[str, Any]] = []

    for fold_idx, held_out_ep in enumerate(real_eps, start=1):
        train_5 = [ep for ep in real_eps if ep["episode_id"] != held_out_ep["episode_id"]]
        fold_sysid = sysid_results[f"loeo_fold_{fold_idx}_train5"]
        fold_cfg = vec_to_calibrated_config(params_dict_to_vec(fold_sysid["fitted_parameters"]))

        _, fold_eval_list = evaluate_config_on_episodes(fold_cfg, [held_out_ep])
        held_res = fold_eval_list[0]
        loeo_oos_res.append(held_res)

        base_ep_res = base_by_id[held_out_ep["episode_id"]]
        gate1_ep_res = gate1_by_id[held_out_ep["episode_id"]]
        arm_red_pct = pct_reduction(base_ep_res["arm_rmse_rad"], held_res["arm_rmse_rad"])
        pos_red_pct = pct_reduction(base_ep_res["ee_pos_rmse_mm"], held_res["ee_pos_rmse_mm"])
        rot_red_pct = pct_reduction(base_ep_res["ee_rot_rmse_deg"], held_res["ee_rot_rmse_deg"])
        print(
            f"  LOEO Fold {fold_idx}/6 ({held_out_ep['short_label']:12s}): "
            f"Arm {base_ep_res['arm_rmse_rad']:.4f} -> {held_res['arm_rmse_rad']:.4f} rad (-{arm_red_pct:.1f}%), "
            f"No-Contact {held_res['arm_rmse_no_contact_rad']:.4f} rad, "
            f"EE Pos {base_ep_res['ee_pos_rmse_mm']:.1f} -> {held_res['ee_pos_rmse_mm']:.1f} mm (-{pos_red_pct:.1f}%), "
            f"Lag {base_ep_res['phase_lag_steps']:+d} -> {held_res['phase_lag_steps']:+d}"
        )

        loeo_folds.append(
            {
                "fold_index": fold_idx,
                "held_out_episode_id": held_out_ep["episode_id"],
                "held_out_short_label": held_out_ep["short_label"],
                "held_out_domain": held_out_ep["domain"],
                "train_episode_ids": [ep["episode_id"] for ep in train_5],
                "sysid_summary": fold_sysid,
                "held_out_metrics": strip_trajectories(held_res),
                "baseline_metrics_summary": {
                    "arm_rmse_rad": base_ep_res["arm_rmse_rad"],
                    "arm_rmse_no_contact_rad": base_ep_res["arm_rmse_no_contact_rad"],
                    "ee_pos_rmse_mm": base_ep_res["ee_pos_rmse_mm"],
                    "ee_rot_rmse_deg": base_ep_res["ee_rot_rmse_deg"],
                    "phase_lag_ms": base_ep_res["phase_lag_ms"],
                },
                "gate1_metrics_summary": {
                    "arm_rmse_rad": gate1_ep_res["arm_rmse_rad"],
                    "arm_rmse_no_contact_rad": gate1_ep_res["arm_rmse_no_contact_rad"],
                    "ee_pos_rmse_mm": gate1_ep_res["ee_pos_rmse_mm"],
                    "ee_rot_rmse_deg": gate1_ep_res["ee_rot_rmse_deg"],
                    "phase_lag_ms": gate1_ep_res["phase_lag_ms"],
                },
                "vs_baseline_reduction_pct": {
                    "arm_rmse_pct": arm_red_pct,
                    "ee_pos_rmse_pct": pos_red_pct,
                    "ee_rot_rmse_pct": rot_red_pct,
                },
            }
        )

    loeo_aggs = split_aggs(loeo_oos_res)

    # Parameter stability across 6 LOEO folds
    param_stability: dict[str, Any] = {}
    for name in SYSID_PARAM_NAMES:
        vals = np.array(
            [f["sysid_summary"]["fitted_parameters"][name] for f in loeo_folds],
            dtype=np.float64,
        )
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1))
        param_stability[name] = {
            "gate1_train4": gate1_params[name],
            "loeo_mean": mean_v,
            "loeo_std": std_v,
            "loeo_cv_pct": float(std_v / abs(mean_v) * 100.0) if abs(mean_v) > 1e-12 else 0.0,
            "loeo_min": float(np.min(vals)),
            "loeo_max": float(np.max(vals)),
            "fold_values": [float(v) for v in vals],
        }

    # ------------------------------------------------------------------
    # Step 4: Velocity-Regime & Per-Joint Breakdown
    # ------------------------------------------------------------------
    print("\n=== Step 4: Computing Velocity-Regime & Per-Joint Breakdown ===")
    condition_traj_map = {
        "baseline": base_res_all,
        "gate1_frozen": gate1_res_all,
        "cross_task_zero_shot": cross_task_zs_res,
        "loeo_out_of_sample": loeo_oos_res,
    }
    velocity_regime_audit: dict[str, Any] = {}
    for scope_name, dom_filter in (
        ("real_all", None),
        ("real_put", "real_put"),
        ("real_throw", "real_throw"),
    ):
        velocity_regime_audit[scope_name] = {}
        for cond_name, res_list in condition_traj_map.items():
            subset = (
                res_list
                if dom_filter is None
                else [r for r in res_list if r["domain"] == dom_filter]
            )
            velocity_regime_audit[scope_name][cond_name] = {
                "all_steps": compute_velocity_regime_metrics(
                    subset, episodes_by_id, no_contact_only=False
                ),
                "no_contact_free_space": compute_velocity_regime_metrics(
                    subset, episodes_by_id, no_contact_only=True
                ),
            }

    # Add velocity-regime reduction percentages (Cross-Task Zero-Shot & LOEO vs Baseline)
    velocity_regime_reductions: dict[str, Any] = {}
    for scope_name in ("real_all", "real_put", "real_throw"):
        velocity_regime_reductions[scope_name] = {}
        for mode in ("all_steps", "no_contact_free_space"):
            base_bins = velocity_regime_audit[scope_name]["baseline"][mode]["bins"]
            mode_red: dict[str, Any] = {}
            for cond_name in ("gate1_frozen", "cross_task_zero_shot", "loeo_out_of_sample"):
                cand_bins = velocity_regime_audit[scope_name][cond_name][mode]["bins"]
                mode_red[cond_name] = {
                    bname: pct_reduction(
                        base_bins[bname]["arm_rmse_rad"],
                        cand_bins[bname]["arm_rmse_rad"],
                    )
                    for bname, _, _ in VELOCITY_BINS
                }
            velocity_regime_reductions[scope_name][mode] = mode_red

    # Per-joint-type summary table across all 4 conditions
    per_joint_comparison: dict[str, Any] = {}
    for scope_name in ("real_all", "real_put", "real_throw"):
        per_joint_comparison[scope_name] = {}
        for jt in JOINT_TYPES:
            b_rad = base_aggs[scope_name]["per_joint_type_rmse_rad"][jt]
            g_rad = gate1_aggs[scope_name]["per_joint_type_rmse_rad"][jt]
            ct_rad = cross_task_zs_aggs[scope_name]["per_joint_type_rmse_rad"][jt]
            lo_rad = loeo_aggs[scope_name]["per_joint_type_rmse_rad"][jt]
            per_joint_comparison[scope_name][jt] = {
                "baseline_rad": b_rad,
                "baseline_deg": float(math.degrees(b_rad)),
                "gate1_frozen_rad": g_rad,
                "gate1_frozen_deg": float(math.degrees(g_rad)),
                "cross_task_zero_shot_rad": ct_rad,
                "cross_task_zero_shot_deg": float(math.degrees(ct_rad)),
                "cross_task_vs_baseline_red_pct": pct_reduction(b_rad, ct_rad),
                "loeo_out_of_sample_rad": lo_rad,
                "loeo_out_of_sample_deg": float(math.degrees(lo_rad)),
                "loeo_vs_baseline_red_pct": pct_reduction(b_rad, lo_rad),
            }

    # ------------------------------------------------------------------
    # Assemble and save final JSON payload
    # ------------------------------------------------------------------
    total_runtime_s = time.perf_counter() - t_total
    payload: dict[str, Any] = {
        "metadata": {
            "script": "scripts/validate_unseen_real_episodes.py",
            "audit_mode": "cross_task_and_loeo_generalization_audit",
            "unseen_preview_access": preview_probe,
            "fallback_rationale": (
                "macOS sandbox blocks reading parent `.gemini/scratch/bottles_preview` "
                "(PermissionError: Operation not permitted). Per audit specification, "
                "no sandbox bypass was attempted; instead, executed a strict bidirectional "
                "Cross-Task Zero-Shot SysID audit (put->throw and throw->put), 6-Fold "
                "Leave-One-Episode-Out CV, and Velocity-Regime / Per-Joint generalization "
                "audit across all 6 real episodes in `data/episodes/` (4,846 transitions)."
            ),
            "causal_alignment": "sim_states[t+1] vs real_states[t+1] for action[t], t=0..T-2",
            "scene_intact_during_replay": True,
            "gripper_full_open_mm": GRIPPER_FULL_OPEN_MM,
            "sysid_protocol": {
                "control_hz": 30.0,
                "physics_dt": 1.0 / 600.0,
                "control_decimation": 20,
                "param_names": SYSID_PARAM_NAMES,
                "bounds": {n: list(b) for n, b in zip(SYSID_PARAM_NAMES, SYSID_BOUNDS)},
                "opt_max_steps_per_train_ep": SYSID_OPT_MAX_STEPS,
                "powell_maxfev": SYSID_POWELL_MAXFEV,
                "zero_refitting_on_test": True,
            },
            "total_runtime_s": total_runtime_s,
        },
        "dataset_kinematics_summary": kinematics,
        "reference_conditions": {
            "baseline": {
                "config": base_cfg_dict,
                "splits": base_aggs,
                "episodes": [strip_trajectories(r) for r in base_res_all],
            },
            "gate1_frozen": {
                "config": gate1_cfg_dict,
                "fitted_parameters": gate1_params,
                "splits": gate1_aggs,
                "episodes": [strip_trajectories(r) for r in gate1_res_all],
                "vs_baseline_reductions": {
                    k: compute_comparison_deltas(base_aggs[k], gate1_aggs[k])
                    for k in ("real_put", "real_throw", "real_all")
                },
            },
        },
        "cross_task_generalization": {
            "put_to_throw": {
                "description": (
                    "Fit 7D theta ONLY on 4 `real_put` episodes (1,848 transitions), "
                    "test ZERO-SHOT on 2 unseen `real_throw` episodes (2,998 transitions)."
                ),
                "fit_domain": "real_put",
                "test_domain": "real_throw",
                "config": put_cfg_dict,
                "sysid_summary": put_sysid_summary,
                "in_domain_train_metrics": put_fit_aggs["real_put"],
                "zero_shot_test_metrics": put_fit_aggs["real_throw"],
                "zero_shot_test_episodes": [
                    strip_trajectories(r)
                    for r in put_fit_eval_all
                    if r["domain"] == "real_throw"
                ],
                "zero_shot_vs_baseline": compute_comparison_deltas(
                    base_aggs["real_throw"], put_fit_aggs["real_throw"]
                ),
                "zero_shot_vs_in_domain_oracle": compute_generalization_gap(
                    put_fit_aggs["real_throw"], throw_fit_aggs["real_throw"]
                ),
            },
            "throw_to_put": {
                "description": (
                    "Fit 7D theta ONLY on 2 `real_throw` episodes (2,998 transitions), "
                    "test ZERO-SHOT on 4 unseen `real_put` episodes (1,848 transitions)."
                ),
                "fit_domain": "real_throw",
                "test_domain": "real_put",
                "config": throw_cfg_dict,
                "sysid_summary": throw_sysid_summary,
                "in_domain_train_metrics": throw_fit_aggs["real_throw"],
                "zero_shot_test_metrics": throw_fit_aggs["real_put"],
                "zero_shot_test_episodes": [
                    strip_trajectories(r)
                    for r in throw_fit_eval_all
                    if r["domain"] == "real_put"
                ],
                "zero_shot_vs_baseline": compute_comparison_deltas(
                    base_aggs["real_put"], throw_fit_aggs["real_put"]
                ),
                "zero_shot_vs_in_domain_oracle": compute_generalization_gap(
                    throw_fit_aggs["real_put"], put_fit_aggs["real_put"]
                ),
            },
            "pooled_cross_task_zero_shot": {
                "description": (
                    "All 6 real episodes (4,846 transitions) evaluated strictly cross-task "
                    "zero-shot (theta_put on real_throw, theta_throw on real_put)."
                ),
                "splits": cross_task_zs_aggs,
                "vs_baseline": compute_comparison_deltas(
                    base_aggs["real_all"], cross_task_zs_aggs["real_all"]
                ),
                "vs_gate1_frozen_gap": compute_generalization_gap(
                    cross_task_zs_aggs["real_all"], gate1_aggs["real_all"]
                ),
            },
            "parameter_invariance_comparison": param_invariance,
        },
        "leave_one_episode_out_cv": {
            "description": (
                "6-fold Leave-One-Episode-Out CV: each real episode is predicted zero-shot "
                "using a 7D theta fit strictly on the other 5 real episodes."
            ),
            "folds": loeo_folds,
            "pooled_out_of_sample": loeo_aggs,
            "vs_baseline": {
                k: compute_comparison_deltas(base_aggs[k], loeo_aggs[k])
                for k in ("real_put", "real_throw", "real_all")
            },
            "vs_gate1_frozen_gap": compute_generalization_gap(
                loeo_aggs["real_all"], gate1_aggs["real_all"]
            ),
            "parameter_stability_across_6_folds": param_stability,
        },
        "per_joint_generalization": per_joint_comparison,
        "velocity_regime_audit": {
            "metrics": velocity_regime_audit,
            "vs_baseline_reduction_pct": velocity_regime_reductions,
        },
    }

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Print crisp final summary to stdout
    # ------------------------------------------------------------------
    print(f"\n=== AUDIT COMPLETE ({total_runtime_s:.1f}s) -> Saved {OUT_JSON_PATH} ===")
    print("\nSummary (Pooled Arm RMSE rad / deg | No-Contact rad | EE Pos mm | EE Rot deg | Lag ms):")
    rows = [
        ("Baseline (real_throw, 2ep/2998)", base_aggs["real_throw"]),
        ("Cross-Task put->throw ZERO-SHOT", put_fit_aggs["real_throw"]),
        ("Oracle throw->throw (in-domain)", throw_fit_aggs["real_throw"]),
        ("Baseline (real_put, 4ep/1848)", base_aggs["real_put"]),
        ("Cross-Task throw->put ZERO-SHOT", throw_fit_aggs["real_put"]),
        ("Oracle put->put (in-domain)", put_fit_aggs["real_put"]),
        ("Baseline (all 6 real, 4846)", base_aggs["real_all"]),
        ("Cross-Task Pooled ZERO-SHOT (6ep)", cross_task_zs_aggs["real_all"]),
        ("LOEO 6-Fold Out-of-Sample (6ep)", loeo_aggs["real_all"]),
        ("Gate-1 Frozen theta* (6ep)", gate1_aggs["real_all"]),
    ]
    for label, agg in rows:
        print(
            f"  {label:35s} | {agg['arm_rmse_pooled_rad']:.4f} ({agg['arm_rmse_pooled_deg']:.2f}°) "
            f"| noc={agg['arm_rmse_no_contact_ep_mean_rad']:.4f} "
            f"| {agg['ee_pos_rmse_pooled_mm']:5.2f} mm "
            f"| {agg['ee_rot_rmse_pooled_deg']:4.2f}° "
            f"| {agg['phase_lag_mean_ms']:+5.1f} ms"
        )


if __name__ == "__main__":
    main()
