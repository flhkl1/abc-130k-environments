#!/usr/bin/env python3
"""One-command 5-task verification suite for the ABC-130K bimanual YAM environments.

Verifies every task in `env.registry.TASK_NAMES` end-to-end:
  1. XML compilation, exact 30.00 Hz control rate (`dt=1/600, dec=20`), and
     Gate-1 calibrated theta* (`arm_kp`, `arm_kv`, `arm_gravcomp`).
  2. Gymnasium API compliance via `gymnasium.utils.env_checker.check_env`.
  3. Determinism & reset isolation (`seed=42`, 20 identical random actions ->
     exact `max_diff == 0.0` across obs, `qpos`, and reward).
  4. Resting physics stability (`2.0 s` = 60 steps hold at home -> zero NaN/Inf
     and max free-joint object CoM drift `< 10.0 mm`).
  5. Floor sanity checks (5 eps x 50 steps each for zero-action hold and
     uniform-random actions -> `0.0%` accidental success and zero NaNs).
  6. Geometric predicate unit tests (`env.run_predicate_self_test()` -> 100%).
  7. 20-seed Bucket 1 + Bucket 2 DR stability (`randomize=True`, 20 seeds x 40
     steps -> `0/20` NaN/Inf blowups, validating `mj_setConst` across all tasks).
  8. CPU stepping throughput (300 steps -> `steps/s` and real-time factor `x RT`).
  9. Crisp stdout Markdown/ASCII table + JSON/Markdown reports + 5-task scene
     overview PNG via `scripts/visualize_env.py`.

Exits with code 0 iff all tested tasks pass all checks.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

# Ensure repository root is importable regardless of current working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Exact Gate-1 calibrated theta* constants (from results/validation_metrics.json)
EXPECTED_PHYSICS_DT: float = 1.0 / 600.0
EXPECTED_CONTROL_DECIMATION: int = 20
EXPECTED_CONTROL_HZ: float = 30.0
EXPECTED_ARM_KP: tuple[float, ...] = (
    44.38402236979905,
    44.38402236979905,
    44.38402236979905,
    8.219888244428635,
    8.219888244428635,
    8.219888244428635,
)
EXPECTED_ARM_KV: tuple[float, ...] = (
    2.8341968478435255,
    2.8341968478435255,
    2.8341968478435255,
    1.1682389374247015,
    1.1682389374247015,
    1.1682389374247015,
)
EXPECTED_ARM_GRAVCOMP: float = 0.9443376493945956

HOLD_DRIFT_LIMIT_MM: float = 10.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_base_env(env: Any) -> Any:
    return getattr(env, "unwrapped", env)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _is_obs_finite(obs: Any) -> bool:
    if isinstance(obs, dict):
        return all(_is_obs_finite(v) for v in obs.values())
    if isinstance(obs, (list, tuple)):
        return all(_is_obs_finite(v) for v in obs)
    arr = np.asarray(obs)
    if np.issubdtype(arr.dtype, np.number):
        return bool(np.all(np.isfinite(arr)))
    return True


def _max_obs_abs_diff(obs_a: Any, obs_b: Any) -> float:
    if isinstance(obs_a, dict) and isinstance(obs_b, dict):
        if set(obs_a.keys()) != set(obs_b.keys()):
            return float("inf")
        return max((_max_obs_abs_diff(obs_a[k], obs_b[k]) for k in obs_a), default=0.0)
    a = np.asarray(obs_a, dtype=np.float64)
    b = np.asarray(obs_b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("inf")
    return float(np.max(np.abs(a - b)))


def _is_state_finite(env: Any, obs: Any, reward: float) -> bool:
    base = _get_base_env(env)
    return (
        bool(np.all(np.isfinite(base.data.qpos)))
        and bool(np.all(np.isfinite(base.data.qvel)))
        and bool(np.isfinite(reward))
        and _is_obs_finite(obs)
    )


def _free_joint_bodies(model: mujoco.MjModel) -> list[tuple[int, str]]:
    bodies: list[tuple[int, str]] = []
    seen: set[int] = set()
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            bid = int(model.jnt_bodyid[j])
            if bid not in seen:
                seen.add(bid)
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                bodies.append((bid, name))
    return bodies


def _collect_arm_body_ids(model: mujoco.MjModel) -> list[int]:
    roots = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        for n in ("left_arm", "right_arm")
    }
    roots.discard(-1)
    members: set[int] = set(roots)
    for bid in range(model.nbody):
        cur = bid
        while cur > 0:
            if cur in roots:
                members.add(bid)
                break
            cur = int(model.body_parentid[cur])
    return sorted(members)


# ---------------------------------------------------------------------------
# Individual Verification Checks
# ---------------------------------------------------------------------------


def _check_physics_and_calibration(env: Any) -> dict[str, Any]:
    base = _get_base_env(env)
    model: mujoco.MjModel = base.model
    cfg = getattr(base, "config", None)

    issues: list[str] = []
    if cfg is None:
        return {"passed": False, "issues": ["env.config missing"]}

    dt = float(cfg.physics_dt)
    dec = int(cfg.control_decimation)
    hz = float(cfg.control_hz)
    model_dt = float(model.opt.timestep)

    if not np.isclose(dt, EXPECTED_PHYSICS_DT, rtol=0.0, atol=1e-9):
        issues.append(f"physics_dt={dt:.9f} != {EXPECTED_PHYSICS_DT:.9f}")
    if dec != EXPECTED_CONTROL_DECIMATION:
        issues.append(f"control_decimation={dec} != {EXPECTED_CONTROL_DECIMATION}")
    if not np.isclose(hz, EXPECTED_CONTROL_HZ, rtol=0.0, atol=1e-6):
        issues.append(f"control_hz={hz:.6f} != {EXPECTED_CONTROL_HZ:.6f}")
    if not np.isclose(model_dt, EXPECTED_PHYSICS_DT, rtol=0.0, atol=1e-9):
        issues.append(f"model.opt.timestep={model_dt:.9f} != {EXPECTED_PHYSICS_DT:.9f}")

    # Verify config arm_kp / arm_kv / arm_gravcomp
    if cfg.arm_kp is None or not np.allclose(cfg.arm_kp, EXPECTED_ARM_KP, rtol=1e-4, atol=1e-4):
        issues.append(f"config.arm_kp mismatch: {cfg.arm_kp}")
    if cfg.arm_kv is None or not np.allclose(cfg.arm_kv, EXPECTED_ARM_KV, rtol=1e-4, atol=1e-4):
        issues.append(f"config.arm_kv mismatch: {cfg.arm_kv}")
    if not np.isclose(float(cfg.arm_gravcomp), EXPECTED_ARM_GRAVCOMP, rtol=1e-4, atol=1e-4):
        issues.append(f"config.arm_gravcomp={cfg.arm_gravcomp} != {EXPECTED_ARM_GRAVCOMP}")

    # Verify compiled MuJoCo actuator gains/bias & arm body_gravcomp
    for side in ("left", "right"):
        for j in range(6):
            act_name = f"{side}_joint{j + 1}"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            if aid < 0:
                issues.append(f"missing actuator {act_name}")
                continue
            kp_compiled = float(model.actuator_gainprm[aid, 0])
            kv_compiled = float(-model.actuator_biasprm[aid, 2])
            if not np.isclose(kp_compiled, EXPECTED_ARM_KP[j], rtol=1e-4, atol=1e-4):
                issues.append(f"{act_name} compiled kp={kp_compiled:.4f} != {EXPECTED_ARM_KP[j]:.4f}")
            if not np.isclose(kv_compiled, EXPECTED_ARM_KV[j], rtol=1e-4, atol=1e-4):
                issues.append(f"{act_name} compiled kv={kv_compiled:.4f} != {EXPECTED_ARM_KV[j]:.4f}")

    arm_bids = _collect_arm_body_ids(model)
    max_arm_gc = float(np.max(model.body_gravcomp[arm_bids])) if arm_bids else 0.0
    if not np.isclose(max_arm_gc, EXPECTED_ARM_GRAVCOMP, rtol=1e-4, atol=1e-4):
        issues.append(f"compiled max arm gravcomp={max_arm_gc:.6f} != {EXPECTED_ARM_GRAVCOMP:.6f}")

    return {
        "passed": len(issues) == 0,
        "physics_dt": dt,
        "control_decimation": dec,
        "control_hz": hz,
        "compiled_max_arm_gravcomp": max_arm_gc,
        "issues": issues,
    }


def _check_gymnasium_api(env: Any) -> dict[str, Any]:
    caught_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            check_env(env, skip_render_check=True)
            caught_warnings = [f"{w.category.__name__}: {w.message}" for w in wlist]
        return {
            "passed": True,
            "num_warnings": len(caught_warnings),
            "warnings": caught_warnings[:10],
            "error": None,
        }
    except Exception as exc:
        return {
            "passed": False,
            "num_warnings": len(caught_warnings),
            "warnings": caught_warnings[:10],
            "error": f"{type(exc).__name__}: {exc}",
        }


def _check_determinism(env: Any, seed: int = 42, n_steps: int = 20) -> dict[str, Any]:
    base = _get_base_env(env)
    low = np.asarray(env.action_space.low, dtype=np.float64)
    high = np.asarray(env.action_space.high, dtype=np.float64)
    action_rng = np.random.default_rng(12345)
    actions = [
        action_rng.uniform(low, high).astype(env.action_space.dtype)
        for _ in range(n_steps)
    ]

    def _run_trace() -> tuple[list[Any], list[np.ndarray], list[float]]:
        obs_list: list[Any] = []
        qpos_list: list[np.ndarray] = []
        rew_list: list[float] = []
        obs, _ = env.reset(seed=seed)
        obs_list.append(obs)
        qpos_list.append(base.data.qpos.copy())
        for act in actions:
            obs, rew, _, _, _ = env.step(act)
            obs_list.append(obs)
            qpos_list.append(base.data.qpos.copy())
            rew_list.append(float(rew))
        return obs_list, qpos_list, rew_list

    obs_a, qpos_a, rew_a = _run_trace()
    obs_b, qpos_b, rew_b = _run_trace()

    max_obs_diff = max(_max_obs_abs_diff(oa, ob) for oa, ob in zip(obs_a, obs_b))
    max_qpos_diff = max(float(np.max(np.abs(qa - qb))) for qa, qb in zip(qpos_a, qpos_b))
    max_rew_diff = max(abs(ra - rb) for ra, rb in zip(rew_a, rew_b))
    max_diff = max(max_obs_diff, max_qpos_diff, max_rew_diff)

    return {
        "passed": bool(max_diff == 0.0),
        "seed": seed,
        "steps": n_steps,
        "max_diff": float(max_diff),
        "max_obs_diff": float(max_obs_diff),
        "max_qpos_diff": float(max_qpos_diff),
        "max_reward_diff": float(max_rew_diff),
    }


def _check_resting_stability(env: Any, hold_seconds: float = 2.0) -> dict[str, Any]:
    base = _get_base_env(env)
    cfg = getattr(base, "config", None)
    ctrl_hz = float(getattr(cfg, "control_hz", EXPECTED_CONTROL_HZ)) if cfg is not None else EXPECTED_CONTROL_HZ
    n_steps = max(int(round(hold_seconds * ctrl_hz)), 1)

    obs, _ = env.reset(seed=0)
    hold_action = base.get_arm_state().copy().astype(env.action_space.dtype)
    hold_action = np.clip(hold_action, env.action_space.low, env.action_space.high)

    free_bodies = _free_joint_bodies(base.model)
    init_coms: dict[str, np.ndarray] = {
        name: base.data.xipos[bid].copy() for bid, name in free_bodies
    }
    max_drift_per_body_mm: dict[str, float] = {name: 0.0 for _, name in free_bodies}

    any_nonfinite = not _is_state_finite(env, obs, 0.0)
    for _ in range(n_steps):
        obs, rew, _, _, _ = env.step(hold_action)
        if not _is_state_finite(env, obs, float(rew)):
            any_nonfinite = True
            break
        for bid, name in free_bodies:
            drift_mm = float(np.linalg.norm(base.data.xipos[bid] - init_coms[name])) * 1000.0
            if drift_mm > max_drift_per_body_mm[name]:
                max_drift_per_body_mm[name] = drift_mm

    if max_drift_per_body_mm:
        worst_body = max(max_drift_per_body_mm, key=max_drift_per_body_mm.get)  # type: ignore[arg-type]
        max_drift_mm = float(max_drift_per_body_mm[worst_body])
    else:
        worst_body = None
        max_drift_mm = 0.0

    passed = (not any_nonfinite) and (max_drift_mm < HOLD_DRIFT_LIMIT_MM)
    return {
        "passed": passed,
        "hold_seconds": float(hold_seconds),
        "steps": n_steps,
        "num_free_bodies": len(free_bodies),
        "any_nonfinite": any_nonfinite,
        "max_drift_mm": max_drift_mm,
        "worst_body": worst_body,
        "limit_mm": HOLD_DRIFT_LIMIT_MM,
        "per_body_max_drift_mm": {k: round(v, 4) for k, v in max_drift_per_body_mm.items()},
    }


def _check_floor_sanity(env: Any, n_episodes: int = 5, steps_per_ep: int = 50) -> dict[str, Any]:
    base = _get_base_env(env)
    low = np.asarray(env.action_space.low, dtype=np.float64)
    high = np.asarray(env.action_space.high, dtype=np.float64)
    zero_action = np.clip(np.zeros_like(low), low, high).astype(env.action_space.dtype)

    def _run_policy(mode: str, base_seed: int) -> dict[str, Any]:
        successes = 0
        nan_episodes = 0
        max_progress = 0.0
        rng = np.random.default_rng(base_seed)

        for ep in range(n_episodes):
            obs, _ = env.reset(seed=base_seed + ep)
            ep_succ = False
            ep_nan = not _is_state_finite(env, obs, 0.0)
            for _ in range(steps_per_ep):
                if mode == "zero":
                    act = zero_action
                else:
                    act = rng.uniform(low, high).astype(env.action_space.dtype)
                obs, rew, _, _, _ = env.step(act)
                if not _is_state_finite(env, obs, float(rew)):
                    ep_nan = True
                    break
                ev = base.evaluate_task()
                prog = float(ev.get("progress", 0.0))
                if prog > max_progress:
                    max_progress = prog
                if bool(ev.get("success", False)):
                    ep_succ = True
            if ep_succ:
                successes += 1
            if ep_nan:
                nan_episodes += 1

        return {
            "episodes": n_episodes,
            "steps_per_episode": steps_per_ep,
            "success_count": successes,
            "success_rate": float(successes) / float(max(n_episodes, 1)),
            "nan_episodes": nan_episodes,
            "max_progress": float(max_progress),
        }

    zero_res = _run_policy("zero", base_seed=100)
    rand_res = _run_policy("random", base_seed=200)
    passed = (
        zero_res["success_count"] == 0
        and zero_res["nan_episodes"] == 0
        and rand_res["success_count"] == 0
        and rand_res["nan_episodes"] == 0
    )
    return {
        "passed": passed,
        "zero_hold": zero_res,
        "uniform_random": rand_res,
    }


def _check_predicate_self_tests(env: Any) -> dict[str, Any]:
    base = _get_base_env(env)
    if not hasattr(base, "run_predicate_self_test"):
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": 0,
            "failed_tests": ["missing run_predicate_self_test()"],
            "results": {},
        }

    res = base.run_predicate_self_test()
    if not isinstance(res, dict) or len(res) == 0:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": 0,
            "failed_tests": ["empty or invalid self-test result"],
            "results": {},
        }

    bool_res = {str(k): bool(v) for k, v in res.items()}
    failed = [k for k, v in bool_res.items() if not v]
    num_passed = sum(1 for v in bool_res.values() if v)
    return {
        "passed": len(failed) == 0,
        "num_passed": num_passed,
        "num_total": len(bool_res),
        "failed_tests": failed,
        "results": bool_res,
    }


def _check_dr_stability(
    make_env: Any,
    task_name: str,
    n_seeds: int = 20,
    steps_per_seed: int = 40,
    auto_download_assets: bool = True,
) -> dict[str, Any]:
    dr_env = make_env(
        task_name,
        randomize=True,
        reward_mode="dense",
        calibrated=True,
        auto_download_assets=auto_download_assets,
    )
    blowup_seeds: list[int] = []
    try:
        low = np.asarray(dr_env.action_space.low, dtype=np.float64)
        high = np.asarray(dr_env.action_space.high, dtype=np.float64)
        for seed in range(n_seeds):
            obs, _ = dr_env.reset(seed=seed)
            if not _is_state_finite(dr_env, obs, 0.0):
                blowup_seeds.append(seed)
                continue
            rng = np.random.default_rng(1000 + seed)
            failed = False
            for _ in range(steps_per_seed):
                act = rng.uniform(low, high).astype(dr_env.action_space.dtype)
                obs, rew, _, _, _ = dr_env.step(act)
                if not _is_state_finite(dr_env, obs, float(rew)):
                    failed = True
                    break
            if failed:
                blowup_seeds.append(seed)
    finally:
        dr_env.close()

    return {
        "passed": len(blowup_seeds) == 0,
        "n_seeds": n_seeds,
        "steps_per_seed": steps_per_seed,
        "blowups": len(blowup_seeds),
        "blowup_seeds": blowup_seeds,
    }


def _benchmark_throughput(env: Any, n_steps: int = 300) -> dict[str, Any]:
    base = _get_base_env(env)
    cfg = getattr(base, "config", None)
    ctrl_hz = float(getattr(cfg, "control_hz", EXPECTED_CONTROL_HZ)) if cfg is not None else EXPECTED_CONTROL_HZ

    env.reset(seed=0)
    home = np.clip(
        base.get_arm_state().copy(),
        env.action_space.low,
        env.action_space.high,
    ).astype(env.action_space.dtype)

    # Warmup
    for _ in range(10):
        env.step(home)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(home)
    elapsed = max(time.perf_counter() - t0, 1e-9)

    steps_per_sec = float(n_steps) / elapsed
    rt_factor = steps_per_sec / max(ctrl_hz, 1e-9)
    return {
        "steps": n_steps,
        "elapsed_sec": elapsed,
        "steps_per_sec": steps_per_sec,
        "realtime_factor": rt_factor,
    }


# ---------------------------------------------------------------------------
# Per-task Orchestrator & Report Formatting
# ---------------------------------------------------------------------------


def verify_single_task(
    task_name: str,
    make_env: Any,
    dr_seeds: int = 20,
    hold_seconds: float = 2.0,
    benchmark_steps: int = 300,
    auto_download_assets: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    report: dict[str, Any] = {
        "task_name": task_name,
        "passed": False,
        "error": None,
    }

    env: Any = None
    try:
        env = make_env(
            task_name,
            randomize=False,
            reward_mode="dense",
            calibrated=True,
            auto_download_assets=auto_download_assets,
        )
        # 1. Compile & calibrated theta* 30 Hz
        report["physics_calibration"] = _check_physics_and_calibration(env)

        # 2. Gymnasium check_env
        report["gym_check_env"] = _check_gymnasium_api(env)

        # 3. Determinism & reset isolation
        report["determinism"] = _check_determinism(env, seed=42, n_steps=20)

        # 4. Resting physics stability (hold at home)
        report["resting_stability"] = _check_resting_stability(env, hold_seconds=hold_seconds)

        # 5. Floor sanity checks (5 eps x 50 steps each: zero-hold & uniform-random)
        report["floor_sanity"] = _check_floor_sanity(env, n_episodes=5, steps_per_ep=50)

        # 6. Geometric predicate unit tests
        report["predicate_self_test"] = _check_predicate_self_tests(env)

        # 7. DR stability across N seeds (Bucket 1 + Bucket 2)
        report["dr_stability"] = _check_dr_stability(
            make_env,
            task_name=task_name,
            n_seeds=dr_seeds,
            steps_per_seed=40,
            auto_download_assets=auto_download_assets,
        )

        # 8. CPU stepping throughput
        report["throughput"] = _benchmark_throughput(env, n_steps=benchmark_steps)

        report["passed"] = all(
            bool(report[k]["passed"])
            for k in (
                "physics_calibration",
                "gym_check_env",
                "determinism",
                "resting_stability",
                "floor_sanity",
                "predicate_self_test",
                "dr_stability",
            )
        )
    except Exception as exc:
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        report["wall_time_sec"] = round(time.perf_counter() - t_start, 3)

    return report


def _build_summary_table(results: Sequence[dict[str, Any]], dr_seeds: int) -> str:
    headers = [
        "Task",
        "30Hz θ*",
        "check_env",
        "Determinism",
        "Hold Drift",
        "Floor (0%/0%)",
        "Predicates",
        f"DR ({dr_seeds} seeds)",
        "Throughput",
        "Status",
    ]
    rows: list[list[str]] = []

    for r in results:
        tname = str(r["task_name"])
        if r.get("error"):
            rows.append([tname, "ERR", "ERR", "ERR", "ERR", "ERR", "ERR", "ERR", "ERR", "FAIL"])
            continue

        pc = r["physics_calibration"]
        ce = r["gym_check_env"]
        det = r["determinism"]
        rs = r["resting_stability"]
        fl = r["floor_sanity"]
        pr = r["predicate_self_test"]
        dr = r["dr_stability"]
        tp = r["throughput"]

        s_pc = f"PASS ({pc['control_hz']:.2f}Hz)" if pc["passed"] else "FAIL"
        s_ce = "PASS" if ce["passed"] else "FAIL"
        s_det = f"PASS ({det['max_diff']:.1e})" if det["passed"] else f"FAIL ({det['max_diff']:.2e})"
        s_rs = (
            f"{'PASS' if rs['passed'] else 'FAIL'} ({rs['max_drift_mm']:.2f} mm)"
            if not rs["any_nonfinite"]
            else "FAIL (NaN)"
        )
        z_pct = 100.0 * fl["zero_hold"]["success_rate"]
        r_pct = 100.0 * fl["uniform_random"]["success_rate"]
        s_fl = f"{'PASS' if fl['passed'] else 'FAIL'} ({z_pct:.0f}%/{r_pct:.0f}%)"
        s_pr = f"{'PASS' if pr['passed'] else 'FAIL'} ({pr['num_passed']}/{pr['num_total']})"
        s_dr = f"{'PASS' if dr['passed'] else 'FAIL'} ({dr['blowups']}/{dr['n_seeds']} NaN)"
        s_tp = f"{tp['steps_per_sec']:.0f} st/s ({tp['realtime_factor']:.1f}x RT)"
        s_all = "PASS" if r["passed"] else "FAIL"

        rows.append([tname, s_pc, s_ce, s_det, s_rs, s_fl, s_pr, s_dr, s_tp, s_all])

    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)] if rows else [len(h) for h in headers]

    def _fmt(cols: Sequence[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cols, widths)) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    lines = [_fmt(headers), sep, *(_fmt(row) for row in rows)]
    return "\n".join(lines)


def _write_markdown_report(
    out_md: Path,
    payload: dict[str, Any],
    table_md: str,
    plot_path: Path | None,
) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    meta = payload["metadata"]
    overall = "PASS (ALL CHECKS PASSED)" if payload["all_passed"] else "FAIL (SEE FAILURES BELOW)"

    lines: list[str] = [
        "# ABC-130K 5-Task Environment Verification Report",
        "",
        f"- **Overall Result:** `{overall}`",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Environment:** Python `{meta['python']}` · MuJoCo `{meta['mujoco']}` · Gymnasium `{meta['gymnasium']}` · NumPy `{meta['numpy']}` ({meta['platform']})",
        f"- **Settings:** hold=`{meta['hold_seconds']}s`, DR seeds=`{meta['dr_seeds']}`, benchmark=`{meta['benchmark_steps']}` steps",
        "",
        "## Summary Table",
        "",
        table_md,
        "",
    ]

    if plot_path is not None and plot_path.exists():
        lines.extend(
            [
                "## Scene Overview Gallery",
                "",
                f"![All 5 ABC-130K Scenes]({plot_path.name})",
                "",
            ]
        )

    lines.append("## Detailed Predicate & Failure Diagnostics")
    lines.append("")
    for r in payload["tasks"]:
        tname = r["task_name"]
        status = "PASS" if r["passed"] else "FAIL"
        lines.append(f"### `{tname}` — {status}")
        if r.get("error"):
            lines.append(f"- **Error:** `{r['error']}`")
            lines.append("")
            continue

        pc = r["physics_calibration"]
        if pc["issues"]:
            lines.append(f"- **Physics/Calibration Issues:** {pc['issues']}")
        ce = r["gym_check_env"]
        if ce["error"]:
            lines.append(f"- **check_env Error:** `{ce['error']}`")
        rs = r["resting_stability"]
        lines.append(
            f"- **Resting Stability ({rs['hold_seconds']}s / {rs['steps']} steps):** "
            f"max drift = `{rs['max_drift_mm']:.3f} mm` (worst body: `{rs['worst_body']}`, limit `< {rs['limit_mm']} mm`)"
        )
        pr = r["predicate_self_test"]
        lines.append(
            f"- **Predicate Self-Tests ({pr['num_passed']}/{pr['num_total']}):** "
            + ", ".join(f"`{k}`={'PASS' if v else 'FAIL'}" for k, v in pr["results"].items())
        )
        dr = r["dr_stability"]
        lines.append(
            f"- **DR Stability:** `{dr['blowups']}/{dr['n_seeds']}` NaN/Inf blowups"
            + (f" (failed seeds: {dr['blowup_seeds']})" if dr["blowup_seeds"] else "")
        )
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-command 5-task verification suite for the ABC-130K MuJoCo environments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Subset of task names or aliases to verify (default: all 5 tasks in TASK_NAMES).",
    )
    parser.add_argument(
        "--dr-seeds",
        type=int,
        default=20,
        help="Number of Bucket 1 + Bucket 2 domain randomization seeds to test per task.",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=2.0,
        help="Duration (seconds) to hold home pose for resting physics stability check.",
    )
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=300,
        help="Number of steps for CPU stepping throughput benchmark.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating results/all5_scenes_overview.png.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/all5_verification.json"),
        help="Path to write JSON verification report.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("results/all5_verification.md"),
        help="Path to write Markdown verification report.",
    )
    parser.add_argument(
        "--out-plot",
        type=Path,
        default=Path("results/all5_scenes_overview.png"),
        help="Path to write 5-task scene overview gallery PNG.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic SHA-256 asset downloads if meshes are missing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from env.registry import TASK_NAMES, TASK_SPECS, make_env
    from scripts.visualize_env import render_all5_overview, resolve_task_name

    # Resolve requested tasks (supporting both space- and comma-separated args)
    if args.tasks is None:
        selected_tasks = list(TASK_NAMES)
    else:
        raw_items: list[str] = []
        for tok in args.tasks:
            raw_items.extend(p.strip() for p in tok.split(",") if p.strip())
        selected_tasks = [resolve_task_name(t, TASK_NAMES, TASK_SPECS) for t in raw_items]

    auto_download = not args.no_download
    print(f"[verify] Verifying {len(selected_tasks)} ABC-130K task(s) (hold={args.hold_seconds:.1f}s, DR seeds={args.dr_seeds})...")

    task_reports: list[dict[str, Any]] = []
    for idx, task_name in enumerate(selected_tasks, start=1):
        print(f"[verify] ({idx}/{len(selected_tasks)}) Running checks for '{task_name}' ...", flush=True)
        rep = verify_single_task(
            task_name=task_name,
            make_env=make_env,
            dr_seeds=args.dr_seeds,
            hold_seconds=args.hold_seconds,
            benchmark_steps=args.benchmark_steps,
            auto_download_assets=auto_download,
        )
        task_reports.append(rep)
        tag = "PASS" if rep["passed"] else "FAIL"
        print(f"[verify] ({idx}/{len(selected_tasks)}) '{task_name}' -> {tag} ({rep['wall_time_sec']:.2f}s)", flush=True)

    all_passed = all(bool(r["passed"]) for r in task_reports)
    table_md = _build_summary_table(task_reports, dr_seeds=args.dr_seeds)

    print()
    print(table_md)
    print()

    # Optional 5-task scene overview gallery
    saved_plot: Path | None = None
    if not args.no_plot:
        try:
            saved_plot = render_all5_overview(
                args.out_plot,
                randomize=False,
                seed=0,
                calibrated=True,
                auto_download_assets=auto_download,
            )
            print(f"[verify] Rendered 5-task scene overview gallery -> {saved_plot}")
        except Exception as exc:
            print(f"[verify] WARNING: failed to render overview plot: {type(exc).__name__}: {exc}")

    payload: dict[str, Any] = {
        "all_passed": all_passed,
        "num_passed": sum(1 for r in task_reports if r["passed"]),
        "num_total": len(task_reports),
        "metadata": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "mujoco": mujoco.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
            "dr_seeds": int(args.dr_seeds),
            "hold_seconds": float(args.hold_seconds),
            "benchmark_steps": int(args.benchmark_steps),
            "overview_plot": str(saved_plot) if saved_plot is not None else None,
        },
        "tasks": task_reports,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(_to_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    _write_markdown_report(args.out_md, payload, table_md, saved_plot)

    print(f"[verify] Wrote JSON report -> {args.out_json}")
    print(f"[verify] Wrote Markdown report -> {args.out_md}")
    print(f"[verify] Overall: {'PASS' if all_passed else 'FAIL'} ({payload['num_passed']}/{payload['num_total']} tasks passed)")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
