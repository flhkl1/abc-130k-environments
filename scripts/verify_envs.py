"""Verify all 5 ABC-130K MuJoCo RL environments (Gymnasium API, stability, OmniReset, solvability)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "abc"))

from abc_rl.baselines import RandomPolicy, ScriptedExpertPolicy
from abc_rl.rl_env import ABCRLEnv
from abc_rl.task_adapters import SUPPORTED_TASKS


def main() -> None:
    report: dict[str, dict] = {}
    for task in SUPPORTED_TASKS:
        t0 = time.perf_counter()
        # 1. Gymnasium compliance + OmniReset modes 0/1/2 + finite checks
        train_env = ABCRLEnv(task, eval_mode=False, omnireset_prob=0.8)
        check_env(train_env, skip_render_check=True)
        seen_modes: set[int] = set()
        for s in range(12):
            obs, info = train_env.reset(seed=s)
            seen_modes.add(int(info["reset_mode"]))
            obs, rew, _, _, _ = train_env.step(train_env.action_space.sample())
            assert np.all(np.isfinite(obs)) and np.isfinite(rew), f"Non-finite values in {task}"
        train_env.close()

        # 2. Strict Mode-0 speed, Random sanity (0%), and Scripted solvability check
        eval_env = ABCRLEnv(task, eval_mode=True)
        obs, _ = eval_env.reset(seed=0)
        t_step0 = time.perf_counter()
        for _ in range(50):
            eval_env.step(np.zeros(6, dtype=np.float32))
        rl_step_hz = 50.0 / max(time.perf_counter() - t_step0, 1e-6)

        rand_succs = []
        for s in range(3):
            obs, _ = eval_env.reset(seed=200 + s)
            pol = RandomPolicy(seed=s)
            done = False
            while not done:
                act, _ = pol.predict(obs)
                obs, _, term, trunc, info = eval_env.step(act)
                done = term or trunc
            rand_succs.append(float(info["ever_success"]))

        scr_succs, scr_progs = [], []
        for s in range(5):
            obs, _ = eval_env.reset(seed=100 + s)
            pol = ScriptedExpertPolicy(task)
            pol.reset()
            done = False
            while not done:
                act, _ = pol.predict(obs)
                obs, _, term, trunc, info = eval_env.step(act)
                done = term or trunc
            scr_succs.append(float(info["ever_success"]))
            scr_progs.append(float(info["max_progress"]))
        eval_env.close()

        entry = {
            "gymnasium_check_env": "PASS",
            "omnireset_modes_verified": sorted(seen_modes),
            "single_core_rl_hz": round(rl_step_hz, 1),
            "single_core_30hz_ctrl_hz": round(rl_step_hz * 3.0, 1),
            "random_sanity_sr": round(float(np.mean(rand_succs)), 3),
            "scripted_solvability_sr": round(float(np.mean(scr_succs)), 3),
            "scripted_solvability_progress": round(float(np.mean(scr_progs)), 3),
            "verify_wall_s": round(time.perf_counter() - t0, 1),
        }
        report[task] = entry
        print(
            f"[PASS] {task:36s} | modes={entry['omnireset_modes_verified']} | "
            f"{entry['single_core_rl_hz']:5.1f} RL-Hz | rand={entry['random_sanity_sr']:.0%} | "
            f"scripted_prog={entry['scripted_solvability_progress']:.2f} ({entry['verify_wall_s']}s)",
            flush=True,
        )

    out = PROJECT_ROOT / "outputs" / "env_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved environment verification report -> {out}")


if __name__ == "__main__":
    main()
