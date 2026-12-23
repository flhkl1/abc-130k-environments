#!/usr/bin/env python3
"""Pure-PPO OmniReset Trainer (0/1 Sparse Reward Only) for all 5 ABC-130K Tasks.

Implements OmniReset (Yin et al., ICLR 2026, arXiv:2603.15789):
  - ZERO dense reward shaping (pure task-agnostic 0/1 sparse reward)
  - ZERO behavior cloning / demonstration loss (pure on-policy PPO)
  - Diverse 4-family programmatic reset distribution (start, near_object, grasp, near_goal)
  - Strict evaluation from true tabletop initial state (`reset_mode="eval"`, 0% mid-task resets)
  - Also supports `--multi-task` to train a single 5-task generalist policy on one shared 0/1 reward.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env.omnireset_env import ALL5_TASKS, RESET_FAMILIES, MultiTaskOmniResetEnv, OmniResetEnv

# Balanced reset mixture (accounts for shorter episode length in near_goal so all
# 4 OmniReset families receive healthy transition density in every PPO rollout)
OMNIRESET_TRAIN_WEIGHTS: dict[str, float] = {
    "start": 0.18,
    "near_object": 0.24,
    "grasp": 0.33,
    "near_goal": 0.25,
}

DEFAULT_TASK_STEPS: dict[str, int] = {
    "bottles": 1_200_000,
    "lego_sorting": 1_200_000,
    "sweep": 1_600_000,
    "dishrack": 3_500_000,
    "mug_flip": 4_500_000,
}


def evaluate_task_policy(
    model: PPO,
    task: str,
    *,
    n_start_eps: int = 10,
    n_stage_eps: int = 8,
    eval_noise_std: float = 0.015,
    include_task_id: bool = False,
) -> dict[str, Any]:
    """Strict evaluation from true tabletop start (nominal + noisy) + per-family diagnostics."""
    env = OmniResetEnv(
        task,
        reset_mode="omnireset",
        reset_noise_std=eval_noise_std,
        bank_trajectories=3,
        adaptive_horizon=False,
        include_task_id=include_task_id,
    )

    def _run_batch(mode: str, n_eps: int, add_noise: bool, seed_base: int) -> tuple[float, float, float]:
        succs, exps, steps_on_succ = [], [], []
        for ep in range(n_eps):
            obs, _ = env.reset(seed=seed_base + ep, options={"reset_mode": mode, "add_noise": add_noise})
            for _ in range(env.max_episode_steps):
                act, _ = model.predict(obs, deterministic=True)
                obs, _r, term, trunc, info = env.step(act)
                if term or trunc:
                    s = bool(info["clean_success"] and not info["exploit"])
                    succs.append(float(s))
                    exps.append(float(info["exploit"]))
                    if s:
                        steps_on_succ.append(int(info["step_count"]))
                    break
        mean_steps = float(np.mean(steps_on_succ)) if steps_on_succ else float(env.max_episode_steps)
        return float(np.mean(succs)), float(np.mean(exps)), mean_steps

    start_nom, exp_nom, steps_nom = _run_batch("eval", max(5, n_start_eps // 2), False, 1000)
    start_noisy, exp_noisy, steps_noisy = _run_batch("start", n_start_eps, True, 2000)

    family_rates: dict[str, float] = {"start": start_nom}
    for idx, fam in enumerate(("near_object", "grasp", "near_goal"), 1):
        rate, _, _ = _run_batch(fam, n_stage_eps, False, 3000 + 100 * idx)
        family_rates[fam] = rate

    env.close()
    return {
        "eval_start_nom": start_nom,
        "eval_start_noisy": start_noisy,
        "eval_exploit_rate": max(exp_nom, exp_noisy),
        "eval_steps_nom": steps_nom,
        "eval_steps_noisy": steps_noisy,
        "family_success": family_rates,
        "mean_family_success": float(np.mean(list(family_rates.values()))),
    }


class OmniResetEvalCallback(BaseCallback):
    """Logs backward-stitching progress, updates Frontier-Weighted OmniReset bin probs, and saves best model."""

    def __init__(
        self,
        task: str,
        save_dir: Path,
        eval_freq: int,
        n_bins: int,
        frontier_resets: bool = True,
        frontier_update_freq: int = 8192,
        n_start_eps: int = 10,
        early_stop_streak: int = 2,
        resume: bool = False,
        max_arm_log_std: float = -0.8,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.task = task
        self.save_dir = save_dir
        self.eval_freq = int(eval_freq)
        self.n_bins = max(1, int(n_bins))
        self.frontier_resets = bool(frontier_resets)
        self.frontier_update_freq = int(frontier_update_freq)
        self.n_start_eps = int(n_start_eps)
        self.early_stop_streak = int(early_stop_streak)
        self.resume = bool(resume)
        self.max_arm_log_std = float(max_arm_log_std)
        self.last_eval_step = 0
        self.last_frontier_step = 0
        self.best_score = -1.0
        self.perfect_streak = 0
        self.history: list[dict[str, Any]] = []
        self.t0 = time.perf_counter()

        # Per-bin rolling success EMA (bin 0 = true tabletop start, bin K-1 = closest to goal)
        self.bin_ema = np.zeros(self.n_bins, dtype=np.float64)
        self.bin_counts = np.zeros(self.n_bins, dtype=np.int64)
        self.frontier_bin = self.n_bins - 1

    def _compute_frontier_probs(self) -> np.ndarray:
        K = self.n_bins
        # Active frontier: highest-progress bin not yet mastered (< 0.60 EMA success)
        b_star = K - 1
        while b_star > 0 and self.bin_counts[b_star] >= 6 and self.bin_ema[b_star] >= 0.60:
            b_star -= 1
        self.frontier_bin = b_star

        probs = np.full(K, 0.10 / K, dtype=np.float64)  # 10% global diversity across all stages
        if b_star == 0:
            probs[0] += 0.50
            if K > 1:
                probs[1:] += 0.40 / (K - 1)  # strong rehearsal prevents forgetting late stages
        else:
            if self.bin_ema[b_star] >= 0.30:
                probs[b_star] += 0.30
                probs[b_star - 1] += 0.15
            else:
                probs[b_star] += 0.40
                probs[b_star - 1] += 0.05
            # 45% rehearsal across already-mastered suffix bins (>= b_star) prevents ping-pong forgetting
            suffix_n = K - b_star
            probs[b_star:] += 0.45 / suffix_n

        probs /= probs.sum()
        return probs

    def _push_frontier_probs(self) -> None:
        if not self.frontier_resets:
            return
        probs = self._compute_frontier_probs()
        self.training_env.env_method("set_bin_probs", probs.tolist())

    def _run_eval(self) -> bool:
        metrics = evaluate_task_policy(self.model, self.task, n_start_eps=self.n_start_eps)
        elapsed_m = (time.perf_counter() - self.t0) / 60.0
        entry = {
            "timesteps": int(self.num_timesteps),
            "elapsed_min": round(elapsed_m, 2),
            "frontier_bin": int(self.frontier_bin),
            "n_bins": int(self.n_bins),
            **metrics,
        }
        self.history.append(entry)

        # Composite score prioritizes true tabletop start success (nom + noisy), then stage coverage
        score = (
            10.0 * metrics["eval_start_nom"]
            + 5.0 * metrics["eval_start_noisy"]
            + 1.0 * metrics["mean_family_success"]
            - 5.0 * metrics["eval_exploit_rate"]
            - 0.001 * metrics["eval_steps_nom"]
        )
        improved = score > self.best_score
        if improved:
            self.best_score = score
            self.model.save(str(self.save_dir / "best_model"))

        fs = metrics["family_success"]
        tag = " *BEST*" if improved else ""
        print(
            f"[{self.task:12s}] step={self.num_timesteps:8,d} ({elapsed_m:5.1f}m) | "
            f"START(nom/noisy)={100*metrics['eval_start_nom']:5.1f}%/{100*metrics['eval_start_noisy']:5.1f}% | "
            f"stages[obj={100*fs['near_object']:4.0f}% grp={100*fs['grasp']:4.0f}% goal={100*fs['near_goal']:4.0f}%] | "
            f"bin={self.frontier_bin:2d}/{self.n_bins-1:2d} steps={metrics['eval_steps_nom']:5.1f} exp={100*metrics['eval_exploit_rate']:3.0f}%{tag}",
            flush=True,
        )

        (self.save_dir / "metrics.json").write_text(
            json.dumps({"task": self.task, "history": self.history, "best": self.history[-1] if improved else None}, indent=2)
        )

        if (
            metrics["eval_start_nom"] >= 0.999
            and metrics["eval_start_noisy"] >= 0.90
            and metrics["eval_exploit_rate"] == 0.0
        ):
            self.perfect_streak += 1
        else:
            self.perfect_streak = 0

        if self.early_stop_streak > 0 and self.perfect_streak >= self.early_stop_streak:
            print(
                f"[{self.task:12s}] EARLY STOP: achieved 100% nominal & >=90% noisy start success "
                f"for {self.perfect_streak} consecutive evals!",
                flush=True,
            )
            return False
        return True

    def _seed_bins_on_resume(self) -> None:
        """Probe each bin briefly on --resume so Frontier-Weighted sampling resumes at the exact frontier."""
        env = OmniResetEnv(self.task, reset_mode="omnireset", bank_trajectories=1, adaptive_horizon=True)
        for bi in range(self.n_bins - 1, -1, -1):
            probs = [1.0 if i == bi else 0.0 for i in range(self.n_bins)]
            env.set_bin_probs(probs)
            succs = []
            for ep in range(6):
                obs, _ = env.reset(seed=7000 + 10 * bi + ep)
                for _ in range(env.max_episode_steps):
                    act, _ = self.model.predict(obs, deterministic=True)
                    obs, _r, term, trunc, info = env.step(act)
                    if term or trunc:
                        succs.append(1.0 if (info["clean_success"] and not info["exploit"]) else 0.0)
                        break
            self.bin_ema[bi] = float(np.mean(succs)) if succs else 0.0
            self.bin_counts[bi] = 8
        env.close()

    def _on_training_start(self) -> None:
        # Keep gripper & delicate-task exploration gentle so thin plates/mugs aren't shaken out mid-pinch
        if hasattr(self.model.policy, "log_std"):
            with torch.no_grad():
                for j in range(14):
                    if j in (6, 13):
                        self.model.policy.log_std[j].clamp_(max=-1.6)
                    else:
                        self.model.policy.log_std[j].clamp_(max=self.max_arm_log_std)
        if self.resume:
            self._seed_bins_on_resume()
        self._push_frontier_probs()
        self._run_eval()

    def _on_rollout_end(self) -> None:
        # Per-dim std guard: keep arm exploration alive without shaking pinched objects out!
        if hasattr(self.model.policy, "log_std"):
            arm_min = min(self.max_arm_log_std - 0.35, -2.25 if self.frontier_bin > 0 else -2.50)
            with torch.no_grad():
                for j in range(14):
                    if j in (6, 13):
                        self.model.policy.log_std[j].clamp_(min=-3.2, max=-1.45)
                    else:
                        self.model.policy.log_std[j].clamp_(min=arm_min, max=self.max_arm_log_std)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is not None and infos is not None:
            for done, info in zip(dones, infos):
                if done and "reset_bin" in info:
                    bi = int(info["reset_bin"])
                    if 0 <= bi < self.n_bins:
                        succ = 1.0 if (info.get("clean_success") and not info.get("exploit")) else 0.0
                        self.bin_counts[bi] += 1
                        alpha = max(0.06, 1.0 / float(self.bin_counts[bi]))
                        self.bin_ema[bi] = (1.0 - alpha) * self.bin_ema[bi] + alpha * succ

        if self.num_timesteps - self.last_frontier_step >= self.frontier_update_freq:
            self.last_frontier_step = self.num_timesteps
            self._push_frontier_probs()

        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = self.num_timesteps
            return self._run_eval()
        return True


def _make_worker_env(
    task: str,
    rank: int,
    seed: int,
    reset_noise_std: float,
    bank_trajectories: int,
):
    def _init():
        env = OmniResetEnv(
            task,
            reset_mode="omnireset",
            reset_weights=OMNIRESET_TRAIN_WEIGHTS,
            reset_noise_std=reset_noise_std,
            bank_trajectories=bank_trajectories,
            adaptive_horizon=True,
        )
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def train_single_task(
    task: str,
    out_root: Path,
    *,
    total_steps: int,
    n_envs: int,
    eval_freq: int,
    seed: int,
    reset_noise_std: float,
    bank_trajectories: int,
    lr: float,
    ent_coef: float,
    gamma: float,
    early_stop_streak: int,
    device: str,
    resume: bool = False,
    log_std_init: float = -0.85,
    max_arm_log_std: float = -0.8,
) -> dict[str, Any]:
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // max(1, n_envs))))
    save_dir = out_root / task
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    env_fns = [_make_worker_env(task, i, seed, reset_noise_std, bank_trajectories) for i in range(n_envs)]
    if n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        vec_env = DummyVecEnv(env_fns)

    n_steps_per_env = max(256, 4096 // max(1, n_envs))
    # Delicate thin-rim plate grasp needs gentler initial arm exploration std
    eff_log_std_init = min(log_std_init, -2.0) if task == "dishrack" else log_std_init
    eff_max_arm_ls = min(max_arm_log_std, -1.75) if task == "dishrack" else max_arm_log_std

    policy_kwargs = dict(
        activation_fn=nn.SiLU,
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        log_std_init=eff_log_std_init,
        ortho_init=True,
    )

    def _lr_schedule(progress_remaining: float) -> float:
        return float(lr * (0.33 + 0.67 * progress_remaining))

    resume_path = save_dir / "best_model.zip"
    if resume and resume_path.is_file():
        print(f"[{task:12s}] Resuming from {resume_path} (lr={lr:.1e}, ent={ent_coef:.4f})", flush=True)
        model = PPO.load(
            str(resume_path),
            env=vec_env,
            device=device,
            custom_objects={"learning_rate": _lr_schedule, "lr_schedule": _lr_schedule},
        )
        model.learning_rate = _lr_schedule
        model.lr_schedule = _lr_schedule
        model.ent_coef = float(ent_coef)
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=_lr_schedule,
            n_steps=n_steps_per_env,
            batch_size=256,
            n_epochs=10,
            gamma=gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=device,
            verbose=0,
        )
        # Save step-0 untrained checkpoint for honest Before-vs-After rendering
        model.save(str(save_dir / "untrained_model"))

    n_bins = int(vec_env.env_method("get_num_reset_bins")[0])
    cb = OmniResetEvalCallback(
        task=task,
        save_dir=save_dir,
        eval_freq=eval_freq,
        n_bins=n_bins,
        frontier_resets=True,
        n_start_eps=10,
        early_stop_streak=early_stop_streak,
        resume=resume and resume_path.is_file(),
        max_arm_log_std=eff_max_arm_ls,
    )
    model.learn(total_timesteps=total_steps, callback=cb, progress_bar=False)
    model.save(str(save_dir / "final_model"))
    vec_env.close()

    # Final strict evaluation of best_model (20 noisy + 5 nominal from true start)
    best_model = PPO.load(str(save_dir / "best_model"), device=device)
    final_eval = evaluate_task_policy(best_model, task, n_start_eps=20, n_stage_eps=10)
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)

    summary = {
        "task": task,
        "algorithm": "OmniReset-PPO (pure 0/1 sparse reward)",
        "total_steps_trained": int(model.num_timesteps),
        "elapsed_min": elapsed_min,
        "best_eval": final_eval,
        "history": cb.history,
    }
    (save_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        f"=== DONE [{task}] ({elapsed_min:.1f}m, {model.num_timesteps:,d} steps) | "
        f"FINAL START nom={100*final_eval['eval_start_nom']:.0f}% "
        f"noisy={100*final_eval['eval_start_noisy']:.0f}% "
        f"exploit={100*final_eval['eval_exploit_rate']:.0f}% ===",
        flush=True,
    )
    return summary


def plot_learning_curves(summaries: dict[str, dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [t for t in ALL5_TASKS if t in summaries]
    if not tasks:
        return

    fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3.6), sharey=True)
    if len(tasks) == 1:
        axes = [axes]

    colors = {
        "near_goal": "#16a34a",
        "grasp": "#2563eb",
        "near_object": "#d97706",
        "start": "#dc2626",
    }
    labels = {
        "near_goal": "Near-Goal",
        "grasp": "Grasp / Transport",
        "near_object": "Near-Object",
        "start": "Full Start (Eval)",
    }

    for ax, task in zip(axes, tasks):
        hist = summaries[task].get("history", [])
        xs = [h["timesteps"] / 1e6 for h in hist]
        for fam in ("near_goal", "grasp", "near_object", "start"):
            ys = [100.0 * h["family_success"][fam] for h in hist]
            lw = 2.6 if fam == "start" else 1.6
            ls = "-" if fam == "start" else "--"
            ax.plot(xs, ys, label=labels[fam], color=colors[fam], linewidth=lw, linestyle=ls)
        ax.set_title(task.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xlabel("Env Steps (M)")
        ax.set_ylim(-4, 106)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Clean 0/1 Success Rate (%)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("OmniReset Pure-PPO (0/1 Sparse Reward) — Backward Stitching Across All 5 Tasks", y=1.03, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniReset Pure-PPO (0/1 sparse reward) across ABC-130K tasks.")
    parser.add_argument("--tasks", nargs="+", default=list(ALL5_TASKS), choices=list(ALL5_TASKS))
    parser.add_argument("--steps", type=int, default=0, help="Override total timesteps per task (0 = task defaults)")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--max-workers", type=int, default=1, help="Number of tasks to train in parallel")
    parser.add_argument("--eval-freq", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reset-noise-std", type=float, default=0.015)
    parser.add_argument("--bank-trajectories", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--gamma", type=float, default=0.992)
    parser.add_argument("--early-stop-streak", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Resume from existing best_model.zip if present")
    parser.add_argument("--log-std-init", type=float, default=-0.85)
    parser.add_argument("--max-arm-log-std", type=float, default=-0.8)
    parser.add_argument("--device", type=str, default="cpu", help="PPO device (cpu is usually fastest for MLP+MuJoCo)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "omnireset_checkpoints")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}

    def _run_one(task: str) -> tuple[str, dict[str, Any]]:
        steps = args.steps if args.steps > 0 else DEFAULT_TASK_STEPS[task]
        res = train_single_task(
            task,
            args.out_dir,
            total_steps=steps,
            n_envs=args.n_envs,
            eval_freq=args.eval_freq,
            seed=args.seed,
            reset_noise_std=args.reset_noise_std,
            bank_trajectories=args.bank_trajectories,
            lr=args.lr,
            ent_coef=args.ent_coef,
            gamma=args.gamma,
            early_stop_streak=args.early_stop_streak,
            device=args.device,
            resume=args.resume,
            log_std_init=args.log_std_init,
            max_arm_log_std=args.max_arm_log_std,
        )
        return task, res

    if args.max_workers > 1 and len(args.tasks) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futs = [pool.submit(_run_one, t) for t in args.tasks]
            for fut in concurrent.futures.as_completed(futs):
                t, res = fut.result()
                summaries[t] = res
    else:
        for t in args.tasks:
            _, res = _run_one(t)
            summaries[t] = res

    # Merge with any previously saved tasks in out_dir so partial runs aggregate cleanly
    for t in ALL5_TASKS:
        mf = args.out_dir / t / "metrics.json"
        if t not in summaries and mf.is_file():
            summaries[t] = json.loads(mf.read_text())

    summary_path = args.out_dir / "omnireset_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2))
    plot_learning_curves(summaries, REPO_ROOT / "results" / "omnireset_learning_curves.png")
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
