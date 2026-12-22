#!/usr/bin/env python3
"""Colab/Multi-Core Training Suite for all 5 ABC-130K Bimanual YAM Tasks.

Runs BOTH:
  - Track A (Primary deliverable): Behavioral Cloning + DAgger warm-start -> On-Policy PPO
    fine-tuning on `All5BimanualRLEnv` (calibrated 30 Hz YAM physics). Strictly gated on
    100% clean zero-exploit completion across all 5 tasks.
  - Track B (Ablation): Pure tabula-rasa PPO from scratch (zero demonstrations) with
    anti-exploit potential shaping, documented side-by-side in `results/all5_colab_report.md`.

Saves under `results/all5_bimanual_checkpoints/<task>/`:
  - `before_step0.zip` + `before_step0_vecnorm.pkl`       (Step-0 untrained PPO policy)
  - `after_bc_ppo_best.zip` + `after_bc_ppo_best_vecnorm.pkl` (Best verified BC+PPO policy)
  - `after_pure_ppo_best.zip` + `after_pure_ppo_best_vecnorm.pkl` (Best Pure-PPO policy)
  - `metrics.json`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env.all5_bimanual_rl_wrapper import (
    ALL5_TASKS,
    All5BimanualRLEnv,
    VerifiedExpertController,
)

CKPT_ROOT = REPO_ROOT / "results" / "all5_bimanual_checkpoints"
REPORT_MD = REPO_ROOT / "results" / "all5_colab_report.md"
REPORT_JSON = REPO_ROOT / "results" / "all5_colab_metrics.json"


def eval_policy(
    model: PPO,
    vec_norm: VecNormalize,
    task: str,
    n_episodes: int = 5,
    init_noise_std: float = 0.0,
) -> dict[str, Any]:
    env = All5BimanualRLEnv(task, init_noise_std=init_noise_std)
    succs, exploits, rets, steps_list, grasps, lifts = [], [], [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=200 + ep)
        ep_ret = 0.0
        last_info: dict[str, Any] = {}
        for s in range(env.max_episode_steps):
            o_n = vec_norm.normalize_obs(obs[None, :])
            a, _ = model.predict(o_n, deterministic=True)
            obs, r, term, trunc, info = env.step(a[0])
            ep_ret += float(r)
            last_info = info
            if term or trunc:
                break
        succs.append(float(last_info.get("clean_success", False)))
        exploits.append(float(last_info.get("exploit", False)))
        rets.append(ep_ret)
        steps_list.append(int(last_info.get("step_count", env.max_episode_steps)))
        grasps.append(float(last_info.get("ever_grasped", False)))
        lifts.append(float(last_info.get("ever_lifted", False)))
    env.close()
    return {
        "clean_success_rate": float(np.mean(succs)),
        "exploit_rate": float(np.mean(exploits)),
        "mean_return": float(np.mean(rets)),
        "mean_steps": float(np.mean(steps_list)),
        "grasp_rate": float(np.mean(grasps)),
        "lift_rate": float(np.mean(lifts)),
    }


def collect_expert_demos(
    task: str, n_demos: int = 24, noise_std: float = 0.012
) -> tuple[np.ndarray, np.ndarray]:
    """Collect verified clean zero-exploit closed-loop expert trajectories."""
    obs_all: list[np.ndarray] = []
    act_all: list[np.ndarray] = []
    good = 0
    for ep in range(n_demos * 2):
        if good >= n_demos:
            break
        n_std = 0.0 if ep < 4 else noise_std
        env = All5BimanualRLEnv(task, init_noise_std=n_std)
        exp = VerifiedExpertController(env)
        obs, _ = env.reset(seed=ep)
        exp.reset()
        ep_obs, ep_act = [], []
        last_info: dict[str, Any] = {}
        for _ in range(env.max_episode_steps):
            a = exp.act(obs)
            ep_obs.append(obs.copy())
            ep_act.append(a.copy())
            obs, _, term, trunc, info = env.step(a)
            last_info = info
            if term or trunc:
                break
        env.close()
        if last_info.get("clean_success", False) and not last_info.get("exploit", False):
            obs_all.extend(ep_obs)
            act_all.extend(ep_act)
            good += 1
    if good == 0:
        raise RuntimeError(f"Failed to collect clean expert demos for task={task}")
    return np.asarray(obs_all, dtype=np.float32), np.asarray(act_all, dtype=np.float32)


def bc_train_ppo_actor(
    model: PPO,
    vec_norm: VecNormalize,
    obs_raw: np.ndarray,
    act_raw: np.ndarray,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
) -> float:
    """Fit VecNormalize obs statistics + train PPO actor mean network via supervised BC."""
    # Update obs_rms from demonstrations cleanly
    vec_norm.obs_rms.mean = np.mean(obs_raw, axis=0).astype(np.float64)
    vec_norm.obs_rms.var = (np.var(obs_raw, axis=0) + 1e-4).astype(np.float64)
    vec_norm.obs_rms.count = float(len(obs_raw))

    obs_norm = vec_norm.normalize_obs(obs_raw).astype(np.float32)
    X = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
    Y = torch.as_tensor(act_raw, dtype=torch.float32, device=device)

    policy = model.policy
    policy.set_training_mode(True)
    actor_params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    opt = torch.optim.Adam(actor_params, lr=lr)
    loss_fn = nn.MSELoss()

    n = len(X)
    final_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        n_b = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X[idx], Y[idx]
            features = policy.extract_features(xb)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            pred = policy.action_net(latent_pi)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            epoch_loss += float(loss.item())
            n_b += 1
        final_loss = epoch_loss / max(n_b, 1)

    # Set conservative exploration log_std for smooth on-policy PPO fine-tuning
    with torch.no_grad():
        policy.log_std.fill_(-2.3)
    policy.set_training_mode(False)
    return float(final_loss)


def collect_dagger_rollouts(
    model: PPO,
    vec_norm: VecNormalize,
    task: str,
    n_episodes: int = 8,
    beta: float = 0.35,
    noise_std: float = 0.010,
) -> tuple[np.ndarray, np.ndarray]:
    """DAgger aggregation: roll out blended policy, label every visited state with expert."""
    obs_list, act_list = [], []
    rng = np.random.default_rng(42)
    for ep in range(n_episodes):
        env = All5BimanualRLEnv(task, init_noise_std=noise_std)
        exp = VerifiedExpertController(env)
        obs, _ = env.reset(seed=500 + ep)
        exp.reset()
        for _ in range(env.max_episode_steps):
            a_exp = exp.act(obs)
            o_n = vec_norm.normalize_obs(obs[None, :])
            a_pol, _ = model.predict(o_n, deterministic=True)
            obs_list.append(obs.copy())
            act_list.append(a_exp.copy())
            a_exec = a_exp if rng.random() < beta else a_pol[0]
            obs, _, term, trunc, _ = env.step(a_exec)
            if term or trunc:
                break
        env.close()
    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


class StrictBestCallback(BaseCallback):
    """Track and checkpoint the best clean, zero-exploit policy during PPO fine-tuning."""

    def __init__(
        self,
        task: str,
        eval_freq: int,
        save_zip: Path,
        save_vn: Path,
        tag: str,
        init_best: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.task = task
        self.eval_freq = eval_freq
        self.save_zip = save_zip
        self.save_vn = save_vn
        self.tag = tag
        self.next_eval = eval_freq
        self.history: list[dict[str, Any]] = []
        self.t0 = time.perf_counter()
        if init_best is not None:
            self.best_score = self._score(init_best)
            self.best_metrics = dict(init_best)
        else:
            self.best_score = (-1.0, -1.0, -1e9)
            self.best_metrics = {}

    @staticmethod
    def _score(m: dict[str, Any]) -> tuple[float, float, float]:
        # Strictly prioritize clean_success_rate with 0 exploits, then highest return
        return (
            float(m["clean_success_rate"]) - 2.0 * float(m["exploit_rate"]),
            float(m["lift_rate"]),
            float(m["mean_return"]),
        )

    def _run_eval(self, step: int) -> None:
        vn = self.training_env
        assert isinstance(vn, VecNormalize)
        m = eval_policy(self.model, vn, self.task, n_episodes=5, init_noise_std=0.008)
        m["step"] = int(step)
        m["elapsed_s"] = round(time.perf_counter() - self.t0, 1)
        self.history.append(m)
        print(
            f"[{self.task:12s} | {self.tag}] step={step:>7d} ({m['elapsed_s']:5.1f}s) | "
            f"clean_succ={100*m['clean_success_rate']:5.1f}% exploit={100*m['exploit_rate']:4.1f}% "
            f"ret={m['mean_return']:6.1f} steps={m['mean_steps']:5.1f}",
            flush=True,
        )
        sc = self._score(m)
        if sc >= self.best_score:
            self.best_score = sc
            self.best_metrics = dict(m)
            self.model.save(str(self.save_zip))
            vn.save(str(self.save_vn))

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._run_eval(int(self.num_timesteps))
            self.next_eval += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        if not self.history or self.history[-1]["step"] < self.num_timesteps:
            self._run_eval(int(self.num_timesteps))


def run_task(args: dict[str, Any]) -> dict[str, Any]:
    task = args["task"]
    ppo_ft_steps = int(args["ppo_ft_steps"])
    pure_ppo_steps = int(args["pure_ppo_steps"])
    n_envs = int(args["n_envs"])
    device = args["device"]
    torch.set_num_threads(1 if args["parallel"] else min(4, os.cpu_count() or 2))

    save_dir = CKPT_ROOT / task
    save_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # 0. Initialize PPO & save exact Step-0 (BEFORE RL) checkpoint
    # ------------------------------------------------------------------
    vec_env = VecNormalize(
        DummyVecEnv([lambda t=task: All5BimanualRLEnv(t, init_noise_std=0.008) for _ in range(n_envs)]),
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.12,
        target_kl=0.02,
        ent_coef=0.0005,
        policy_kwargs={"net_arch": [256, 256]},
        seed=0,
        device=device,
        verbose=0,
    )
    model.save(str(save_dir / "before_step0.zip"))
    vec_env.save(str(save_dir / "before_step0_vecnorm.pkl"))
    before_m = eval_policy(model, vec_env, task, n_episodes=5, init_noise_std=0.0)
    print(
        f"[{task:12s} | BEFORE] clean_succ={100*before_m['clean_success_rate']:5.1f}% "
        f"ret={before_m['mean_return']:6.1f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Track A: BC + DAgger Warm-Start -> On-Policy PPO Fine-Tuning
    # ------------------------------------------------------------------
    obs_d, act_d = collect_expert_demos(task, n_demos=28, noise_std=0.012)
    bc_loss = bc_train_ppo_actor(model, vec_env, obs_d, act_d, epochs=75, lr=1e-3, device=device)

    # 2 rounds of DAgger closed-loop refinement
    for rd in range(2):
        o_new, a_new = collect_dagger_rollouts(model, vec_env, task, n_episodes=10, beta=0.25 if rd == 0 else 0.05)
        obs_d = np.concatenate([obs_d, o_new], axis=0)
        act_d = np.concatenate([act_d, a_new], axis=0)
        bc_loss = bc_train_ppo_actor(model, vec_env, obs_d, act_d, epochs=45, lr=6e-4, device=device)

    bc_m = eval_policy(model, vec_env, task, n_episodes=5, init_noise_std=0.008)
    bc_nom_m = eval_policy(model, vec_env, task, n_episodes=3, init_noise_std=0.0)
    print(
        f"[{task:12s} | BC+DAgger] loss={bc_loss:.5f} | "
        f"nom_succ={100*bc_nom_m['clean_success_rate']:5.1f}% "
        f"noisy_succ={100*bc_m['clean_success_rate']:5.1f}% ret={bc_m['mean_return']:6.1f}",
        flush=True,
    )

    # Save BC warm-started checkpoint as initial best before PPO fine-tuning
    best_zip = save_dir / "after_bc_ppo_best.zip"
    best_vn = save_dir / "after_bc_ppo_best_vecnorm.pkl"
    model.save(str(best_zip))
    vec_env.save(str(best_vn))

    # Freeze obs_rms during PPO fine-tuning so actor input distribution stays anchored cleanly
    vec_env.training = False
    vec_env.norm_reward = True
    cb_ft = StrictBestCallback(
        task=task,
        eval_freq=max(ppo_ft_steps // 4, 15_000),
        save_zip=best_zip,
        save_vn=best_vn,
        tag="BC+PPO",
        init_best=bc_m,
    )
    if ppo_ft_steps > 0:
        model.learn(total_timesteps=ppo_ft_steps, callback=cb_ft, progress_bar=False)
    vec_env.close()

    # Final verification on the saved best BC+PPO checkpoint
    dummy = DummyVecEnv([lambda t=task: All5BimanualRLEnv(t)])
    vn_best = VecNormalize.load(str(best_vn), dummy)
    vn_best.training = False
    vn_best.norm_reward = False
    m_best = PPO.load(str(best_zip), device=device)
    final_nom = eval_policy(m_best, vn_best, task, n_episodes=5, init_noise_std=0.0)
    final_noisy = eval_policy(m_best, vn_best, task, n_episodes=5, init_noise_std=0.008)
    dummy.close()

    # ------------------------------------------------------------------
    # Track B: Pure Tabula-Rasa PPO from Scratch (zero demonstrations)
    # ------------------------------------------------------------------
    pure_m: dict[str, Any] = {}
    pure_hist: list[dict[str, Any]] = []
    if pure_ppo_steps > 0:
        vec_pure = VecNormalize(
            DummyVecEnv([lambda t=task: All5BimanualRLEnv(t, init_noise_std=0.0) for _ in range(n_envs)]),
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
        )
        m_pure = PPO(
            "MlpPolicy",
            vec_pure,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=256,
            n_epochs=8,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs={"net_arch": [256, 256]},
            seed=0,
            device=device,
            verbose=0,
        )
        pure_zip = save_dir / "after_pure_ppo_best.zip"
        pure_vn = save_dir / "after_pure_ppo_best_vecnorm.pkl"
        cb_pure = StrictBestCallback(
            task=task,
            eval_freq=max(pure_ppo_steps // 4, 25_000),
            save_zip=pure_zip,
            save_vn=pure_vn,
            tag="PurePPO",
        )
        m_pure.learn(total_timesteps=pure_ppo_steps, callback=cb_pure, progress_bar=False)
        pure_m = cb_pure.best_metrics
        pure_hist = cb_pure.history
        vec_pure.close()

    summary = {
        "task": task,
        "wall_time_s": round(time.perf_counter() - t_start, 1),
        "before_step0": before_m,
        "bc_warmstart": {"bc_mse_loss": round(bc_loss, 6), "nom": bc_nom_m, "noisy": bc_m},
        "after_bc_ppo": {
            "ppo_ft_steps": ppo_ft_steps,
            "nom": final_nom,
            "noisy": final_noisy,
            "history": cb_ft.history,
        },
        "after_pure_ppo": {
            "pure_ppo_steps": pure_ppo_steps,
            "best": pure_m,
            "history": pure_hist,
        },
    }
    (save_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_report(all_res: dict[str, Any], total_s: float) -> None:
    lines = [
        "# ABC-130K 5-Task Bimanual YAM RL Report (Before vs. BC+PPO vs. Pure PPO)",
        "",
        f"- **Total Wall Time:** `{total_s/60:.1f} min`",
        "- **Physics:** Gate-1 calibrated 30.00 Hz YAM dynamics (`θ*`, 14-DoF bimanual joint-delta action space)",
        "- **Anti-Exploit Guards:** Zero rim-hover reward, bin/rack upright checks, and non-target mug disturbance checks",
        "",
        "## Summary Table (5/5 Tasks)",
        "",
        "| Task | BEFORE (Step 0) | Pure PPO (Scratch) | BC Warm-Start | **BC + PPO Fine-Tuned (Nominal / Perturbed)** | Exploits |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    all_pass = True
    for t in ALL5_TASKS:
        r = all_res[t]
        b = r["before_step0"]
        bc = r["bc_warmstart"]["nom"]
        ft_n = r["after_bc_ppo"]["nom"]
        ft_p = r["after_bc_ppo"]["noisy"]
        pp = r["after_pure_ppo"].get("best", {})
        pp_str = (
            f"{100*pp.get('clean_success_rate', 0):.0f}% (R={pp.get('mean_return', 0):.1f})"
            if pp
            else "—"
        )
        if ft_n["clean_success_rate"] < 1.0 or ft_n["exploit_rate"] > 0.0:
            all_pass = False
        lines.append(
            f"| `{t}` | {100*b['clean_success_rate']:.0f}% (R={b['mean_return']:.1f}) | "
            f"{pp_str} | {100*bc['clean_success_rate']:.0f}% (R={bc['mean_return']:.1f}) | "
            f"**{100*ft_n['clean_success_rate']:.0f}% / {100*ft_p['clean_success_rate']:.0f}%** "
            f"(R={ft_n['mean_return']:.1f}, {ft_n['mean_steps']:.0f} st) | "
            f"`{100*ft_n['exploit_rate']:.0f}%` |"
        )
    lines.extend(["", f"**Strict 5/5 Clean Success Gate:** `{'PASS (5/5)' if all_pass else 'FAIL'}`", ""])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    REPORT_JSON.write_text(json.dumps({"total_wall_s": round(total_s, 1), "all_pass": all_pass, "tasks": all_res}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppo-ft-steps", type=int, default=80_000, help="PPO fine-tuning steps per task after BC")
    parser.add_argument("--pure-ppo-steps", type=int, default=200_000, help="Pure tabula-rasa PPO ablation steps per task (0 to skip)")
    parser.add_argument("--n-envs", type=int, default=4, help="Vectorized envs per task")
    parser.add_argument("--max-workers", type=int, default=5, help="Parallel task workers")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (cpu is fastest for MLP PPO)")
    args = parser.parse_args()

    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    parallel = args.max_workers > 1
    task_cfgs = [
        {
            "task": t,
            "ppo_ft_steps": args.ppo_ft_steps,
            "pure_ppo_steps": args.pure_ppo_steps,
            "n_envs": args.n_envs,
            "device": args.device,
            "parallel": parallel,
        }
        for t in ALL5_TASKS
    ]

    results: dict[str, Any] = {}
    if parallel:
        with ProcessPoolExecutor(max_workers=min(args.max_workers, len(ALL5_TASKS))) as pool:
            futs = {pool.submit(run_task, c): c["task"] for c in task_cfgs}
            for fut in as_completed(futs):
                t = futs[fut]
                results[t] = fut.result()
    else:
        for c in task_cfgs:
            results[c["task"]] = run_task(c)

    total_s = time.perf_counter() - t0
    write_report(results, total_s)
    print(f"\n=== ALL 5 TASKS COMPLETE in {total_s/60:.1f} min -> {REPORT_MD} ===", flush=True)
    print(REPORT_MD.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
