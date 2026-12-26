#!/usr/bin/env python3
"""Paper-Faithful OmniReset GPU Trainer (MuJoCo Warp + PyTorch PPO + gSDE + Asymmetric Critic).

Implements Yin et al., "Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement
Learning" (ICLR 2026, arXiv:2603.15789v3) with ZERO per-task reward tuning and ZERO curricula:
  - Massively parallel GPU simulation via `mujoco_warp` (`n_envs = 1024..2048`)
  - Exact Eq. 1 + App. A.1 fixed task-agnostic reward
  - Broad unordered `Uniform(D_R U D_NO U D_G U D_NG)` resets (Sec. 3.2)
  - 10 Hz relative Cartesian EE delta actions + binary gripper (App. A.3.3, A.3.5, A.3.6)
  - Asymmetric Actor-Critic: 5-frame actor history (275D), privileged single-frame critic (77D)
  - State-dependent gSDE exploration head (Sec. 3.3, Raffin et al. 2022)
  - Strict evaluation from true tabletop START (both GPU batch & final exact CPU MuJoCo audit)
"""

from __future__ import annotations

import argparse
import json
import math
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

from env.omnireset_env import ALL5_TASKS, RESET_FAMILIES, OmniResetEnv
from env.omnireset_mjwarp import MJWarpOmniResetVecEnv


class RunningNorm(nn.Module):
    """GPU running mean/variance normalizer saved right inside the single `.pt` checkpoint."""

    def __init__(self, dim: int, clip: float = 5.0, min_var: float = 1e-2) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))
        self.clip = float(clip)
        self.min_var = float(min_var)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=self.min_var))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -self.clip, self.clip)


class OmniResetGSDEPolicy(nn.Module):
    """Asymmetric Actor-Critic with State-Dependent gSDE Exploration (OmniReset Sec. 3.3)."""

    def __init__(
        self,
        actor_dim: int,
        critic_dim: int,
        action_dim: int = 14,
        hidden: tuple[int, ...] = (256, 256, 128),
        init_log_std: float = -1.2,
    ) -> None:
        super().__init__()
        self.actor_dim = actor_dim
        self.critic_dim = critic_dim
        self.action_dim = action_dim
        self.latent_dim = hidden[-1]

        self.actor_norm = RunningNorm(actor_dim)
        self.critic_norm = RunningNorm(critic_dim)

        # Actor trunk (takes 5-frame obs stack)
        a_layers: list[nn.Module] = []
        in_d = actor_dim
        for h in hidden:
            a_layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.SiLU()])
            in_d = h
        self.actor_trunk = nn.Sequential(*a_layers)
        self.mean_head = nn.Linear(in_d, action_dim)
        # gSDE state-dependent log_std head conditioned on final actor hidden features (Sec. 3.3, p. 7)
        self.log_std_head = nn.Linear(in_d, action_dim)

        # Asymmetric Critic (takes single-frame privileged state + velocities)
        c_layers: list[nn.Module] = []
        in_c = critic_dim
        for h in (256, 256, 128):
            c_layers.extend([nn.Linear(in_c, h), nn.LayerNorm(h), nn.SiLU()])
            in_c = h
        c_layers.append(nn.Linear(in_c, 1))
        self.critic = nn.Sequential(*c_layers)

        self._init_weights(init_log_std)

    def _init_weights(self, init_log_std: float) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, float(init_log_std))
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

    def actor_dist(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.actor_trunk(self.actor_norm(actor_obs))
        # Bounded mean prevents bang-bang saturation & entropy std blowup!
        mean = torch.tanh(self.mean_head(h))
        log_std = self.log_std_head(h).clamp(-3.0, -0.5)  # std in [0.05, 0.60]
        return mean, log_std.exp(), h

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, actor_obs: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self.actor_dist(actor_obs)
        return mean.clamp(-1.0, 1.0)

    def sample_sde_weights(self, n_envs: int, device: torch.device) -> torch.Tensor:
        """Sample gSDE exploration weight matrix E ~ N(0, I) of shape (N, latent_dim, action_dim)."""
        return torch.randn((n_envs, self.latent_dim, self.action_dim), device=device)

    def act_sde(
        self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, sde_eps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Temporally correlated gSDE sampling: noise = (h / ||h||) @ E * std(h)."""
        mean, std, h = self.actor_dist(actor_obs)
        # Normalize latent features so gSDE variance equals std(h)^2 cleanly!
        h_unit = h / (torch.linalg.norm(h, dim=-1, keepdim=True) + 1e-6)
        eps_proj = torch.einsum("nl,nla->na", h_unit, sde_eps)  # exact N(0, I) per dim, smooth in state!
        action = mean + std * eps_proj
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        val = self.value(critic_obs)
        return action, log_prob, val, mean, std

    def evaluate_actions(
        self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, _ = self.actor_dist(actor_obs)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.value(critic_obs)
        return log_prob, entropy, val, mean, std


def save_policy_checkpoint(path: Path, policy: OmniResetGSDEPolicy, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "actor_dim": policy.actor_dim,
            "critic_dim": policy.critic_dim,
            "action_dim": policy.action_dim,
            "meta": meta,
        },
        path,
    )


def load_policy_checkpoint(path: Path, device: str = "cpu") -> tuple[OmniResetGSDEPolicy, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = OmniResetGSDEPolicy(
        actor_dim=int(ckpt["actor_dim"]),
        critic_dim=int(ckpt["critic_dim"]),
        action_dim=int(ckpt["action_dim"]),
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    return policy, ckpt.get("meta", {})


@torch.no_grad()
def evaluate_gpu_families(
    env: MJWarpOmniResetVecEnv, policy: OmniResetGSDEPolicy, n_eval_envs: int = 64
) -> dict[str, Any]:
    """Strict GPU evaluation on nominal tabletop START + all 4 OmniReset families (no mid-task resets on eval!)."""
    policy.eval()
    # Save training state snapshot so evaluation doesn't corrupt ongoing rollouts
    saved_qpos = env.qpos_t.clone()
    saved_qvel = env.qvel_t.clone()
    saved_ctrl = env.ctrl_t.clone()
    saved_tgt = env.target_14d.clone()
    saved_steps = env.step_counts.clone()
    saved_lifted = env.ever_lifted.clone()
    saved_succ = env.ever_succeeded.clone()
    saved_prev_a = env.prev_action.clone()
    saved_slice = env.env_slice_id.clone()

    k = min(n_eval_envs, env.n_envs)
    results: dict[str, float] = {}
    exploit_rates: dict[str, float] = {}
    first_succ_steps = float(env.max_episode_steps)

    for key, mode in (("eval_nom", "eval"), ("start", "start"), ("near_object", "near_object"), ("grasp", "grasp"), ("near_goal", "near_goal")):
        actor_obs, _ = env.reset_envs(mode=mode, stagger_steps=False)
        ever_s = torch.zeros(k, dtype=torch.bool, device=env.device)
        ever_e = torch.zeros(k, dtype=torch.bool, device=env.device)
        first_t = torch.full((k,), env.max_episode_steps, dtype=torch.float32, device=env.device)

        for t in range(env.max_episode_steps):
            act = policy.act_deterministic(actor_obs)
            actor_obs, _, _, _, info = env.step(act, auto_reset_mode=None)
            cs = info["clean_success"][:k]
            ex = info["exploit"][:k]
            ever_e = ever_e | ex
            newly_s = cs & (~ever_s) & (~ever_e)
            first_t = torch.where(newly_s, torch.full_like(first_t, float(t + 1)), first_t)
            ever_s = ever_s | (cs & (~ever_e))

        results[key] = float(ever_s.float().mean().item())
        exploit_rates[key] = float(ever_e.float().mean().item())
        if key == "eval_nom" and ever_s.any():
            first_succ_steps = float(first_t[ever_s].mean().item())

    # Restore ongoing training worlds cleanly
    env.qpos_t.copy_(saved_qpos)
    env.qvel_t.copy_(saved_qvel)
    env.ctrl_t.copy_(saved_ctrl)
    env.target_14d.copy_(saved_tgt)
    env.step_counts.copy_(saved_steps)
    env.ever_lifted.copy_(saved_lifted)
    env.ever_succeeded.copy_(saved_succ)
    env.prev_action.copy_(saved_prev_a)
    env.env_slice_id.copy_(saved_slice)
    with env.wp.ScopedDevice(str(env.device)):
        env.mjw.forward(env.m, env.d)

    policy.train()
    return {
        "eval_start_nom": results["eval_nom"],
        "eval_start_broad": results["start"],
        "eval_exploit_rate": max(exploit_rates["eval_nom"], exploit_rates["start"]),
        "eval_steps_nom": first_succ_steps,
        "family_success": {f: results[f] for f in RESET_FAMILIES},
        "mean_family_success": float(np.mean([results[f] for f in RESET_FAMILIES])),
    }


@torch.no_grad()
def verify_on_cpu_mujoco(task: str, ckpt_path: Path, n_eps: int = 5, simplified_dynamics: bool = True) -> dict[str, Any]:
    """Exact CPU MuJoCo verification (exact finger contacts, 100% true tabletop start)."""
    policy, _ = load_policy_checkpoint(ckpt_path, device="cpu")
    env = OmniResetEnv(task, reset_mode="eval", simplified_dynamics=simplified_dynamics)
    succs, exps, first_steps = [], [], []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=ep, options={"reset_mode": "eval", "add_noise": ep > 0})
        ever_s, ever_e = False, False
        t_first = env.max_episode_steps
        for t in range(env.max_episode_steps):
            act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            obs, _r, term, trunc, info = env.step(act)
            if info["exploit"]:
                ever_e = True
            if info["clean_success"] and not ever_e and not ever_s:
                ever_s = True
                t_first = t + 1
            if term or trunc:
                break
        succs.append(float(ever_s and not ever_e))
        exps.append(float(ever_e))
        if ever_s:
            first_steps.append(t_first)
    env.close()
    return {
        "cpu_exact_success": float(np.mean(succs)),
        "cpu_exact_exploit": float(np.mean(exps)),
        "cpu_first_succ_steps": float(np.mean(first_steps)) if first_steps else float(env.max_episode_steps),
    }


def train_task_gpu(
    task: str,
    out_root: Path,
    *,
    n_envs: int,
    total_updates: int,
    rollout_steps: int,
    minibatch_size: int,
    n_epochs: int,
    eval_every: int,
    lr: float,
    target_kl: float,
    gamma: float,
    gae_lambda: float,
    ent_coef: float,
    sde_sample_freq: int,
    early_stop_streak: int,
    reset_sampler: str,
    seed: int,
    device: str,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    save_dir = out_root / task
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    env = MJWarpOmniResetVecEnv(task, n_envs=n_envs, simplified_dynamics=True, device=device, seed=seed)
    policy = OmniResetGSDEPolicy(env.actor_obs_dim, env.critic_obs_dim, env.action_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

    train_reset_mode = "frontier" if reset_sampler == "frontier" else "omnireset"
    meta = {"task": task, "algorithm": f"OmniReset-MJWarp-PPO-gSDE-{reset_sampler} (arXiv:2603.15789v3)", "hz": 30}
    save_policy_checkpoint(save_dir / "untrained_model.pt", policy, meta)

    # Pre-allocate GPU rollout buffers
    T, N = rollout_steps, n_envs
    buf_aobs = torch.zeros((T, N, env.actor_obs_dim), dtype=torch.float32, device=device)
    buf_cobs = torch.zeros((T, N, env.critic_obs_dim), dtype=torch.float32, device=device)
    buf_acts = torch.zeros((T, N, env.action_dim), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_rews = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_vals = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_dones = torch.zeros((T, N), dtype=torch.float32, device=device)
    buf_mean = torch.zeros((T, N, env.action_dim), dtype=torch.float32, device=device)
    buf_std = torch.zeros((T, N, env.action_dim), dtype=torch.float32, device=device)

    actor_obs, critic_obs = env.reset_envs(mode=train_reset_mode, stagger_steps=True)
    sde_eps = policy.sample_sde_weights(N, torch.device(device))

    best_score = -1e9
    perfect_streak = 0
    history: list[dict[str, Any]] = []
    cur_lr = float(lr)

    # Step 0 baseline eval
    m0 = evaluate_gpu_families(env, policy)
    history.append({"update": 0, "timesteps": 0, "elapsed_min": 0.0, **m0})
    save_policy_checkpoint(save_dir / "best_model.pt", policy, meta)
    (save_dir / "metrics.json").write_text(json.dumps({"task": task, "history": history}, indent=2))
    fs = m0["family_success"]
    print(
        f"[{task:12s}] upd=   0 steps=         0 ( 0.0m) | START(nom/broad)={100*m0['eval_start_nom']:5.1f}%/{100*m0['eval_start_broad']:5.1f}% | "
        f"D[no={100*fs['near_object']:4.0f}% grp={100*fs['grasp']:4.0f}% ng={100*fs['near_goal']:4.0f}%] | exp={100*m0['eval_exploit_rate']:3.0f}%",
        flush=True,
    )

    for upd in range(1, total_updates + 1):
        t_upd0 = time.perf_counter()
        policy.eval()
        with torch.no_grad():
            for t in range(T):
                if t % sde_sample_freq == 0:
                    sde_eps = policy.sample_sde_weights(N, torch.device(device))
                policy.actor_norm.update(actor_obs)
                policy.critic_norm.update(critic_obs)
                act, logp, val, mean, std = policy.act_sde(actor_obs, critic_obs, sde_eps)

                buf_aobs[t] = actor_obs
                buf_cobs[t] = critic_obs
                buf_acts[t] = act
                buf_logp[t] = logp
                buf_vals[t] = val
                buf_mean[t] = mean
                buf_std[t] = std

                actor_obs, critic_obs, rew, dones, _info = env.step(act, auto_reset_mode=train_reset_mode)
                buf_rews[t] = rew
                buf_dones[t] = dones.float()
                if dones.any():
                    d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                    sde_eps[d_ids] = policy.sample_sde_weights(d_ids.numel(), torch.device(device))

            next_val = policy.value(critic_obs)
            # Finite-horizon episodic GAE (frac_left in critic_obs -> zero bootstrap across resets)
            adv = torch.zeros_like(buf_rews)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_dones[t]
                next_v = next_val if t == T - 1 else buf_vals[t + 1]
                delta = buf_rews[t] + gamma * next_v * nonterm - buf_vals[t]
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + buf_vals

        # Flatten batch (T*N)
        b_aobs = buf_aobs.reshape(-1, env.actor_obs_dim)
        b_cobs = buf_cobs.reshape(-1, env.critic_obs_dim)
        b_acts = buf_acts.reshape(-1, env.action_dim)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = returns.reshape(-1)
        b_mean_old = buf_mean.reshape(-1, env.action_dim)
        b_std_old = buf_std.reshape(-1, env.action_dim)

        batch_n = T * N
        policy.train()
        kl_sum, n_mb = 0.0, 0
        for _ in range(n_epochs):
            perm = torch.randperm(batch_n, device=device)
            for start in range(0, batch_n, minibatch_size):
                idx = perm[start : start + minibatch_size]
                new_logp, ent, new_val, new_mean, new_std = policy.evaluate_actions(b_aobs[idx], b_cobs[idx], b_acts[idx])
                ratio = torch.exp((new_logp - b_logp[idx]).clamp(-10.0, 10.0))
                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * ratio.clamp(0.8, 1.2)
                pg_loss = torch.maximum(pg1, pg2).mean()
                vf_loss = 0.5 * ((new_val - b_ret[idx]) ** 2).mean()
                loss = pg_loss + 0.5 * vf_loss - ent_coef * ent.mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()

                with torch.no_grad():
                    # Analytic Gaussian KL for IsaacLab/rl_games adaptive LR
                    kl = (
                        torch.log(new_std / (b_std_old[idx] + 1e-6))
                        + (b_std_old[idx] ** 2 + (b_mean_old[idx] - new_mean) ** 2) / (2.0 * new_std**2 + 1e-6)
                        - 0.5
                    ).sum(dim=-1).mean().item()
                    kl_sum += kl
                    n_mb += 1

        mean_kl = kl_sum / max(1, n_mb)
        if mean_kl > target_kl * 2.0:
            cur_lr = max(1e-4, cur_lr / 1.3)
        elif mean_kl < target_kl * 0.5:
            cur_lr = min(6e-4, cur_lr * 1.15)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if upd % eval_every == 0 or upd == total_updates:
            fps = float(T * N) / max(1e-4, time.perf_counter() - t_upd0)
            elapsed_m = (time.perf_counter() - t0) / 60.0
            steps = upd * T * N
            ev = evaluate_gpu_families(env, policy)
            entry = {"update": upd, "timesteps": steps, "elapsed_min": round(elapsed_m, 2), "fps": round(fps, 1), **ev}
            history.append(entry)

            score = (
                10.0 * ev["eval_start_nom"]
                + 6.0 * ev["eval_start_broad"]
                + 1.0 * ev["mean_family_success"]
                - 5.0 * ev["eval_exploit_rate"]
                - 0.002 * ev["eval_steps_nom"]
            )
            improved = score > best_score
            if improved:
                best_score = score
                save_policy_checkpoint(save_dir / "best_model.pt", policy, meta)

            fs = ev["family_success"]
            mean_std = float(buf_std.mean().item())
            tag = " *BEST*" if improved else ""
            fr_str = f" fr={env.frontier_idx:2d}/{env.n_frontier_slices-1}({100*env.slice_ema[env.frontier_idx]:3.0f}%)" if reset_sampler == "frontier" else ""
            print(
                f"[{task:12s}] upd={upd:4d} steps={steps:9,d} ({elapsed_m:4.1f}m, {fps:6.0f} sps) | "
                f"START(nom/broad)={100*ev['eval_start_nom']:5.1f}%/{100*ev['eval_start_broad']:5.1f}% | "
                f"D[no={100*fs['near_object']:4.0f}% grp={100*fs['grasp']:4.0f}% ng={100*fs['near_goal']:4.0f}%]{fr_str} | "
                f"t={ev['eval_steps_nom']:4.1f} std={mean_std:.2f} lr={cur_lr:.1e} exp={100*ev['eval_exploit_rate']:3.0f}%{tag}",
                flush=True,
            )

            (save_dir / "metrics.json").write_text(json.dumps({"task": task, "history": history}, indent=2))

            if ev["eval_start_nom"] >= 0.98 and ev["eval_start_broad"] >= 0.85 and ev["eval_exploit_rate"] <= 0.02:
                perfect_streak += 1
            else:
                perfect_streak = 0
            if early_stop_streak > 0 and perfect_streak >= early_stop_streak:
                print(f"[{task:12s}] EARLY STOP: achieved >=98% nom & >=85% broad START for {perfect_streak} evals!", flush=True)
                break

    save_policy_checkpoint(save_dir / "final_model.pt", policy, meta)
    # Exact CPU MuJoCo verification on best checkpoint (exact contact predicates!)
    cpu_sim = verify_on_cpu_mujoco(task, save_dir / "best_model.pt", n_eps=5, simplified_dynamics=True)
    cpu_cal = verify_on_cpu_mujoco(task, save_dir / "best_model.pt", n_eps=5, simplified_dynamics=False)
    elapsed_m = round((time.perf_counter() - t0) / 60.0, 2)
    summary = {
        "task": task,
        "algorithm": "OmniReset-MJWarp-PPO-gSDE (arXiv:2603.15789v3)",
        "n_envs": n_envs,
        "elapsed_min": elapsed_m,
        "best_gpu_eval": history[-1],
        "cpu_exact_simplified": cpu_sim,
        "cpu_exact_calibrated": cpu_cal,
        "history": history,
    }
    (save_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        f"=== DONE [{task}] ({elapsed_m:.1f}m) | CPU exact simplified={100*cpu_sim['cpu_exact_success']:.0f}% "
        f"| CPU calibrated={100*cpu_cal['cpu_exact_success']:.0f}% ===",
        flush=True,
    )
    return summary


def plot_fig8_curves(summaries: dict[str, dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [t for t in ALL5_TASKS if t in summaries]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.0 * len(tasks), 3.6), sharey=True)
    if len(tasks) == 1:
        axes = [axes]
    styles = [
        ("near_goal", "Near-Goal (D_NG)", "#16a34a", "--", 1.6),
        ("grasp", "Grasped (D_G)", "#2563eb", "--", 1.6),
        ("near_object", "Near-Object (D_NO)", "#d97706", "--", 1.6),
        ("start", "Broad Reaching (D_R)", "#9333ea", "-.", 1.8),
        ("eval_nom", "True START (Eval)", "#dc2626", "-", 2.6),
    ]
    for ax, task in zip(axes, tasks):
        hist = summaries[task].get("history", [])
        xs = [h["timesteps"] / 1e6 for h in hist]
        for key, label, color, ls, lw in styles:
            if key == "eval_nom":
                ys = [100.0 * h["eval_start_nom"] for h in hist]
            else:
                ys = [100.0 * h["family_success"][key] for h in hist]
            ax.plot(xs, ys, label=label, color=color, linestyle=ls, linewidth=lw)
        ax.set_title(task.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xlabel("Env Steps (M)")
        ax.set_ylim(-4, 106)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Clean Success Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("OmniReset (arXiv:2603.15789v3) — MuJoCo Warp GPU PPO + gSDE + Uniform(D) Resets", y=1.04, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Paper-Faithful OmniReset on MuJoCo Warp GPU.")
    parser.add_argument("--tasks", nargs="+", default=list(ALL5_TASKS), choices=list(ALL5_TASKS))
    parser.add_argument("--n-envs", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--n-epochs", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--gamma", type=float, default=0.992)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--sde-sample-freq", type=int, default=4)
    parser.add_argument("--early-stop-streak", type=int, default=2)
    parser.add_argument("--reset-sampler", type=str, default="uniform", choices=["uniform", "frontier"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "omnireset_checkpoints")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}
    for task in args.tasks:
        summaries[task] = train_task_gpu(
            task,
            args.out_dir,
            n_envs=args.n_envs,
            total_updates=args.updates,
            rollout_steps=args.rollout_steps,
            minibatch_size=args.minibatch_size,
            n_epochs=args.n_epochs,
            eval_every=args.eval_every,
            lr=args.lr,
            target_kl=args.target_kl,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            ent_coef=args.ent_coef,
            sde_sample_freq=args.sde_sample_freq,
            early_stop_streak=args.early_stop_streak,
            reset_sampler=args.reset_sampler,
            seed=args.seed,
            device=args.device,
        )
        # Update merged summary + Figure-8 plot after EVERY task!
        merged = dict(summaries)
        for t in ALL5_TASKS:
            mf = args.out_dir / t / "metrics.json"
            if t not in merged and mf.is_file():
                merged[t] = json.loads(mf.read_text())
        (args.out_dir / "omnireset_summary.json").write_text(json.dumps(merged, indent=2))
        plot_fig8_curves(merged, REPO_ROOT / "results" / "omnireset_learning_curves.png")


if __name__ == "__main__":
    main()
