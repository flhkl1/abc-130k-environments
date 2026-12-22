"""Parallel Trust-Region Online PPO (with autonomous sim-teacher BC warmstart + critic calibration).

Implements the Cléo + OmniReset online RL loop:
  1. Collects autonomous simulation teacher rollouts (zero human demonstrations) and warmstarts
     PPO's policy actor + observation normalizer so exploration starts in the grasping basin.
  2. Calibrates PPO's value critic with frozen actor for initial rollouts (prevents policy collapse).
  3. Runs parallel 8-worker online PPO with OmniReset annealing and tight trust-region clipping
     to self-improve beyond the imperfect sim teacher (higher success rate + faster execution!).
  4. Periodically runs strict Mode-0 evaluation (0% OmniReset), saves best checkpoints, and
     logs per-task learning curves to `outputs/learning_curves/`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from abc_rl.baselines import ScriptedExpertPolicy
from abc_rl.rl_env import ABCRLEnv


@dataclass
class TrainConfig:
    task_name: str
    algo: Literal["ppo", "sac"] = "ppo"
    total_timesteps: int = 131_072
    n_envs: int = 8
    # Autonomous sim-teacher warmstart (zero human demos!)
    seed_episodes: int = 40
    bc_warmstart_epochs: int = 80
    critic_warmup_rollouts: int = 4
    # PPO trust-region hyperparameters (calibrated for zero-collapse online RL improvement!)
    n_steps: int = 512
    batch_size: int = 256
    n_epochs: int = 8
    learning_rate: float = 6e-5
    lr_end: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.10
    ent_coef: float = 0.0005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    log_std_init: float = -1.7  # tight initial exploration around warmstarted policy!
    # OmniReset annealing (training only; strict eval always 0.0!)
    omnireset_start: float = 0.35
    omnireset_end: float = 0.05
    eval_freq: int = 16_384
    n_eval_episodes: int = 10
    seed: int = 42
    checkpoint_dir: Path = Path("checkpoints")
    log_dir: Path = Path("outputs/learning_curves")


def _linear_schedule(start: float, end: float) -> Callable[[float], float]:
    def _fn(progress_remaining: float) -> float:
        return end + (start - end) * progress_remaining

    return _fn


def _make_env_fn(task_name: str, rank: int, seed: int, omnireset_prob: float) -> Callable[[], ABCRLEnv]:
    def _init() -> ABCRLEnv:
        env = ABCRLEnv(
            task_name=task_name,
            eval_mode=False,
            benchmark_tier="standard",
            omnireset_prob=omnireset_prob,
        )
        env.reset(seed=seed + 1000 * rank)
        return Monitor(env)

    return _init


def _collect_sim_teacher_data(
    task_name: str,
    n_episodes: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Collect autonomous simulation teacher trajectories (zero human demos)."""
    env = ABCRLEnv(task_name=task_name, eval_mode=False, benchmark_tier="standard", omnireset_prob=0.25)
    rng = np.random.default_rng(seed + 777)

    succ_obs, succ_act = [], []
    all_obs, all_act = [], []
    ep_succs, ep_progs = [], []

    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + 30_000 + i)
        pol = ScriptedExpertPolicy(task_name)
        pol.reset()
        eo, ea = [], []
        done = False
        # Mild action perturbation on 25% of episodes for DAgger-like recovery coverage
        noise_std = 0.0 if i < int(0.75 * n_episodes) else 0.06
        while not done:
            act, _ = pol.predict(obs, deterministic=True)
            eo.append(obs.copy())
            ea.append(act.copy())
            step_act = (
                np.clip(act + rng.normal(0.0, noise_std, size=act.shape), -1.0, 1.0).astype(np.float32)
                if noise_std > 0.0
                else act
            )
            obs, _, term, trunc, info = env.step(step_act)
            done = term or trunc

        succ = bool(info["ever_success"])
        prog = float(info["max_progress"])
        ep_succs.append(float(succ))
        ep_progs.append(prog)
        all_obs.extend(eo)
        all_act.extend(ea)
        if succ or prog > 0.0:
            succ_obs.extend(eo)
            succ_act.extend(ea)

    env.close()
    use_obs = succ_obs if len(succ_obs) >= 400 else all_obs
    use_act = succ_act if len(succ_act) >= 400 else all_act

    stats = {
        "seed_episodes": n_episodes,
        "total_transitions": len(all_obs),
        "bc_transitions": len(use_obs),
        "teacher_sr": round(float(np.mean(ep_succs)), 3),
        "teacher_prog": round(float(np.mean(ep_progs)), 3),
    }
    return np.asarray(use_obs, dtype=np.float32), np.asarray(use_act, dtype=np.float32), stats


def _warmstart_ppo_actor_bc(
    model: PPO,
    vec_norm: VecNormalize,
    raw_obs: np.ndarray,
    act_arr: np.ndarray,
    epochs: int = 80,
) -> float:
    """Initialize VecNormalize stats and BC-warmstart PPO's actor network (takes ~2s on CPU)."""
    # Seed VecNormalize running observation statistics directly from teacher obs distribution!
    vec_norm.obs_rms.update(raw_obs)
    rms = vec_norm.obs_rms
    norm_obs = np.clip(
        (raw_obs - rms.mean) / np.sqrt(rms.var + vec_norm.epsilon),
        -vec_norm.clip_obs,
        vec_norm.clip_obs,
    ).astype(np.float32)

    policy = model.policy
    policy.train()
    actor_params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    opt = torch.optim.Adam(actor_params, lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    obs_t = torch.as_tensor(norm_obs, dtype=torch.float32)
    act_t = torch.as_tensor(act_arr, dtype=torch.float32)
    n = len(obs_t)
    batch_size = 256
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n)
        losses = []
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            feat = policy.extract_features(obs_t[idx])
            latent_pi = policy.mlp_extractor.forward_actor(feat)
            mean_act = policy.action_net(latent_pi)
            loss = F.mse_loss(mean_act, act_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        last_loss = float(np.mean(losses))

    # Keep initial std tight around warmstarted actions so online RL explores smoothly!
    with torch.no_grad():
        policy.log_std.fill_(-1.7)
    return last_loss


class FrozenObsVecNormalize(VecNormalize):
    """VecNormalize that keeps observation mean/var frozen once seeded (prevents warmstart drift)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.freeze_obs_rms = False

    def _update_obs_rms(self, obs: np.ndarray) -> None:
        if not self.freeze_obs_rms:
            self.obs_rms.update(obs)

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        obs_ = np.asarray(obs)
        return self._normalize_obs(obs_, self.obs_rms).astype(np.float32)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.old_obs = obs
        self.old_reward = rewards
        if self.training and self.norm_obs and not self.freeze_obs_rms:
            self.obs_rms.update(obs)
        obs = self.normalize_obs(obs)
        if self.training:
            self._update_reward(rewards)
        rewards = self.normalize_reward(rewards)
        self.returns[dones] = 0
        return obs, rewards, dones, infos

    def reset(self):
        obs = self.venv.reset()
        self.old_obs = obs
        self.returns = np.zeros(self.num_envs)
        if self.training and self.norm_obs and not self.freeze_obs_rms:
            self.obs_rms.update(obs)
        return self.normalize_obs(obs)


class StrictEvalAndCriticWarmupCallback(BaseCallback):
    """Freezes actor during critic warmup rollouts, anneals OmniReset, and saves best strict-eval checkpoints."""

    def __init__(
        self,
        cfg: TrainConfig,
        vec_norm: VecNormalize,
        best_dir: Path,
        curve_path: Path,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.cfg = cfg
        self.vec_norm = vec_norm
        self.best_dir = best_dir
        self.curve_path = curve_path
        self.best_dir.mkdir(parents=True, exist_ok=True)
        self.curve_path.parent.mkdir(parents=True, exist_ok=True)

        self.eval_env = ABCRLEnv(task_name=cfg.task_name, eval_mode=True, benchmark_tier="standard")
        self.history: list[dict[str, Any]] = []
        self.best_score: tuple[float, float, float] = (-1.0, -1.0, -1e9)
        self.best_online_score: tuple[float, float, float] = (-1.0, -1.0, -1e9)
        self._last_eval_step = 0
        self._rollout_count = 0
        self._actor_frozen = False
        self._t_start = time.perf_counter()

    def _set_actor_grad(self, enabled: bool) -> None:
        policy = self.model.policy
        for p in list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters()) + [policy.log_std]:
            p.requires_grad_(enabled)
        self._actor_frozen = not enabled

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        rms = self.vec_norm.obs_rms
        return np.clip(
            (obs - rms.mean) / np.sqrt(rms.var + self.vec_norm.epsilon),
            -self.vec_norm.clip_obs,
            self.vec_norm.clip_obs,
        ).astype(np.float32)

    def _run_strict_eval(self) -> dict[str, Any]:
        succs, progs, rews, succ_steps = [], [], [], []
        for idx in range(self.cfg.n_eval_episodes):
            obs, _ = self.eval_env.reset(seed=9000 + idx)
            done = False
            ep_rew = 0.0
            while not done:
                action, _ = self.model.predict(self._normalize_obs(obs), deterministic=True)
                obs, rew, term, trunc, info = self.eval_env.step(action)
                ep_rew += float(rew)
                done = term or trunc
            succs.append(float(info["ever_success"]))
            progs.append(float(info["max_progress"]))
            rews.append(ep_rew)
            if info["ever_success"] and info.get("success_step") is not None:
                succ_steps.append(int(info["success_step"]))

        sr = float(np.mean(succs))
        prog = float(np.mean(progs))
        mrew = float(np.mean(rews))
        elapsed = time.perf_counter() - self._t_start
        rec = {
            "timesteps": int(self.num_timesteps),
            "elapsed_s": round(elapsed, 1),
            "strict_success_rate": round(sr, 4),
            "mean_max_progress": round(prog, 4),
            "mean_eval_reward": round(mrew, 2),
            "mean_success_steps": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        }
        self.history.append(rec)
        self.curve_path.write_text(json.dumps(self.history, indent=2) + "\n")

        # Prioritize strict SR, then official progress, then fast/high eval return
        score = (sr, prog, mrew)
        if self.num_timesteps == 0:
            self.model.save(str(self.best_dir / "step0_bc_model"))
            self.vec_norm.save(str(self.best_dir / "step0_bc_vecnormalize.pkl"))
        elif score >= self.best_online_score:
            self.best_online_score = score
            self.model.save(str(self.best_dir / "best_online_model"))
            self.vec_norm.save(str(self.best_dir / "best_online_vecnormalize.pkl"))

        if score >= self.best_score:
            self.best_score = score
            self.model.save(str(self.best_dir / "best_model"))
            self.vec_norm.save(str(self.best_dir / "best_vecnormalize.pkl"))
            marker = " *BEST*"
        else:
            marker = ""

        if self.verbose:
            fps = self.num_timesteps / max(elapsed, 1e-3)
            tts_str = f" tts={rec['mean_success_steps']/10:.1f}s" if rec["mean_success_steps"] else ""
            print(
                f"[{self.cfg.task_name} | PPO] step={self.num_timesteps:6d} "
                f"({fps:4.0f} fps, {elapsed:5.1f}s) | strict_SR={sr:5.1%} prog={prog:.3f} rew={mrew:6.1f}{tts_str}{marker}",
                flush=True,
            )
        return rec

    def _on_training_start(self) -> None:
        self._last_eval_step = 0
        if self.cfg.seed_episodes > 0 and self.cfg.critic_warmup_rollouts > 0:
            self._set_actor_grad(False)
        self._run_strict_eval()

    def _on_rollout_start(self) -> None:
        frac = min(1.0, self.num_timesteps / max(1, self.cfg.total_timesteps))
        prob = self.cfg.omnireset_start + (self.cfg.omnireset_end - self.cfg.omnireset_start) * frac
        self.training_env.env_method("set_omnireset_prob", prob)

    def _on_rollout_end(self) -> None:
        self._rollout_count += 1
        if self._actor_frozen and self._rollout_count > self.cfg.critic_warmup_rollouts:
            self._set_actor_grad(True)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step >= self.cfg.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_strict_eval()
        return True

    def _on_training_end(self) -> None:
        if self._actor_frozen:
            self._set_actor_grad(True)
        if self.num_timesteps > self._last_eval_step:
            self._run_strict_eval()
        self.eval_env.close()


def train_task(cfg: TrainConfig) -> dict[str, Any]:
    """Train warmstarted trust-region PPO + OmniReset on one ABC-130K task."""
    task_ckpt_dir = cfg.checkpoint_dir / cfg.task_name
    task_ckpt_dir.mkdir(parents=True, exist_ok=True)
    curve_path = cfg.log_dir / f"{cfg.task_name}.json"

    if cfg.n_envs > 1:
        raw_env = SubprocVecEnv(
            [_make_env_fn(cfg.task_name, i, cfg.seed, cfg.omnireset_start) for i in range(cfg.n_envs)],
            start_method="spawn",
        )
    else:
        raw_env = DummyVecEnv([_make_env_fn(cfg.task_name, 0, cfg.seed, cfg.omnireset_start)])

    vec_norm = FrozenObsVecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=20.0)

    model = PPO(
        "MlpPolicy",
        vec_norm,
        learning_rate=_linear_schedule(cfg.learning_rate, cfg.lr_end),
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=torch.nn.Tanh,
            log_std_init=cfg.log_std_init,
        ),
        seed=cfg.seed,
        device="cpu",
        verbose=0,
    )

    seed_stats: dict[str, Any] = {}
    if cfg.seed_episodes > 0:
        t_seed = time.perf_counter()
        bc_obs, bc_act, seed_stats = _collect_sim_teacher_data(cfg.task_name, cfg.seed_episodes, cfg.seed)
        bc_loss = _warmstart_ppo_actor_bc(model, vec_norm, bc_obs, bc_act, epochs=cfg.bc_warmstart_epochs)
        vec_norm.freeze_obs_rms = True  # Lock obs normalization stats so online PPO never drifts input scale!
        seed_stats["bc_mse_loss"] = round(bc_loss, 5)
        seed_stats["seed_wall_time_s"] = round(time.perf_counter() - t_seed, 1)
        print(
            f"[{cfg.task_name} | SIM-WARMSTART] {seed_stats['bc_transitions']} steps "
            f"(teacher SR={seed_stats['teacher_sr']:.0%}, prog={seed_stats['teacher_prog']:.2f}), "
            f"BC_MSE={bc_loss:.5f} ({seed_stats['seed_wall_time_s']}s)",
            flush=True,
        )

    cb = StrictEvalAndCriticWarmupCallback(cfg, vec_norm, task_ckpt_dir, curve_path, verbose=1)
    t0 = time.perf_counter()
    model.learn(total_timesteps=cfg.total_timesteps, callback=cb, progress_bar=False)
    total_s = time.perf_counter() - t0

    model.save(str(task_ckpt_dir / "final_model"))
    vec_norm.save(str(task_ckpt_dir / "final_vecnormalize.pkl"))
    vec_norm.close()

    best_rec = (
        max(
            cb.history,
            key=lambda r: (r["strict_success_rate"], r["mean_max_progress"], r["mean_eval_reward"]),
        )
        if cb.history
        else {}
    )

    online_hist = [h for h in cb.history if h["timesteps"] > 0]
    best_online_rec = (
        max(
            online_hist,
            key=lambda r: (r["strict_success_rate"], r["mean_max_progress"], r["mean_eval_reward"]),
        )
        if online_hist
        else {}
    )

    meta = {
        "task_name": cfg.task_name,
        "algo": "ppo",
        "seed_episodes": cfg.seed_episodes,
        "seed_stats": seed_stats,
        "total_timesteps": cfg.total_timesteps,
        "train_wall_time_s": round(total_s, 1),
        "step0_eval": cb.history[0] if cb.history else {},
        "best_online_eval": best_online_rec,
        "best_eval": best_rec,
        "checkpoint_dir": str(task_ckpt_dir),
        "curve_path": str(curve_path),
    }
    (task_ckpt_dir / "train_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
