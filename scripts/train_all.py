"""Train PPO + OmniReset RL policies across all 5 ABC-130K MuJoCo tasks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "abc"))

from abc_rl.task_adapters import SUPPORTED_TASKS
from abc_rl.train_rl import TrainConfig, train_task


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO + OmniReset on ABC-130K tasks.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(SUPPORTED_TASKS),
        choices=list(SUPPORTED_TASKS),
        help="Subset of tasks to train.",
    )
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo", help="RL algorithm (default: ppo).")
    parser.add_argument("--timesteps", type=int, default=131_072, help="Online RL timesteps per task.")
    parser.add_argument("--seed-episodes", type=int, default=40, help="Autonomous sim-teacher warmstart episodes (0 = from scratch).")
    parser.add_argument("--n-envs", type=int, default=8, help="Parallel SubprocVecEnv workers.")
    parser.add_argument("--eval-freq", type=int, default=16_384, help="Strict eval frequency.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.perf_counter()
    summaries = {}
    for task in args.tasks:
        print(f"\n==================== TRAINING {task} [Warm-PPO] ({args.timesteps:,} online steps) ====================", flush=True)
        cfg = TrainConfig(
            task_name=task,
            algo=args.algo,
            total_timesteps=args.timesteps,
            seed_episodes=args.seed_episodes,
            n_envs=args.n_envs,
            eval_freq=args.eval_freq,
            seed=args.seed,
            checkpoint_dir=PROJECT_ROOT / "checkpoints",
            log_dir=PROJECT_ROOT / "outputs" / "learning_curves",
        )
        summaries[task] = train_task(cfg)

    out_path = PROJECT_ROOT / "outputs" / "train_all_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"\nAll {len(args.tasks)} task(s) trained in {time.perf_counter() - t_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
