# ABC-130K 5-Task MuJoCo RL Environments & Policy Quality Benchmark

End-to-end execution of the 3-stage critical path on **5 selected real-world ABC-130K tasks**:
1. **Task Choice & Analysis:** Audited all 201 tasks in [`XDOF/ABC-130k`](https://huggingface.co/datasets/XDOF/ABC-130k) and selected 5 rigid/contact-rich bimanual manipulation tasks with unambiguous official geometric evaluators and high RL upside over Behavior Cloning ([`docs/TASK_SELECTION_ANALYSIS.md`](docs/TASK_SELECTION_ANALYSIS.md)).
2. **Sim Environment Construction & Verification:** Built trajectory-aligned MuJoCo RL environments over [`amazon-far/abc`](https://github.com/amazon-far/abc)'s calibrated dual 6-DoF **i2rt YAM** station (6D real-data-calibrated damped-least-squares Jacobian IK → 14D 30 Hz YAM commands, 45D Markovian object-centric obs with `prev_action`, OmniReset diverse training resets, and verified real-to-sim tracking + Gymnasium compliance).
3. **RL Training & Policy Quality Evaluation:** Trained parallel **Warm-PPO + OmniReset** policies across all 5 tasks and benchmarked policy quality strictly from Mode-0 resets (`0%` OmniReset) on unseen held-out seeds + zero-shot full-clutter scaling vs. Random, Scripted Expert, and published `ABC-DiT-XL` BC baselines ([`outputs/EVAL_REPORT.md`](outputs/EVAL_REPORT.md)).

---

## The 5 Selected ABC-130K Tasks

| # | ABC-130K Task | Sim Env ID | Core Manipulation Skill |
| :-: | :--- | :--- | :--- |
| 1 | `put_the_plastic_bottles_in_the_bin` | `put_plastic_bottles_in_bin` | Bimanual cylindrical grasping + tapered-bin placement (calibrated on 16 real episodes) |
| 2 | `turn_the_mug_right_side_up` | `turn_mug_right_side_up` | Contact-rich 180° rotational mug flipping & upright set-down |
| 3 | `sort_the_legos_into_containers_by_color` | `sort_lego_blocks` | 3-bin color sorting with cross-table bimanual midline handoffs |
| 4 | `sort_the_screws_and_nuts_into_containers` | `sort_nuts_and_bolts` | Sub-centimeter precision grasping & 2-bin part separation |
| 5 | `sweep_away_the_paper_scraps_from_table` | `sweep_away_paper_scraps_from_table` | Multi-object tabletop clearing into a cylindrical garbage bin |

---

## Repository Layout

```text
├── docs/
│   └── TASK_SELECTION_ANALYSIS.md   # Step 1: 201-task ABC-130K audit & 5-task rationale
├── src/abc_rl/
│   ├── kinematics.py                # Exact YAM MuJoCo FK & damped-least-squares Jacobian IK
│   ├── trajectory_alignment.py      # Real-to-Sim 30 Hz open-loop replay & RMSE verifier
│   ├── task_adapters.py             # Per-task target selection, monotonic rewards, OmniReset
│   ├── rl_env.py                    # Unified 45D-obs 6D-IK Gymnasium env over abc_sim
│   ├── baselines.py                 # Random & observation-only ScriptedExpert baselines
│   ├── train_rl.py                  # Parallel Warm-PPO + OmniReset trainer
│   └── eval_suite.py                # Multi-metric strict Mode-0 policy quality eval & video renderer
├── scripts/
│   ├── setup_abc.sh                 # Reproducible upstream amazon-far/abc + 5-task asset bootstrap
│   ├── verify_envs.py               # Step 2: Gymnasium, OmniReset, FPS & solvability verifier
│   ├── run_alignment.py             # Step 2: 16-episode real ABC-130K trajectory alignment check
│   ├── train_all.py                 # Step 3: Train Warm-PPO + OmniReset on all 5 tasks
│   └── eval_all.py                  # Step 3: Run 20-seed + full-clutter eval, charts, videos & report
├── checkpoints/                     # Best strict-eval checkpoints & VecNormalize stats per task
└── outputs/
    ├── alignment_report.json        # Real-to-sim 30 Hz open-loop alignment metrics
    ├── env_verification.json        # 5-task Gymnasium & solvability verification results
    ├── learning_curves/             # Per-task strict Mode-0 training curves
    ├── eval_summary.json            # Held-out standard & zero-shot clutter eval telemetry
    ├── EVAL_REPORT.md               # Markdown policy quality report across all 5 tasks
    ├── plots/                       # Benchmark comparison & learning curve charts
    └── videos/                      # 3-camera [Left Wrist | Top | Right Wrist] policy rollouts
```

---

## Reproduction Commands

```bash
# 0. Bootstrap upstream amazon-far/abc, Python 3.12 venv, 5-task assets, and real preview slice
bash scripts/setup_abc.sh

# 1. Verify all 5 RL environments and real-to-sim trajectory alignment
PYTHONPATH=src:abc .venv/bin/python scripts/verify_envs.py
PYTHONPATH=src:abc .venv/bin/python scripts/run_alignment.py

# 2. Train Warm-PPO + OmniReset policies across all 5 tasks
PYTHONPATH=src:abc .venv/bin/python scripts/train_all.py --timesteps 98304 --seed-episodes 40 --n-envs 8

# 3. Run episode-parallel policy-quality evaluation suite (held-out seeds + full-clutter + videos + plots)
PYTHONPATH=src:abc .venv/bin/python scripts/eval_all.py --n-standard 20 --n-clutter 10 --workers 8
```
