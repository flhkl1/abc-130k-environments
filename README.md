# ABC-130K MuJoCo Simulation Environment (`put_the_plastic_bottles_in_the_bin`)

A MuJoCo + Gymnasium simulation environment, open-loop real-robot dynamics validator, 7D system-identification pipeline, and 4-dimension environment quality formalization built for the **ABC-130K** bimanual i2rt YAM dataset (`put_the_plastic_bottles_in_the_bin`).

> **Epistemic Disclaimer:** Open-loop action replay and system identification in this repository validate **robot schema, forward kinematics, and proprioceptive tracking dynamics** against real ABC-130K episodes. Because real ABC-130K episodes do not contain 6-DoF object poses, contact forces, or motor torques, **no real-robot RL policy transfer is claimed without physical hardware evaluation**. See [docs/RL_HANDOFF_DESIGN.md](docs/RL_HANDOFF_DESIGN.md#8-sim-to-real-evaluation-plan-staged-safety-protocol) for the required staged hardware validation protocol.

---

## Verified Citations & Licenses

- **ABC-130K Paper:** *ABC-130K* — [`arXiv:2606.27375`](https://arxiv.org/abs/2606.27375)
- **Project Website:** [https://abc.bot](https://abc.bot)
- **Dataset (Hugging Face):** [https://huggingface.co/datasets/XDOF/ABC-130k](https://huggingface.co/datasets/XDOF/ABC-130k)
- **Reference Codebase (`amazon-far/abc`):** [https://github.com/amazon-far/abc](https://github.com/amazon-far/abc) (Apache-2.0; see [THIRD_PARTY_ABC_LICENSE](THIRD_PARTY_ABC_LICENSE))
- **Public RRD Visualizer / Preview:** [https://public.rrd.store/abc-130k/](https://public.rrd.store/abc-130k/)
- **Robot Model (`i2rt_yam`):** [https://github.com/google-deepmind/mujoco_menagerie/tree/main/i2rt_yam](https://github.com/google-deepmind/mujoco_menagerie/tree/main/i2rt_yam) (MIT License, Copyright (c) 2025 i2rt robotics; see [assets/i2rt_yam/LICENSE](assets/i2rt_yam/LICENSE))
- **This Repository:** Apache-2.0 (see [pyproject.toml](pyproject.toml))

---

## Phase 1 Task Selection Rationale

We selected **`put_the_plastic_bottles_in_the_bin`** on the bimanual 6-DoF **i2rt YAM** station for four reasons:

1. **Data Scale & Sister-Task Synergy:** Large real teleoperation corpus (**3,847** real `put_the_plastic_bottles_in_the_bin` episodes, plus **437** related `throw_the_plastic_bottles_in_the_bin` episodes sharing the same hardware and task semantics).
2. **Public Preview Accessibility:** An immediately downloadable 8-episode public preview slice (4 `real_put`, 2 `real_throw`, 2 `sim_put` reference episodes) enables reproducible, lightweight local validation without downloading multi-terabyte shards.
3. **Rigid-Body Tractability:** Plastic bottles and a dodecagonal bin are well-modeled in MuJoCo rigid-body contact physics (unlike cloth folding or cable routing), allowing fast headless RL stepping (**2,131 steps/s**, `71×` real-time on CPU).
4. **Unambiguous Geometric Success Predicate:** Task completion reduces to an exact geometric containment check inside the upright bin (`ABCBottlesEnv.evaluate_bottles_in_bin()`), avoiding brittle heuristic or VLM-only success labels.

---

## Repository Structure

```text
.
├── env/
│   ├── abc_bottles_env.py          # Gymnasium env (14-DoF YAM, SimPhysicsConfig, FK, rewards, predicate)
│   ├── formalization.py            # Executable 4-dimension Environment Quality Rubric & DR recommender
│   └── models/
│       └── yam_bottles_scene.xml   # Bimanual YAM + table + 4 plastic bottles + dodecagonal bin MJCF
├── scripts/
│   ├── download_slice.py           # Reproducible downloader/verifier for YAM assets & 8-ep preview slice
│   ├── analyze_real_dynamics.py    # Real vs. sim lag, velocity, gravity sag, and gripper diagnostics
│   └── replay_and_validate.py      # Phase 3 open-loop replay, train-only 7D SysID, smoke tests, scorecard
├── docs/
│   ├── RESEARCH_MEMO.md            # One-page empirical findings & collaborator research question
│   └── RL_HANDOFF_DESIGN.md        # Phase 4 RL observations, actions, rewards, DR, & staged real eval plan
├── results/
│   ├── validation_table.md         # Full Phase 3 split-level, per-episode, per-joint, & SysID tables
│   ├── validation_metrics.json     # Machine-readable Phase 3 metrics & smoke-test outputs
│   ├── environment_quality_scorecard.md   # Executable 4-dimension quality scorecard (95.1 / 100, WARN)
│   ├── environment_quality_scorecard.json # Machine-readable scorecard
│   ├── real_dynamics_analysis.json # Real vs. sim command-to-state dynamics report
│   ├── validation_comparison.png   # Baseline vs. Calibrated per-episode & per-joint comparison plot
│   └── validation_timeseries.png   # Held-out episode (63d58f2b) joint & gripper replay time series
├── data/episodes/                  # Extracted 8-episode ABC-130K benchmark slice (states_actions.bin)
├── assets/i2rt_yam/                # Extracted i2rt YAM STL meshes & MIT license
└── pyproject.toml                  # Python >= 3.10 dependencies
```

---

## Quickstart & Exact Reproduction Commands

### 1. Environment Setup (`uv`)

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -e .
```

### 2. Download (or Verify) the Robot Assets & 8-Episode Preview Slice

```bash
# Download YAM STL assets + 8-episode preview slice into assets/ and data/episodes/
python scripts/download_slice.py

# Or verify an already-populated local checkout
python scripts/download_slice.py --verify-only
```

### 3. Run Real-vs-Sim Dynamics Diagnostics

```bash
python scripts/analyze_real_dynamics.py
```

Writes [results/real_dynamics_analysis.json](results/real_dynamics_analysis.json).

### 4. Run Phase 3 Replay, Train-Only 7D SysID, Smoke Tests, & Scorecard Generation

```bash
python scripts/replay_and_validate.py
```

Regenerates all Phase 3 artifacts in `results/` (~129 s on CPU):
- [results/validation_table.md](results/validation_table.md) & [results/validation_metrics.json](results/validation_metrics.json)
- [results/environment_quality_scorecard.md](results/environment_quality_scorecard.md) & [results/environment_quality_scorecard.json](results/environment_quality_scorecard.json)
- [results/validation_comparison.png](results/validation_comparison.png) & [results/validation_timeseries.png](results/validation_timeseries.png)

---

## Phase 3 Replay Validation Summary

All 8 episodes were replayed open-loop with the full scene intact (`sim_states[t+1]` vs `real_states[t+1]` for `action[t]`). A compact 7D controller/timing vector (`action_delay_steps=0.1774`, `action_lpf_alpha=0.6655`, `kp_prox=44.38`, `kv_prox=2.83`, `kp_wrist=8.22`, `kv_wrist=1.17`, `arm_gravcomp=0.9443`) + exact `30.00 Hz` stepping (`dt=1/600 s, dec=20`) was fit **strictly on the 4 `real_train` episodes** and evaluated full-length on all splits:

| Split (Episodes, Transitions) | Arm RMSE Base → Cal (rad / deg) | Δ Arm RMSE | FK EE Pos Base → Cal (mm) | FK EE Rot Base → Cal (deg) | Phase Lag Base → Cal (ms) | Gripper Open Base → Cal (norm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real Train** (4 ep, 4,003) | 0.0343 (1.97°) → **0.0241 (1.38°)** | **-29.8%** | 27.06 → **20.72** (-23.4%) | 4.58° → **3.06°** (-33.2%) | +33.3 → **0.0** | 0.0400 → 0.0449 |
| **Held-Out Real Val** (2 ep, 843) | 0.0401 (2.29°) → **0.0248 (1.42°)** | **-38.2%** | 40.67 → **32.00** (-21.3%) | 6.59° → **4.85°** (-26.4%) | +33.3 → **0.0** | 0.0328 → 0.0355 |
| **Sim Reference (`sim_put`)** (2 ep, 1,592) | 0.0144 (0.82°) → **0.0396 (2.27°)** | +176.0% | 11.52 → **20.55** (+78.3%) | 1.84° → **4.60°** (+149.7%) | -33.3 → **-100.0** | 0.0203 → 0.0248 |

*Note:* `sim_put` logs post-step state at index `t` (baseline same-tick RMSE `0.0067 rad` / `0.38°`); calibrating toward real-hardware compliance intentionally slows sim relative to idealized `sim_put`. On Held-Out Real Val, wrist errors (`j4–j6`) drop **-50.6% to -69.9%**, phase lag drops **33.3 ms → 0.0 ms**, and contact-free arm RMSE reaches **0.0145 rad** (`episode_c23c6368`) / **0.0175 rad** (`episode_63d58f2b`). Full diagnostics and figures:
- Detailed tables: [results/validation_table.md](results/validation_table.md)
- Comparison plot: [results/validation_comparison.png](results/validation_comparison.png)
- Held-out replay time series (`episode_63d58f2b`): [results/validation_timeseries.png](results/validation_timeseries.png)
- Quality scorecard: [results/environment_quality_scorecard.md](results/environment_quality_scorecard.md)

### Verification Smoke Tests
- **Joint-limit coverage (all 6 real eps):** `67,928 / 67,928` (`100.00%`).
- **Bottle settling stability (3.0 s hold):** max CoM drift `3.00 mm` (`<= 5.0 mm`), zero NaNs.
- **Scripted pick-and-place (`bottle_1` → `bin_container`):** `PASS` (`num_in_bin: 0 → 1`, `103` bilateral pinch steps, max lift `30.9 cm`).
- **Success predicate edge cases:** `6/6` passed (default, inside bin, above rim, outside, tipped bin, all 4 in bin).
- **Headless physics throughput:** `2,131.3 steps/s` (`71.0×` real-time); deterministic seeding verified.

---

## Environment Quality Formalization (`env/formalization.py`)

[env/formalization.py](env/formalization.py) encodes an executable, weighted 4-dimension rubric with explicit observability labels (`MEASURED_IN_DATASET`, `DERIVED_FROM_MODEL`, `UNMEASURED_IN_REAL`) and automated replay-driven domain randomization recommendations:

| Dimension | Weight | Baseline Score | Calibrated Score | Status | What It Audits |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Schema & Control-Semantics Fidelity** | 0.25 | 98.3 | **100.0** | `PASS` | 14-DoF ordering, units/gripper scale, 30 Hz rate match, 100% joint-limit coverage |
| **2. Kinematic & Dynamic Action-Replay Consistency** | 0.35 | 81.1 | **88.0** | `WARN` | Held-out arm RMSE, FK EE pos/rot RMSE, free-space gripper RMSE, phase lag |
| **3. Task-Geometry & Predicate Sufficiency** | 0.20 | 96.5 | **96.5** | `WARN` | Settling stability, scripted grasp-place feasibility, predicate unit tests, observability audit |
| **4. RL-Readiness & Sim-to-Real Transfer Leverage** | 0.20 | 93.6 | **100.0** | `PASS` | Gymnasium compliance, 2,131 steps/s speed, determinism, DR hooks, epistemic transfer guard |
| **Overall Scorecard (Held-Out Real Val)** | **1.00** | **91.0 / 100** | **95.1 / 100** | **`WARN`** | `real_transfer_claimed=False`, `real_hardware_eval_completed=False` |

---

## Known Limitations & Documentation Pointers

- **Unmeasured Real Object & Contact State:** ABC-130K real episodes lack 6-DoF bottle/bin poses, contact forces, bottle fill/deformability, and motor torques. During open-loop replay, real grasps block the gripper at `+0.36 norm` (`+34.2 mm` on val) while the unobstructed sim gripper closes, and mismatched bin placement causes `45–90` incidental bin-wall hits per held-out episode.
- **Headless RGB Rendering on macOS Sandbox:** Offscreen OpenGL RGB benchmarking was skipped in this headless environment (`CGLError: invalid pixel format`); physics-only stepping runs at `2,131.3 steps/s`.
- **No Claimed Real-Robot RL Transfer:** All scores above certify **simulation fidelity and RL readiness**, not physical zero-shot transfer.
- **Next Reading:**
  - Concise empirical summary & collaborator discussion question: [docs/RESEARCH_MEMO.md](docs/RESEARCH_MEMO.md)
  - Full Phase 4 RL design, curriculum, targeted DR, and 4-stage hardware eval plan: [docs/RL_HANDOFF_DESIGN.md](docs/RL_HANDOFF_DESIGN.md)
