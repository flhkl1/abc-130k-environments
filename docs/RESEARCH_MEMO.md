# Research Memo: Sim-to-Real Environment Fidelity for ABC-130K (`put_the_plastic_bottles_in_the_bin`)

**Scope & Task Choice.** We built and validated a MuJoCo Gymnasium environment (`ABCBottlesEnv`) for the **ABC-130K** (`arXiv:2606.27375`) bimanual 6-DoF **i2rt YAM** task `put_the_plastic_bottles_in_the_bin`. We chose this task for its real-data scale (**3,847** real `put` + **437** sister `throw` episodes), reproducible 8-episode preview slice (4 `real_put`, 2 `real_throw`, 2 `sim_put`), rigid-body tractability (**2,131 steps/s** CPU physics, `71×` real-time), and exact geometric containment predicate (`evaluate_bottles_in_bin()`, `6/6` edge-case unit tests; scripted pick-and-place verified `0 → 1` with `103` pinch steps and `30.9 cm` lift).

---

## Core Empirical Discovery (Phase 3 Open-Loop Replay & Train-Only SysID)

We replayed all 8 episodes open-loop through the full scene (exact 14-DoF schema, `100.0%` joint-limit coverage across `67,928` real samples) and fit a compact 7D controller/timing parameter vector **strictly on the 4 `real_train` episodes**, evaluating full-length on the **2 Held-Out Real Val episodes** (`episode_c23c6368`, `episode_63d58f2b`; `843` transitions):

- **Large Generalizing Tracking Gains:** Replacing `abc_sim` defaults (`29.41 Hz`, `kp_wrist=[20, 10, 10]`, `kv_wrist=[0.5, 1.0, 1.0]`, `gravcomp=1.0`) with exact `30.00 Hz` and calibrated parameters (`action_delay=0.177`, `lpf_alpha=0.665`, `kp_prox=44.38`, `kv_prox=2.83`, `kp_wrist=8.22`, `kv_wrist=1.17`, `gravcomp=0.944`) cut **Held-Out Real Val arm RMSE by -38.2%** (`0.0401 rad / 2.29°` → **`0.0248 rad / 1.42°`**), FK EE position RMSE by **-21.3%** (`40.67 → 32.00 mm`), and orientation RMSE by **-26.4%** (`6.59° → 4.85°`), lifting our 4-dimension Environment Quality Scorecard ([results/environment_quality_scorecard.md](../results/environment_quality_scorecard.md)) from **90.96 → 95.08 / 100 (`WARN`)**.
- **Where the Dynamics Gap Lives:**
  - Wrist DM4310 joints (`j4–j6`) dropped **-50.6% (`j4`), -57.5% (`j5`), and -69.9% (`j6`)** once overly stiff/underdamped `j4 (kp=20, kv=0.5)` was corrected.
  - Sim-vs-real phase lag fell from **+33.3 ms (`+1` tick) → 0.0 ms**.
  - `arm_gravcomp = 0.9443` captured **~5.6% uncompensated real gravity sag**.
- **Contact-Free vs. Contact-Corrupted Residual:** Excluding incidental bin-wall hits caused by unknown real bin poses, calibrated arm RMSE drops to **`0.0145 rad` (`0.83°`)** on `c23c6368` (**45** bin hits) and **`0.0175 rad` (`1.00°`)** on `63d58f2b` (**90** bin hits). Free-space gripper tracking is tight (`0.0355 norm` / `3.37 mm`), while closing commands (`a < 0.3`) retain a **`+0.3605 norm` (`+34.2 mm`)** `real − sim` pinch stall — the signature of an unmeasured bottle blocking real fingers while sim closes in empty air.

---

## The Most Interesting Mismatch & Research Question for Discussion

Large real teleop datasets like ABC-130K provide clean 30 Hz proprioception and 3 calibrated RealSense D405 RGB streams, but **zero 6-DoF object poses or contact forces**. Our validation exposes a sharp **epistemic split**:
1. **Measured robot dynamics** can be calibrated offline from teleop logs alone to **<1.5°** (`~0.8°–1.0°` contact-free), eliminating wrist overshoot, phase lag, and gravity sag.
2. **Unmeasured object/contact state** remains invisible to open-loop replay — manifesting as `+34 mm` gripper pinch blockage and `45–90` phantom bin-wall collisions — and limits FK EE validation (`32.0 mm`, `WARN`) even when free-space joint dynamics are accurate.

> **Research Question for Collaborator:** *Can we pair minimal 6-DoF bottle/bin pose extraction (e.g., FoundationPose or lightweight AprilTag/keypoint tracking) from ABC-130K's already-recorded D405 RGB streams with our 7D wrist-lag/gravity-sag SysID to convert open-loop teleop trajectories into closed-loop, contact-validated RL environments — and in physical YAM trials, how much zero-shot sim-to-real lift comes from offline wrist-lag/gravity-sag calibration alone versus object-contact calibration?*

---

## Minimal Next Experiment & RL Handoff

1. **Offline (1–2 days, no hardware):** Run FoundationPose / 2D-to-3D tabletop back-projection on `episode_c23c6368` and `episode_63d58f2b` to initialize sim bin and bottle poses, then re-run `scripts/replay_and_validate.py` to test whether the `45–90` incidental bin hits and `+0.36` pinch blockage collapse simultaneously.
2. **RL Handoff & Hardware Gate:** Launch the privileged-teacher → 3-camera student curriculum and replay-anchored DR recipe specified in [docs/RL_HANDOFF_DESIGN.md](RL_HANDOFF_DESIGN.md), ablating *Baseline XML* vs. *Calibrated SysID* under the 4-stage physical YAM safety protocol (no real transfer is claimed prior to physical evaluation).
