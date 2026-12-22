# Phase 1: Contact-Anchored Open-Loop Object-Interaction Replay Audit

> **Epistemic Scope:** Evaluated strictly on local `data/episodes/*/states_actions.bin` (no physical YAM hardware, no RGB object tracking yet). Initial bottle/bin poses for each grasp cycle are reconstructed purely from recorded grasp/release kinematics; all rollout transitions are replayed **strictly open-loop** from recorded actions without feedback. This audits *local contact/transition credibility*, **not** full zero-shot sim-to-real transfer.

- **Extracted Tabletop Grasp-Lift-Release Cycles:** `17` real (`real_put`, `10` held-out val) + `5` sim reference (`sim_put`)
- **Total Runtime:** `18.6 s`
- **Artifacts:** [object_interaction_audit.json](file:///Users/jack/Desktop/abc-130k-environments/results/object_interaction_audit.json) · [object_interaction_audit.png](file:///Users/jack/Desktop/abc-130k-environments/results/object_interaction_audit.png)

## 1. Main Open-Loop Object-Interaction Results (Real Put vs. Sim Put)

| Condition | Split | Pinch Captured | Retained to Release | Lifted ≥8 cm | Delivered to Release Zone | Mean Max Lift (m) | Gripper-Stall RMSE (mm) | Stall Bias `real-sim` (mm) | Loaded vs Unloaded Arm RMSE (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default XML Layout (θ*, No Obj Match) | real_put (17) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.000` | `30.75` | `+11.34` | `1.37° / 1.18°` |
| Default XML Layout (θ*, No Obj Match) | real_val (10) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.000` | `33.88` | `+13.69` | `1.28° / 1.22°` |
| Default XML Layout (θ*, No Obj Match) | sim_put (5) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.000` | `46.85` | `+45.34` | `1.50° / 1.19°` |
| Baseline XML (29.41 Hz, r=27 mm) | real_put (17) | `70.6%` | `52.9%` | `70.6%` | `52.9%` | `0.314` | `13.44` | `+11.67` | `2.20° / 1.55°` |
| Baseline XML (29.41 Hz, r=27 mm) | real_val (10) | `70.0%` | `60.0%` | `70.0%` | `60.0%` | `0.326` | `12.87` | `+10.74` | `2.31° / 1.63°` |
| Baseline XML (29.41 Hz, r=27 mm) | sim_put (5) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.411` | `8.41` | `-2.92` | `0.59° / 0.57°` |
| Calibrated θ* (30.00 Hz, r=27 mm) | real_put (17) | `70.6%` | `64.7%` | `70.6%` | `64.7%` | `0.309` | `12.23` | `+9.99` | `0.83° / 0.79°` |
| Calibrated θ* (30.00 Hz, r=27 mm) | real_val (10) | `70.0%` | `70.0%` | `70.0%` | `70.0%` | `0.303` | `13.40` | `+10.49` | `0.83° / 0.86°` |
| Calibrated θ* (30.00 Hz, r=27 mm) | sim_put (5) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.395` | `8.45` | `-3.04` | `1.49° / 1.20°` |
| Calibrated θ* (30.00 Hz, Stall-Matched r) | real_put (17) | `82.3%` | `76.5%` | `82.3%` | `76.5%` | `0.355` | `8.13` | `+5.81` | `0.84° / 0.79°` |
| Calibrated θ* (30.00 Hz, Stall-Matched r) | real_val (10) | `80.0%` | `80.0%` | `80.0%` | `80.0%` | `0.339` | `10.31` | `+7.21` | `0.85° / 0.86°` |
| Calibrated θ* (30.00 Hz, Stall-Matched r) | sim_put (5) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.395` | `4.71` | `+0.31` | `1.50° / 1.22°` |
| Baseline XML (29.41 Hz, Stall-Matched r) | real_put (17) | `70.6%` | `52.9%` | `70.6%` | `52.9%` | `0.304` | `12.79` | `+10.34` | `2.21° / 1.55°` |
| Baseline XML (29.41 Hz, Stall-Matched r) | real_val (10) | `60.0%` | `50.0%` | `60.0%` | `50.0%` | `0.270` | `14.56` | `+12.24` | `2.31° / 1.63°` |
| Baseline XML (29.41 Hz, Stall-Matched r) | sim_put (5) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.413` | `4.18` | `+0.88` | `0.59° / 0.58°` |

## 2. Contact-Physics & Compliance Sensitivity Sweep (Calibrated θ*, Matched Radius, Real Put)

| Physics Perturbation | Pinch Captured | Retained to Release | Lifted ≥8 cm | Delivered to Release Zone | Gripper-Stall RMSE (mm) | Stall Bias `real-sim` (mm) | Loaded Arm RMSE (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal (m=15g, μ_b=1.0, kp_g=400) | `82.3%` | `76.5%` | `82.3%` | `76.5%` | `8.13` | `+5.81` | `0.84°` |
| Heavier bottle (m=50g) | `82.3%` | `82.3%` | `82.3%` | `82.3%` | `8.03` | `+5.59` | `0.82°` |
| Water-weighted bottle (m=120g) | `82.3%` | `76.5%` | `82.3%` | `76.5%` | `8.18` | `+5.70` | `0.83°` |
| Low bottle friction (μ_b=0.4) | `88.2%` | `88.2%` | `88.2%` | `88.2%` | `6.30` | `+3.95` | `0.82°` |
| Low finger+bottle friction (μ=0.4) | `82.3%` | `76.5%` | `76.5%` | `76.5%` | `9.39` | `+7.17` | `0.83°` |
| Softer gripper (kp_g=150, kv_g=8) | `82.3%` | `76.5%` | `76.5%` | `76.5%` | `10.03` | `+5.11` | `0.83°` |
| Compliant gripper (kp_g=60, kv_g=5) | `52.9%` | `41.2%` | `41.2%` | `41.2%` | `17.91` | `+9.68` | `0.84°` |

## 3. Initial Object Pose-Uncertainty Fragility Sweep (Calibrated θ*, Matched Radius)

| Initial Bottle XY Offset | Split | Pinch Captured | Lifted ≥8 cm | Delivered to Release Zone | Gripper-Stall RMSE (mm) |
|---|---|---:|---:|---:|---:|
| `±0.0 cm` (4 dirs) | real_put | `82.3%` | `82.3%` | `76.5%` | `8.13` |
| `±0.0 cm` (4 dirs) | sim_put | `100.0%` | `100.0%` | `100.0%` | `4.71` |
| `±1.0 cm` (4 dirs) | real_put | `79.4%` | `79.4%` | `75.0%` | `9.19` |
| `±1.0 cm` (4 dirs) | sim_put | `100.0%` | `100.0%` | `100.0%` | `4.50` |
| `±2.0 cm` (4 dirs) | real_put | `73.5%` | `73.5%` | `67.7%` | `11.96` |
| `±2.0 cm` (4 dirs) | sim_put | `95.0%` | `95.0%` | `90.0%` | `7.98` |
| `±3.0 cm` (4 dirs) | real_put | `58.8%` | `60.3%` | `52.9%` | `15.38` |
| `±3.0 cm` (4 dirs) | sim_put | `85.0%` | `85.0%` | `80.0%` | `10.88` |

## 4. Per-Cycle Diagnostic Breakdown (`calibrated_matched_r`, Real Put)

| Cycle ID | Split | Real Stall (mm) | Sim Stall (mm) | Stall RMSE (mm) | Pinch | Retained | Max Lift / Real dZ (m) | Delivered (≤12cm) | Loaded Arm RMSE (°) |
|---|---|---:|---:|---:|:---:|:---:|---:|:---:|---:|
| `65b9_L1_92` | train | `60.7` | `59.2` | `1.7` | YES | YES | `0.436 / 0.384` | YES | `0.85°` |
| `65b9_L2_170` | train | `57.6` | `43.2` | `14.8` | NO | NO | `0.000 / 0.441` | NO | `0.94°` |
| `65b9_L3_316` | train | `52.3` | `51.2` | `1.2` | YES | YES | `0.395 / 0.362` | YES | `1.25°` |
| `65b9_R1_38` | train | `57.4` | `56.8` | `2.2` | YES | YES | `0.494 / 0.443` | YES | `0.53°` |
| `65b9_R2_243` | train | `66.3` | `66.6` | `0.5` | YES | YES | `0.431 / 0.372` | YES | `0.64°` |
| `1822_R1_81` | train | `54.9` | `46.0` | `13.1` | YES | NO | `0.459 / 0.309` | NO | `0.59°` |
| `1822_R2_213` | train | `61.2` | `59.7` | `1.5` | YES | YES | `0.438 / 0.324` | YES | `1.04°` |
| `c23c*_L1_224` | val | `72.6` | `67.6` | `5.7` | YES | YES | `0.382 / 0.350` | YES | `0.68°` |
| `c23c*_R1_37` | val | `62.0` | `43.2` | `19.0` | YES | YES | `0.391 / 0.373` | YES | `0.91°` |
| `c23c*_R2_165` | val | `54.1` | `36.8` | `17.1` | NO | NO | `0.001 / 0.418` | NO | `0.76°` |
| `c23c*_R3_304` | val | `64.6` | `63.6` | `1.1` | YES | YES | `0.446 / 0.414` | YES | `0.51°` |
| `63d5*_L1_51` | val | `60.6` | `59.3` | `3.3` | YES | YES | `0.448 / 0.388` | YES | `0.87°` |
| `63d5*_L2_164` | val | `50.2` | `49.3` | `4.8` | YES | YES | `0.449 / 0.383` | YES | `0.81°` |
| `63d5*_L3_294` | val | `57.9` | `53.2` | `5.0` | YES | YES | `0.438 / 0.341` | YES | `1.03°` |
| `63d5*_L4_450` | val | `52.0` | `6.1` | `41.3` | NO | NO | `0.000 / 0.327` | NO | `0.96°` |
| `63d5*_R1_113` | val | `60.3` | `59.3` | `2.7` | YES | YES | `0.416 / 0.367` | YES | `0.89°` |
| `63d5*_R2_222` | val | `57.1` | `56.4` | `3.2` | YES | YES | `0.416 / 0.384` | YES | `1.04°` |

## 5. Honest Interpretation & Exact Missing Data / Hardware Access

- **Object-interaction replay collapses the Gate-1 gripper contact blind spot:** On the `17` real tabletop pick-and-drop cycles, reconstructing initial bottle placement turns open-loop pinch capture from **`0.0%` → `70.6%`** (`r=27 mm`) and **`82.3%`** (stall-matched radius), while dropping gripper-stall RMSE from **`30.7 mm` → `12.2 mm`** (`r=27 mm`) / **`8.1 mm`** (stall-matched).
- **Baseline XML vs. Calibrated θ* causal effect:** On fixed XML `r=27 mm`, calibrated θ* achieves **`70.6%` pinch / `70.6%` lifted / `64.7%` delivered** (`0.83°` loaded arm RMSE) vs. Baseline XML's **`70.6%` pinch / `70.6%` lifted / `52.9%` delivered** (`2.20°` loaded arm RMSE).
- **Exact Missing Data & Hardware Access (Blocks Stronger Fidelity Claims):**
  1. **3-Camera RGB Videos & Ground-Truth Initial Object Poses (`bottles_in_bin_preview.tar`):** Needed to initialize object poses from vision (e.g., FoundationPose / tabletop segmentation) instead of inferring grasp location from future robot kinematics, and to load `initial_qpos.npy` (44D) on `sim_put` episodes for zero-assumption full-episode contact replay.
  2. **Real Trajectories for the Other 4 Tasks (`lego_sorting`, `dishrack`, `mug_flip`, `sweep`):** Currently `data/episodes/` contains only bottle episodes (`real_put`, `real_throw`, `sim_put`). While robot motor parameters transfer across tasks, **object-interaction fidelity is completely untested on the other 4 tasks** (especially thin plate slot-insertion, mug flipping, and brush-dustpan sweeping).
  3. **Motor Current / Torque & Tactile/Force Logs:** Without real actuator torque or finger force readings, gripper squeeze compliance vs. bottle crushability (`PET wall deformation` under `kp_grip`) cannot be uniquely separated from object diameter.
  4. **Physical i2rt YAM Hardware (True Gate 3):** Required to measure closed-loop policy-ranking correlation (Spearman ρ, Pearson r, SIMPLER MMRV) across weak-to-strong RL checkpoints and verify zero-shot or fine-tuned real transfer.

![Object-Interaction Replay Audit](file:///Users/jack/Desktop/abc-130k-environments/results/object_interaction_audit.png)
