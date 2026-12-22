# Environment Quality Scorecard: `ABCBottlesEnv-v0`

- **Task**: `put_the_plastic_bottles_in_the_bin`
- **Dataset**: `ABC-130K (i2rt YAM bimanual slice, 6 real + 2 sim episodes)`
- **Rubric Version**: `1.0.0`
- **Generated (UTC)**: `2026-12-21T11:53:39Z`
- **Overall Score**: **95.1 / 100.0** (`WARN`)

## 1. Dimension Summary

| Dimension | Weight | Score (/100) | Status | Summary |
| :--- | :---: | :---: | :---: | :--- |
| 1. Schema & Control-Semantics Fidelity | 0.25 | 100.0 | **PASS** | Schema & control interface (14 DoF, 30.0 Hz, absolute_joint_position_targets) — PASS. Condition: Calibrated (30.0 Hz + Train-Only 7D Controller SysID). |
| 2. Kinematic & Dynamic Action-Replay Consistency | 0.35 | 88.0 | **WARN** | Replayed 2 ep (843 steps): arm RMSE=0.0248 rad, EE pos RMSE=32.0 mm, gripper RMSE=0.1475. Evaluated strictly on Held-Out Real Val split (2 episodes, 843 transitions). |
| 3. Task-Geometry & Predicate Sufficiency | 0.20 | 96.5 | **WARN** | Task geometry & predicate (stable, predicate=yes, grasp-place=verified). Scripted pick-and-place verified 0->1 with 103 pinch steps. |
| 4. RL-Readiness & Sim-to-Real Transfer Leverage | 0.20 | 100.0 | **PASS** | RL readiness (Gymnasium=yes, speed=2131.3 steps/s, DR-hook=yes). RGB render skipped (CGLError: invalid pixel format) |

## 2. Quantitative Check Breakdown

### 1. Schema & Control-Semantics Fidelity (`PASS`, 100.0/100)

| Check | Measured Value | Pass Target | Warn Target | Observability | Status | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| DoF count exact match | True | True | True | `MEASURED_IN_DATASET` | **PASS** | actual=14, expected=14 |
| DoF ordering verified (L_j1..6, L_g, R_j1..6, R_g) | True | True | True | `MEASURED_IN_DATASET` | **PASS** | Must match states_actions.bin 14D layout exactly. |
| Units & gripper mapping verified | True | True | True | `MEASURED_IN_DATASET` | **PASS** | Arm joints in radians; gripper [0,1] -> [0, 0.0475] m finger slide (GRIPPER_MAX_OPEN). |
| Action semantics verified | True | True | True | `MEASURED_IN_DATASET` | **PASS** | Declared semantics: absolute_joint_position_targets |
| Kinematic frame conventions verified | True | True | True | `DERIVED_FROM_MODEL` | **PASS** | Base frames, joint axes, and left/right arm symmetry. |
| Control rate relative error | 0.0000 ratio | <= 0.025 ratio | <= 0.05 ratio | `MEASURED_IN_DATASET` | **PASS** | sim=30.00 Hz vs dataset=30.00 Hz (20 substeps/tick) |
| Dataset joint-limit coverage in sim | 1.000 frac | >= 0.995 frac | >= 0.95 frac | `MEASURED_IN_DATASET` | **PASS** | Fraction of real dataset joint samples strictly inside MuJoCo joint limits. |

### 2. Kinematic & Dynamic Action-Replay Consistency (`WARN`, 88.0/100)

| Check | Measured Value | Pass Target | Warn Target | Observability | Status | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Open-loop arm joint RMSE (12-DoF) | 0.0248 rad | <= 0.05 rad | <= 0.12 rad | `MEASURED_IN_DATASET` | **PASS** | n_ep=2, n_steps=843, p95=0.0399 rad |
| FK end-effector position RMSE (L/R) | 0.0320 m | <= 0.02 m | <= 0.045 m | `DERIVED_FROM_MODEL` | **WARN** | p95=0.0745 m |
| FK end-effector orientation RMSE (L/R) | 0.0847 rad | <= 0.1 rad | <= 0.25 rad | `DERIVED_FROM_MODEL` | **PASS** | Geodesic SO(3) angle error between real-FK and sim-FK wrist/grasp frames. |
| Gripper aperture RMSE (normalized) | 0.0355 norm | <= 0.05 norm | <= 0.12 norm | `MEASURED_IN_DATASET` | **PASS** | Free-space (unobstructed) RMSE; full-ep RMSE=0.1475 includes unmeasured bottle-grasp blockage. |
| Sim-vs-real phase lag | 0.0000 steps | <= 1 steps | <= 2.5 steps | `MEASURED_IN_DATASET` | **PASS** | lag-comp arm RMSE=0.0248 rad |

**Identified Gaps:**
- FK end-effector position RMSE (L/R): WARN (0.0320 m)

### 3. Task-Geometry & Predicate Sufficiency (`WARN`, 96.5/100)

| Check | Measured Value | Pass Target | Warn Target | Observability | Status | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Contact physics stability (no NaN / blow-up) | True | True | True | `UNMEASURED_IN_REAL` | **PASS** | Verified in MuJoCo across bottle-table, bottle-finger, and bottle-bin contacts. |
| Bottle resting settling drift | 0.0030 m | <= 0.005 m | <= 0.02 m | `UNMEASURED_IN_REAL` | **PASS** | Max bottle COM displacement during zero-action settling sanity check. |
| Scripted grasp-lift-place feasibility verified | True | True | True | `UNMEASURED_IN_REAL` | **PASS** | Confirms task is physically solvable with YAM collision geometry and finger friction. |
| Unambiguous geometric success predicate implemented | True | True | True | `UNMEASURED_IN_REAL` | **PASS** | Geometric containment check (e.g., BottlesInBinEvaluator) using bin-frame bounds + settling. |
| Success predicate edge cases unit-tested | True | True | Optional | `UNMEASURED_IN_REAL` | **PASS** | Covers inside bin, rim balancing, outside tipped, and displaced/tilted bin. |
| Randomized reset distribution implemented | True | True | Optional | `UNMEASURED_IN_REAL` | **PASS** | Collision-free randomized bottle positions/orientations + bin placement jitter. |
| Reset workspace coverage score | 0.7500 frac | >= 0.8 frac | >= 0.5 frac | `UNMEASURED_IN_REAL` | **WARN** | Fraction of reachable tabletop workspace & bottle orientation modes covered. |
| Unmeasured real states explicitly audited | True | True | True | `UNMEASURED_IN_REAL` | **PASS** | 9 state variables audited with minimal instrumentation. |

**Identified Gaps:**
- Real 6-DoF bottle & bin trajectories are absent in ABC-130K; contact fidelity is verified in sim only.
- Reset workspace coverage score: WARN (0.7500 frac)

**Actionable Recommendations:**
- Collect minimal real validation telemetry (top-camera checkerboard extrinsics + bottle weights) before closed-loop transfer.

### 4. RL-Readiness & Sim-to-Real Transfer Leverage (`PASS`, 100.0/100)

| Check | Measured Value | Pass Target | Warn Target | Observability | Status | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Gymnasium API compliance (reset/step/spaces) | True | True | True | `DERIVED_FROM_MODEL` | **PASS** | Verified observation/action spaces, truncated/terminated semantics, info dict. |
| Headless physics stepping throughput | 2131.3 steps/s | >= 100 steps/s | >= 30 steps/s | `DERIVED_FROM_MODEL` | **PASS** | Single-env 30 Hz control steps/s on CPU. |
| Deterministic seeding verified | True | True | Optional | `DERIVED_FROM_MODEL` | **PASS** | Same seed produces bit-identical resets and trajectories. |
| Dense + sparse reward alignment | True | True | True | `UNMEASURED_IN_REAL` | **PASS** | Staged shaping aligns monotonically with terminal BottlesInBinEvaluator without reward hacking. |
| Domain randomization interface available | True | True | Optional | `UNMEASURED_IN_REAL` | **PASS** | Supports per-episode randomization of PD gains, delay, friction, mass, and layout. |
| DR parameterized by measured replay error modes | True | True | Optional | `MEASURED_IN_DATASET` | **PASS** | DR bounds derived from replay phase lag, joint RMSE, and observability audit. |
| Transfer-claim epistemic guard | True | True | True | `UNMEASURED_IN_REAL` | **PASS** | Real transfer is NOT claimed without hardware testing. |

**Identified Gaps:**
- Closed-loop real hardware evaluation not yet run (expected prior to Phase 4 deployment).

**Actionable Recommendations:**
- Follow staged real-robot deployment protocol (replay dry-run -> zero-object -> 1-bottle -> 4-bottle).

## 3. Measured vs. Unmeasured State Observability Audit

| State Variable | Observability | Sim | Real | Validation Impact | Minimal Real Instrumentation |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Arm joint positions (12-DoF, rad) | `MEASURED_IN_DATASET` | Yes | Yes | Primary ground truth for open-loop action replay and joint-limit checks. | Already logged at 30 Hz in states_actions.bin. |
| Gripper aperture (2-DoF, normalized [0, 1]) | `MEASURED_IN_DATASET` | Yes | Yes | Validates finger stroke scaling, sign convention, and PD tracking. | Already logged; verify linear calibration against millimeter caliper at 0/50/100%. |
| Commanded joint/gripper targets (14-DoF, 30 Hz) | `MEASURED_IN_DATASET` | Yes | Yes | Drives deterministic open-loop replay; exposes real tracking lag vs sim PD. | Already logged; log actuator send/recv timestamps for sub-tick delay ID. |
| End-effector TCP / grasp-site 6-DoF pose | `DERIVED_FROM_MODEL` | Yes | No | Computed via MuJoCo FK on real vs sim joint trajectories; catches link-length/frame bugs. | Spot-check 3-5 static poses with checkerboard/AprilTag on wrist if kinematic bias suspected. |
| Joint velocities & motor torques (14-DoF) | `UNMEASURED_IN_REAL` | Yes | No | Prevents direct torque/friction/damping system ID; must infer PD mismatch from position lag. | Log Damiao DM4340/DM4310 motor velocity & current feedback during a 60 s chirp/step ID sweep. |
| Plastic bottle 6-DoF poses (up to 4 bottles) | `UNMEASURED_IN_REAL` | Yes | No | Open-loop replay cannot assert real bottle pick/drop contact fidelity; only kinematics/dynamics of robot are verified. | Calibrated top D405 RGB-D + lightweight 2D/3D bottle detector or AprilTag on cap for eval-time pose logging. |
| Orange bin 6-DoF pose & geometry | `UNMEASURED_IN_REAL` | Yes | No | Bin placement and sliding resistance are modeled from visual inspection rather than measured trajectory. | Tape fiducial / measure bin center (x, y) on table grid and weigh bin once with kitchen scale. |
| Bottle mass, residual liquid, crush compliance, & surface friction | `UNMEASURED_IN_REAL` | Yes | No | Rigid-body sim approximates thin-walled PET deformation; grasp force transfer requires DR and real check. | Weigh representative bottles (empty/crushed), measure slip angle on table, and run 1-bottle real grasp check. |
| Camera extrinsics & intrinsics (top/left/right D405) | `UNMEASURED_IN_REAL` | Yes | No | RGB frames exist in dataset, but sim-to-real visual alignment requires extrinsic/FOV calibration check. | Capture 1 checkerboard frame per camera (top, left, right) on known table pose + export RealSense intrinsics. |

## 4. Targeted Domain Randomization Parameterization (Replay-Driven)

| Parameter / Lever | Evidence Driver | Recommended Range | Priority | Rationale |
| :--- | :--- | :--- | :---: | :--- |
| `action_latency_ticks (30 Hz control buffer)` | Measured optimal phase lag = +0.00 steps (+0.0 ms) | Discrete delay in [0, 1] ticks (0–33 ms) + sub-tick jitter | **MEDIUM** | Compensates for real USB/CAN bus latency and teleop/controller pipeline lag between 30 Hz command issuance and observable joint response. |
| `actuator_kp, actuator_kv, joint_frictionloss` | Mean arm joint RMSE = 0.0248 rad; DM4340(j1-3)=0.0272 vs DM4310(j4-6)=0.0166 rad; lag-comp RMSE=0.0248 rad | kp [0.80, 1.20]x nominal, kv [0.75, 1.30]x nominal, frictionloss [0.05, 0.20] N·m | **MEDIUM** | Bridges lag-compensated tracking residual between MuJoCo implicit PD and real Damiao DM4340/DM4310 motor controller compliance and stiction. |
| `gripper_kp, finger_friction, aperture_offset` | Normalized gripper RMSE = 0.0355 (3.5% stroke) | gripper kp [0.75, 1.25]x, pad friction [2.5, 4.5], aperture bias +/- 0.02 norm | **MEDIUM** | Covers finger compliance under deformable PET bottle squeeze and stroke-calibration mismatch between normalized [0, 1] dataset commands and MuJoCo slide joints. |
| `bottle_mass, bottle_radius, bottle_table_friction` | UNMEASURED_IN_REAL (bottle 6-DoF, fill, crushability, and friction absent in ABC-130K) | mass [0.012, 0.080] kg (empty to ~10% liquid), radius [0.024, 0.033] m, sliding friction [0.4, 1.4] | **HIGH** | Prevents policy overfitting to 15 g rigid ideal cylinders when real bottles vary in diameter, denting, rolling resistance, and center-of-mass. |
| `bin_xy_jitter, table_height_offset, wrist_camera_extrinsics (for RGB distillation)` | FK EE pos RMSE = 32.0 mm + UNMEASURED bin/camera extrinsics | bin XY +/- 0.04 m, yaw +/- 15 deg, table Z +/- 0.005 m; cam pos +/- 1 cm / rot +/- 2 deg | **MEDIUM** | Absorbs uncalibrated table/bin shifts and residual EE positioning error so grasps and bin drops remain robust without real-time 6-DoF object tracking. |

## 5. Validation Scope & Sim-to-Real Caveat

> Open-loop action replay validates robot schema, kinematics (FK), and unloaded/teleop joint-tracking dynamics ONLY on measured proprioceptive channels. Because ABC-130K real episodes do not include 6-DoF bottle/bin ground truth, contact forces, or motor torques, passing this scorecard certifies RL-readiness and kinematic/dynamic fidelity in simulation, NOT zero-shot sim-to-real transfer. Closed-loop hardware transfer must be verified via staged physical robot trials.
