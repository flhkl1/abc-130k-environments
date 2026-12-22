# Phase 4 RL Handoff Design: Bimanual i2rt YAM `put_the_plastic_bottles_in_the_bin`

> **Epistemic Status & Scope:** This document specifies the downstream RL training, distillation, and hardware validation plan built on `ABCBottlesEnv` ([env/abc_bottles_env.py](../env/abc_bottles_env.py)) and audited by the 4-dimension sim-to-real rubric in [env/formalization.py](../env/formalization.py). **No zero-shot sim-to-real transfer is claimed prior to physical hardware execution.** All sim-to-real claims remain strictly gated behind the staged physical evaluation protocol in Section 8.

---

## 0. System & Phase 3 Validation Anchor

### Environment & Hardware Ground Truth
- **Robot:** Bimanual i2rt YAM (`left_arm` at `(0.2525, +0.31, 0.76)` m, `right_arm` at `(0.2525, -0.31, 0.76)` m on a `0.595 × 1.30 m` table at `z = 0.75 m`; 14 actuated DoF = 2 × 6 arm revolute joints + 2 × 1 parallel-jaw slide grippers with mirrored right fingers).
- **Actuator Stack (`env/models/yam_bottles_scene.xml`):**
  - Shoulder/elbow `joint1..3`: Damiao DM4340 (`kp = 40`, `kv = 2.5`, `armature = 0.032`, `forcerange = ±28 N·m`, `gravcomp = 1`).
  - Wrist `joint4..6`: Damiao DM4310 (`joint4: kp = 20, kv = 0.5`; `joint5..6: kp = 10, kv = 1.0`, `armature = 0.0018`, `forcerange = ±10 N·m`).
  - Grippers: slide joint `[-0.00205, 0.0475] m` (`GRIPPER_MAX_OPEN = 0.0475 m`, ~9.5 cm full opening), `kp = 400`, `kv = 14`, high-friction finger pads (`friction = 4.0`, `priority = 2`).
- **Task Objects:** 4 lightweight plastic bottles (`0.015 kg` each, body radius `0.027 m`, total length `~0.20 m`) and 1 dodecagonal orange bin (`0.42 kg`, apothem `0.12 m`, wall height `0.18 m`, initial pose `(0.70, 0.0, 0.76)` m).
- **Dataset Interface (`ABC-130K` slice):** 30 Hz causal alignment (`tick_ns = 33,333,333 ns`), `states_actions.bin` `float64 (T, 28)` = `[state_14d, action_14d]` with layout `[left_j1..6 (rad), left_grip ([0,1]), right_j1..6 (rad), right_grip ([0,1])]`, plus 3 RealSense D405 RGB cameras (`top`, `left`, `right`, `224×224`). **Real 6-DoF object poses, joint velocities, and motor torques are unmeasured in the dataset.**

### Phase 3 Validation Inputs (Anchored to Replay Diagnostics)

| Validation Metric (Measured in Phase 3, Held-Out Real Val Unless Noted) | Baseline Sim (Default XML, 29.41 Hz) | SysID-Calibrated Sim (30.00 Hz, Train-Only Fit) | Rubric Target (`PASS`) | Design Consequence for RL |
| :--- | :---: | :---: | :---: | :--- |
| Episodes / Transitions Replayed (Real Train / Held-Out Val / Sim Ref) | 4 train (4,003) / 2 val (843) / 2 sim (1,592) | 4 train (4,003) / 2 val (843) / 2 sim (1,592) | All real episodes | Strict train/val split establishes unbiased dynamics bounds |
| Open-Loop Arm Joint RMSE (12-DoF, pooled, Held-Out Val) | `0.0401 rad` (`2.29°`) | **`0.0248 rad` (`1.42°`)** (`-38.2%`; contact-free `0.0145–0.0175 rad`) | `<= 0.05 rad` | Anchors `arm_kp` / `arm_kv` / `gravcomp=0.944` & DR width |
| Lag-Compensated Arm Joint RMSE (pooled, Held-Out Val) | `0.0338 rad` (`1.94°`) | **`0.0248 rad` (`1.42°`)** (wrist `j4–j6` cut `-50.6%` to `-69.9%`) | `<= 0.05 rad` | Separates pure latency from DM4310 wrist PD mismatch |
| Optimal Sim-vs-Real Phase Lag (30 Hz steps, Held-Out Val) | `+1.0 step` (`+33.3 ms`) | **`0.0 steps` (`0.0 ms`)** (`action_delay=0.177`, `lpf_alpha=0.665`) | `<= 1.0 step` | Anchors `action_delay_steps` DR center (`0.18` ticks) & span |
| FK End-Effector Position RMSE (L/R pooled, Held-Out Val) | `40.67 mm` | **`32.00 mm`** (`-21.3%`; all-real `23.08 mm`) | `<= 20.0 mm` | Sets workspace / grasp tolerance & bin XY DR (`±40 mm`) |
| FK End-Effector Orientation RMSE (L/R pooled, Held-Out Val) | `0.1150 rad` (`6.59°`) | **`0.0847 rad` (`4.85°`)** (`-26.4%`) | `<= 0.10 rad` | Guides wrist orientation tolerance in shaping |
| Gripper Aperture RMSE — Free-Space / Full (norm, Held-Out Val) | `0.0328` / `0.1471` (`+0.371` close diff) | **`0.0355`** / `0.1475` (`+0.361` / `+34.2 mm` close diff) | `<= 0.05 norm` (free-space) | Separates gripper PD (`3.4 mm`) from unmeasured bottle blockage |
| Headless Physics Throughput (steps/s, 1 env, CPU) | `2,131.3 steps/s` (`71.0×` real-time) | `2,131.3 steps/s` (`71.0×` real-time; deterministic) | `>= 100 steps/s` | Supports 16–64 CPU workers (`>30k` steps/s vectorized) |
| Overall Environment Quality Scorecard (Held-Out Val, `/100`) | `90.96 / 100` (`WARN`) | **`95.08 / 100` (`WARN`)** (`Dim1=100, Dim2=88.0, Dim3=96.5, Dim4=100`) | `>= 80 / PASS` | Clears dynamics/RL gate; remaining `WARN` is unmeasured object state |

---

## 1. Observation Space: Privileged Teacher vs. Real-Deployable Student

Because ABC-130K real hardware provides **14D proprioception + 3× D405 RGB views** (and **no** 6-DoF bottle/bin state), we explicitly decouple fast physics-only RL iteration from real-robot deployability via a **Two-Stage Privileged Teacher -> Vision-Proprioception Student** architecture (also compatible with Asymmetric Actor-Critic during RL).

### 1.1 Stage A — Privileged State Space (Fast Headless RL Teacher)
Extends `ABCBottlesEnv.observation_space` (currently 49D) with bottle orientations, relative geometry, contact flags, and short action history (critical when `action_delay_steps > 0` makes the MDP non-Markovian without action history):

| Observation Group | Dim | Frame / Units | Real Availability | Purpose |
| :--- | :---: | :--- | :---: | :--- |
| `state` (arm joints + norm grippers) | `14` | rad, `[0, 1]` | **Measured** | Core proprioception matching `states_actions.bin` |
| `qvel` (arm + gripper velocities) | `14` | rad/s, norm/s | Finite-diff / motor | Velocity feedback for smooth damping |
| `prev_actions` (last `H = 4` commands) | `56` | 4 × 14D | **Measured** (policy buffer) | Restores Markov property under 1–4 tick latency |
| `tcp_left_pose`, `tcp_right_pose` | `18` | pos (3) + 6D rot (6) × 2 | Derived (FK) | Eliminates need to relearn kinematics from joints |
| `bottles_pose` (4 bottles) | `36` | pos (3) + 6D rot (6) × 4 | **Sim-only** | Full 6-DoF pose of lying/upright cylinders |
| `bottles_rel_to_tcps` & `bottles_rel_to_bin` | `36` | `3 × 4 × 3` (m) | **Sim-only** | Translation-invariant geometric features for fast credit assignment |
| `bin_pose` + `bin_upright` | `10` | pos (3) + 6D rot (6) + flag (1) | **Sim-only** | Tracks bin jitter & tilt |
| `grasp_contact_flags` + `in_bin_mask` | `12` | L/R pinch (4×2) + in-bin (4) | **Sim-only** | Crisp phase transitions (reach -> grasp -> transport -> release) |
| **Total Privileged Vector** | **`196`** | Normalized (`RunningMeanStd`) | Teacher / Critic only | Runs headless at peak MuJoCo CPU/GPU FPS |

### 1.2 Stage B — Real-Deployable Student Space (Teacher-Student Distillation)
Matches the exact runtime interface available on the physical YAM station:
- **RGB Streams (`3 × 224 × 224 × 3`):** `top` overhead D405 + `left` wrist D405 + `right` wrist D405 (encoded via frozen or LoRA-tuned pretrained vision backbone such as DINOv2-ViT-S/14 or ResNet-18 with spatial softmax, preserving fine bottle-edge localization).
- **Proprioception & Action History (`14 × 4 + 14 × 4 = 112D`):** 4-frame causal history (`133 ms` window) of measured 14D `state` and issued 14D `action` — matching the measured real lag horizon without requiring hardware velocity sensors.
- **Distillation Method:** Online DAgger / Behavior Cloning with teacher action supervision in randomized visual + physics domains (lighting, table albedo, bottle color/transparency jitter, camera extrinsic jitter `±1 cm / ±2°`), co-trained with the real ABC-130K episodes as an auxiliary BC regularizer to anchor visual features to real D405 imagery.

---

## 2. Action Space Design (Matched to YAM 30 Hz PD Interface)

The real YAM controller accepts **14D absolute joint position targets** at 30 Hz (`[left_j1..6, left_grip, right_j1..6, right_grip]`). We compare two policy parameterizations that both output legal absolute targets to `ABCBottlesEnv.step(action_14d)`:

| Option | Formulation | Pros | Cons | Recommended Use |
| :--- | :--- | :--- | :--- | :--- |
| **A. Direct Absolute Targets** | $a_t = \pi_\theta(o_t) \in [q_{\min}, q_{\max}]$ | 1:1 schema match with ABC-130K `action_14d`; trivial BC pretraining & offline replay compatibility. | Unbounded single-step jumps during early RL exploration can excite high torques / unstable contacts. | **BC / VLA base policy** & offline-to-online initialization. |
| **B. Bounded Delta-Around-Current (or Residual-Around-BC)** | Arm: $q^{\text{cmd}}_t = \text{clip}(q_t + \Delta_{\max} \cdot u^{\text{arm}}_t,\ q_{\min}, q_{\max})$<br>or $q^{\text{cmd}}_t = \text{clip}(a^{\text{BC}}_t + \Delta_{\text{res}} \cdot u^{\text{arm}}_t,\ q_{\min}, q_{\max})$<br>Gripper: direct absolute $g^{\text{cmd}}_t \in [0, 1]$ | Smooth, rate-limited exploration by construction; preserves hardware velocity envelope (`<= 2.0 rad/s`); ideal for residual RL over BC. | Pure delta around $q_t$ can drift under large tracking lag unless $\Delta_{\max}$ accounts for steady-state PD offset (`|a - q|`). | **Primary choice for RL training & residual fine-tuning.** |

### Concrete Action Parameterization for Phase 4
1. **Arm Joints (12D):** Bounded delta around the **previous commanded target** (or current BC reference $a^{\text{BC}}_t$ in residual mode), NOT raw $q_t$, to avoid lag-induced damping fights:
   $$a^{\text{arm}}_t = \text{clip}\!\left(a^{\text{arm}}_{t-1} + \Delta q_{\max} \odot u^{\text{arm}}_t,\ q_{\min},\ q_{\max}\right), \quad u^{\text{arm}}_t \in [-1, 1]^{12}$$
   with per-step bound $\Delta q_{\max} = 0.08\text{ rad/tick}$ ($\approx 2.4\text{ rad/s}$ at 30 Hz, safely encompassing the 99th-percentile real teleop velocity `~1.95 rad/s` while preventing violent sim-exploiting snaps).
2. **Grippers (2D):** Direct absolute normalized target $a^{\text{grip}}_t = \frac{1}{2}(u^{\text{grip}}_t + 1) \in [0, 1]$ (mapped linearly to `[0, 0.0475] m` via `GRIPPER_MAX_OPEN`), optionally binarized/sharpened during grasp phases so policies apply firm pinch force against ~5.4 cm bottles (`a_grip < 0.25` when holding).
3. **Hardware-Matched Command Filter:** Pass $a_t$ through the same `SimPhysicsConfig(action_delay_steps, action_lpf_alpha)` pipeline validated in Phase 3 so the policy learns to anticipate controller lag natively.

---

## 3. Reward Structure & Anti-Reward-Hacking Design

The reward combines **potential-based / staged dense shaping** (for sample-efficient bimanual pick-and-place learning) with a **dominant sparse terminal bonus** directly tied to `ABCBottlesEnv.evaluate_bottles_in_bin()` (our geometric `BottlesInBinEvaluator`):

$$r_t = r_{\text{reach}} + r_{\text{grasp/lift}} + r_{\text{transport}} + r_{\text{place}} + r_{\text{terminal}} - r_{\text{reg}}$$

| Term | Mathematical Form | Scale / Weight | Anti-Hacking Guardrail |
| :--- | :--- | :---: | :--- |
| **1. Reach (`r_reach`)** | $w_r \cdot \big(1 - \tanh(5.0 \cdot \min_{b \notin \mathcal{B},\, h \in \{L,R\}} \|p^{\text{tcp}}_h - p_b\|_2)\big)$ | `0.25` | Active only for unplaced bottles (`b not in bin`); capped below grasp bonus so arm never hovers forever. |
| **2. Bilateral Pinch & Lift (`r_grasp/lift`)** | $0.25\,\mathbb{I}[\text{pinch}] + 0.10\,\mathbb{I}[\text{touch} \wedge \neg\text{pinch}] + 0.35\,\text{clip}\!\big(\frac{z_b - z_{\text{table}} - 0.03}{0.16}, 0, 1\big)\,\mathbb{I}[\text{pinch}]$ | `0.0 – 0.60` | Uses `get_gripper_bottle_contacts()` **bilateral pinch** (`left_both_fingers` / `right_both_fingers`) — prevents rewarding bottle batting/flicking. Lift height requires active pinch. |
| **3. Bin-Targeted Transport (`r_transport`)** | $\frac{w_{\text{tr}}}{N} \sum_{b=1}^{N} \big(1 - \tanh(3.0 \cdot \|p^{\text{xy}}_b - p^{\text{xy}}_{\text{bin}}\|_2)\big) \cdot \mathbb{I}[z_b > z_{\text{table}} + 0.04 \vee b \in \mathcal{B}]$ | `0.50` | Gated on lift or containment (or discounted for sliding) to discourage pushing bottles into the bin wall without lifting over the `18 cm` rim. |
| **4. Per-Bottle Placement (`r_place`)** | Event-gated delta $+2.0 \cdot \Delta N_{\text{in\_bin}}$ (plus small sustained retention $+0.5 \cdot N_{\text{in\_bin}} / N$ per step) | `+2.0` / bottle | Uses **exact geometric containment** (`evaluate_bottles_in_bin()`: `bin_upright`, `r <= inner_radius`, `floor_z - 0.005 <= rel_z <= rim_z`) and requires **release** (`bottle not pinched`) for full bonus so policy drops rather than holds bottle inside bin. |
| **5. Terminal Completion (`r_terminal`)** | $+10.0 \cdot \mathbb{I}[\text{all\_in\_bin} \wedge \text{released} \wedge \text{settled}_{\ge 5\text{ ticks}}]$ | `+10.0` (sparse) | Requires 5 consecutive ticks (`167 ms`) of released containment so thrown/bouncing bottles that rebound out do not earn terminal success. |
| **6. Regularization & Safety (`r_reg`)** | $c_1 \|\Delta a_t\|_2^2 + c_2 \|\Delta^2 a_t\|_2^2 + c_3 \mathbb{I}[\text{bin\_tilted}] + c_4 \mathbb{I}[\text{table\_slam / self\_collision}]$ | `c1=0.02`, `c2=0.05`, `c3=1.0`, `c4=0.5` | Penalizes joint velocity & jerk (crucial for real DM4340/DM4310 transfer!), prevents knocking over the bin (`bin_mat[2,2] <= 0.5`), and suppresses aggressive table/gate impacts. |

> **Implementation note:** `ABCBottlesEnv._compute_reward()` already implements terms 1–4 and the terminal bonus (`+2.0`). For Phase 4 RL, wrap `ABCBottlesEnv` in a thin `RLRewardWrapper` that adds (a) the action-smoothness/jerk penalty `c1, c2`, (b) bin-tilt and self-collision penalties, and (c) the 5-tick released-settling check on `all_in_bin` without breaking Phase 3 replay compatibility.

---

## 4. Reset Distribution & Curriculum Design

Solving 4-bottle bimanual clearing from scratch in randomized poses has a long horizon (`~350–900` steps = `12–30 s` at 30 Hz). We use an **automatic 4-stage curriculum** with performance-gated progression and anti-forgetting mixture sampling (`20%` rehearsal of earlier stages):

| Stage | Active Bottles | Spatial Reset Distribution | Horizon (`T_max`) | Domain Randomization | Promotion Criterion |
| :---: | :---: | :--- | :---: | :--- | :--- |
| **0 (Grasp Primitive)** | `1` (alternating left/right table half) | Tight box around home reach: `x ∈ [0.45, 0.58]`, `y ∈ [±0.28, ±0.44]`, yaw `±30°`, bin fixed at `(0.70, 0.0)` | `240` steps (`8 s`) | None (SysID nominal) | `>= 85%` success over 100 eval episodes |
| **1 (Full-Table Single)** | `1` (any quadrant) | Full reachable tabletop `x ∈ [0.38, 0.78]`, `y ∈ [-0.55, 0.55]` (outside bin exclusion radius `r_bin + 0.09 m`), yaw `[-π, π]`, 80% lying / 20% upright | `300` steps (`10 s`) | Light DR (50% of Phase 3 bounds) | `>= 80%` success over 100 eval episodes |
| **2 (Two-Bottle Bimanual)** | `2` (1 left half, 1 right half) | Full workspace + bin XY jitter `±0.03 m`; encourages concurrent/sequential dual-arm picking | `480` steps (`16 s`) | Moderate DR (75% of bounds) | `>= 75%` 2/2 success over 100 eval episodes |
| **3 (Full 4-Bottle Task)** | `4` (full scene) | Full workspace, arbitrary yaw, mixed lying/upright, bin XY `±0.04 m`, minimum inter-bottle spacing `>= 0.09 m` (with occasional `0.06 m` clutter pairs) | `750` steps (`25 s`) | **Full Phase 3-Targeted DR (100%)** | `>= 80%` all-4-in-bin & `>= 92%` per-bottle rate |

**Initial Arm Pose Diversity:** On 50% of resets, initialize at `home` keyframe (`q = [0, 1.047, 1.047, 0, 0, 0, 0.95]` × 2); on 50% of resets, sample an initial arm pose from the real ABC-130K episode starts (`t = 0`) plus `±0.08 rad` Gaussian jitter so policies handle real deployment starting postures cleanly.

---

## 5. Targeted Domain Randomization (Anchored to Phase 3 Replay Diagnostics)

Rather than ad-hoc sweeps over arbitrary physics knobs, every DR parameter is tied to either (a) a **measured Phase 3 replay error mode** (automated via `derive_targeted_dr_recommendations()` in [env/formalization.py](../env/formalization.py)), or (b) an **explicitly audited unmeasured real state**:

| Category | Parameter (`SimPhysicsConfig` / MuJoCo) | Evidence Anchor | Sampling Range (Full Stage 3) | Sampling Cadence |
| :--- | :--- | :--- | :--- | :--- |
| **Control Latency** | `action_delay_steps`, `action_lpf_alpha` | Measured Phase 3 phase lag (`+1.0` step / `+33.3 ms` baseline → `0.0` steps / `0.0 ms` calibrated with `d_id = 0.1774` ticks, `alpha_id = 0.6655`; raw real `a->q` lag `~3–4` ticks in `real_dynamics_analysis.json`) | `delay ~ U[0.0, 1.2]` ticks (`0–40 ms`) + per-step `±0.25` jitter; `alpha ~ U[0.50, 0.90]` centered on `0.6655` | Per episode (+ micro-jitter per step) |
| **Actuator Dynamics** | `arm_kp`, `arm_kv`, `arm_frictionloss`, `arm_damping`, `arm_gravcomp` | Measured Phase 3 lag-compensated per-joint RMSE (DM4340 `j1..3` vs DM4310 `j4..6`) | `kp × U[0.75, 1.25]`, `kv × U[0.70, 1.35]`, `frictionloss ~ U[0.05, 0.30] N·m`, `gravcomp ~ U[0.92, 1.05]` (widen to `[0.65, 1.35]` if Phase 3 RMSE > `0.05 rad`) | Per episode |
| **Gripper Mechanics** | `gripper_kp`, finger pad `geom_friction`, normalized aperture bias | Measured Phase 3 free-space gripper RMSE + real bottle-squeeze compliance (`a < 0.3` vs `q ≈ 0.50`) | `gripper_kp × U[0.60, 1.30]`, pad friction `U[2.5, 4.8]`, aperture command offset `U[-0.03, +0.03]` norm | Per episode |
| **Unmeasured Object Physics** | Bottle `body_mass`, cylinder `radius`, `geom_friction` | **UNMEASURED_IN_REAL** (empty vs partially filled/crushed PET bottles) | Mass `U[0.012, 0.080] kg` (empty 12 g to ~10% water 80 g), radius `U[0.024, 0.033] m`, bottle-table friction `U[0.4, 1.4]` | Per episode (independent per bottle) |
| **Unmeasured Scene Geometry** | Bin XY/yaw, table Z height, bin mass | **UNMEASURED_IN_REAL** (bin placement & table calibration tolerance) + FK EE RMSE | Bin `Δxy ~ U[-0.04, 0.04] m`, `Δyaw ~ U[-15°, 15°]`, table `Δz ~ U[-0.005, +0.005] m`, bin mass `× U[0.7, 1.4]` | Per episode |
| **Observation / Sensor Noise** | Proprioception noise; RGB augmentation (Stage B) | Encoder quantization & uncalibrated D405 extrinsics | Joint pos noise `σ = 0.004 rad`, gripper noise `σ = 0.01`; Stage B camera pos `±1 cm`, rot `±2°`, color/brightness/blur jitter | Per step / per episode |

---

## 6. Baseline Algorithm Choice & Training Recipe

### Recommendation: **Demo-Regularized Off-Policy RL (RLPD / Calibrated SAC) for Primary Training, with Vectorized PPO as Fast Ablation Baseline**

| Criterion | Vectorized PPO (On-Policy) | SAC / TD3 + Demo Buffer (**RLPD**) | BC + Residual RL (SAC/PPO) |
| :--- | :--- | :--- | :--- |
| **Sample Efficiency** | Moderate (`10M–40M` env steps for 4-bottle task) | **High** (`1M–4M` env steps; reuses transitions + demos) | **Highest** (`300k–1.5M` steps if BC base reaches `>= 20%` single-bottle grasp) |
| **CPU MuJoCo Fit** | Needs 32–128 parallel workers (or MuJoCo Warp / MJX) | Runs well on 8–16 CPU workers + 1 GPU (`UTD = 4–8` with LayerNorm) | Runs well on 8–16 CPU workers + 1 GPU |
| **Leveraging ABC-130K Slice** | Only via BC actor warm-start + KL penalty to $\pi_{\text{BC}}$ | **Native 50/50 online + offline demo replay sampling** (no catastrophic forgetting of human grasp ergonomics) | Freezes/slowly adapts $\pi_{\text{BC}}$ and learns bounded residual $\Delta a_t$ |
| **Real-World Motion Smoothness** | Good with action-delta + smoothness penalty | Excellent with twin-Q LayerNorm + target policy smoothing | **Best** (inherits human teleop kinematics from ABC-130K!) |

### Recommended Two-Track Execution Plan
1. **Track 1 — Fast Scratch/Curriculum Privileged Teacher (PPO or RLPD-SAC):**
   - **Primary:** **RLPD (SAC + LayerNorm critics + ensemble of 5 Q-networks + UTD ratio 4)** on 16 vectorized `ABCBottlesEnv` workers (`AsyncVectorEnv`), progressing through Curriculum Stages 0 -> 3.
   - **Reference Baseline:** **PPO** (`64` parallel envs, `n_steps = 256`, `gamma = 0.99`, `gae_lambda = 0.95`, `clip_range = 0.2`, `lr = 3e-4` cosine decay, orthogonal init, observation/reward normalization) to validate reward shaping and curriculum health within hours.
   - **Human-Demo Leverage (Important Caveat):** Because real ABC-130K episodes lack 6-DoF bottle poses, real demos **cannot** directly populate privileged-state replay buffers with true object positions; instead, use the real ABC-130K slice in **two valid ways**:
     1. **Sim-origin / replayed-kinematics prior** (`sim_put` episodes + kinematic motion priors) for arm-trajectory regularization and initial-pose sampling.
     2. **Stage B Student Co-Training:** Mix real ABC-130K `(RGB_3cam, state_14d -> action_14d)` transitions directly with sim teacher DAgger rollouts (`e.g., 30% real BC + 70% sim teacher DAgger`), grounding the student's visual encoder in real D405 pixels while inheriting RL's recovery & multi-bottle robustness!
2. **Track 2 — BC-Initialized Residual RL (High-Leverage Sim-to-Real Option):**
   - Pretrain a lightweight 3-camera + proprioception BC policy $\pi_{\text{BC}}$ on the ABC-130K `put_the_plastic_bottles_in_the_bin` dataset (full shard when scaled beyond the 8-episode dev slice).
   - Train a bounded residual policy $\pi_{\text{res}}$ in simulation (`|Δa_res| <= 0.15 rad`) on top of $\pi_{\text{BC}}$ with KL / L2 regularization toward zero residual, using RL specifically to fix grasp slips, bin-rim collisions, and recovery from dropped bottles.

### Key Logged Training Metrics
- `eval/all_in_bin_rate` (4/4 settled & released)
- `eval/bottles_placed_mean` (`0.0 – 4.0`)
- `eval/grasp_attempt_to_place_rate` (precision of grasps)
- `eval/bin_tip_rate` & `eval/table_slam_rate` (safety proxies)
- `eval/action_rms_jerk` (`rad/s^2`, transfer-smoothness proxy)
- `eval/ood_dr_success_rate` (held-out DR test suite at 1.25× training DR bounds)

---

## 7. Minimal Real-World Instrumentation Needed Before Closed-Loop Eval

Directly inherited from the observability audit in [env/formalization.py](../env/formalization.py), closing the largest sim-to-real blind spots requires only **low-cost, 1-hour bench measurements** (no motion-capture rig required):

1. **Camera Extrinsics & Intrinsics Check:** Capture 1 static checkerboard image on the tabletop across `top`, `left`, and `right` D405 cameras and export RealSense intrinsics; update `yam_bottles_scene.xml` camera poses if reprojection error exceeds `5 px`.
2. **Gripper Stroke Calibration:** Measure physical finger-tip gap with calipers at commanded `0.0`, `0.5`, and `1.0` to confirm `GRIPPER_MAX_OPEN = 0.0475 m` and zero-offset.
3. **Motor Step/Chirp System ID (60 s):** Log Damiao DM4340/DM4310 positions + velocities + currents on 1 unloaded sine-chirp sweep per arm to lock `kp`, `kv`, `frictionloss`, and exact transport delay (`ms`).
4. **Object Physical Spot-Check:** Weigh 5–10 representative plastic bottles and the orange bin on a kitchen scale; mark a taped coordinate grid on the table for reproducible real eval resets.

---

## 8. Sim-to-Real Evaluation Plan (Staged Safety Protocol)

> **Hard Policy:** Passing Phase 3 open-loop replay and Phase 4 simulation benchmarks **does NOT demonstrate sim-to-real transfer**. Real transfer is established **only** after passing all four physical evaluation stages below with matched, pre-registered metrics.

### Mandatory Hardware Safety Envelopes (Enforced in Robot Driver Wrapper)
Before sending any policy command $a_t$ to the physical i2rt YAM arms:
- **Joint Position Clamp:** Strict clip to `[q_min + 0.05, q_max - 0.05]` rad (5° inward safety margin).
- **Per-Tick Slew-Rate Limiter:** `|a_t - a_{t-1}| <= 0.06 rad/tick` (`1.8 rad/s`) in Stages 0–2, relaxing to `0.08 rad/tick` (`2.4 rad/s`) in Stage 3.
- **Workspace Z-Floor Guard:** Forward-kinematics check preventing `grasp_site.z < z_table - 0.005 m` (prevents hard table drives).
- **Watchdog & E-Stop:** Automatic hold-last-pose if inference latency exceeds `50 ms` or motor torque exceeds `70%` of rated DM4340/DM4310 limit (`19.6 N·m` / `7.0 N·m`), plus physical operator E-stop in hand at all times.

### Four-Stage Physical Validation Protocol

| Stage | Physical Setup | Trial Count | Primary Go / No-Go Criteria | Abort / Rollback Trigger |
| :---: | :--- | :---: | :--- | :--- |
| **Stage 0: Replay Dry-Run & Latency Check** | Empty table; replay 2 recorded sim-policy trajectories open-loop at 50% -> 100% speed | 2 trajectories | Real-vs-sim joint RMSE `<= 0.06 rad`, EE RMSE `<= 25 mm`, zero limit/torque trips, measured loop rate `>= 28 Hz` | Any oscillation, motor fault, or tracking RMSE `> 0.12 rad` -> re-run SysID before closed-loop |
| **Stage 1: Zero-Object Closed-Loop Motion Check** | Empty table (bin present, no bottles); run live 3-camera student policy closed-loop | 5 short rollouts (`10 s` each) | Smooth collision-free motion, no self-collision, no table/wall/bin slamming, stable RGB inference `< 25 ms/step` | High-frequency jitter (`jerk > 2× teleop`), erratic camera-induced jumps -> increase visual/action smoothing DR |
| **Stage 2: Single-Bottle Real Eval** | 1 empty plastic bottle at 5 fixed grid poses (left, right, near, far, rotated) + orange bin at nominal pose | 20 trials (`4 × 5` poses) | `>= 60%` clean pick-and-place into bin, `0` unsafe impacts, failure modes logged by phase (reach / grasp / lift / transport / drop) | `< 30%` success -> inspect top failure mode (e.g., visual domain gap vs grasp width vs slip) and co-train on 10–20 real failure corrections |
| **Stage 3: Full 4-Bottle Real Eval (Matched Metrics)** | 4 varied plastic bottles + orange bin across standardized reproducible table layouts (matched to sim eval seeds) | 20 full episodes (`T_max = 30 s` each) | Report **matched real vs. sim scorecard**: all-4-in-bin rate, mean bottles placed (`/4`), time-to-completion, grasp-to-place precision, bin-tip count, safety interventions | Any safety intervention terminates episode and counts as `0` success (never cherry-picked) |

### Matched Sim-vs-Real Reporting Table (To Be Filled After Physical Trials)

| Metric | Simulation (SysID + DR Eval) | Real YAM Hardware (Stage 3, `N = 20`) | Sim-to-Real Gap |
| :--- | :---: | :---: | :---: |
| All-4-Bottles-in-Bin Success Rate (%) | `[PENDING PHASE 4 RL]` | `[PENDING REAL EVAL]` | `[PENDING]` |
| Mean Bottles Placed (`/4.0`) | `[PENDING PHASE 4 RL]` | `[PENDING REAL EVAL]` | `[PENDING]` |
| Grasp-to-Place Efficiency (%) | `[PENDING PHASE 4 RL]` | `[PENDING REAL EVAL]` | `[PENDING]` |
| Median Episode Completion Time (s) | `[PENDING PHASE 4 RL]` | `[PENDING REAL EVAL]` | `[PENDING]` |
| Safety / E-Stop Interventions (`/20`) | `0` | `[PENDING REAL EVAL]` | `[PENDING]` |
