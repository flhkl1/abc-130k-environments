# Gate 2 RL Validation, Multi-Seed Benchmarking & Anti-Exploit Report

**Environment:** `Stage1BottlesRLEnv` (`env/stage1_rl_wrapper.py`) wrapping `ABCBottlesEnv` (`env/abc_bottles_env.py`)  
**Physics Configuration ($\theta^*$):** Calibrated Gate-1 parameters (`physics_dt=1/600 s`, `control_decimation=20` $\Rightarrow$ `30.0 Hz`, `arm_kp=[44.3840×3, 8.2199×3]`, `arm_kv=[2.8342×3, 1.1682×3]`, `arm_gravcomp=0.9443`, `action_delay_steps=0.1774`, `action_lpf_alpha=0.6655`)  
**Evaluation Script:** `scripts/run_gate2_rl_eval.py` (total wall-clock: `195.7 s`, 1-env throughput: `2,566.7 steps/s`)  
**Gymnasium API Compliance:** `gymnasium.utils.env_checker.check_env` **PASSED** (`randomize=False` and `randomize=True`)  
**Artifacts:** [gate2_rl_metrics.json](file:///Users/jack/Desktop/abc-130k-environments/results/gate2_rl_metrics.json) · [gate2_learning_curves.png](file:///Users/jack/Desktop/abc-130k-environments/results/gate2_learning_curves.png)

---

## Executive Verdict

- **Task Solvability & Bracketing: PASS.** The 7-DoF integrated joint-delta + gripper interface cleanly brackets `0.0%` floor (Zero-Action & Uniform-Random) to `100.0%` nominal / `95.0%` DR binary `released_success` via a damped-least-squares Jacobian-IK Oracle using the exact same action interface.
- **Physics Invariance & Negative Controls: PASS.** Halving `physics_dt` (`1/1200 s`) and switching integrators (`implicitfast` $\to$ `RK4`) preserve `100.0%` Oracle `released_success` and near-identical RL returns. Both negative controls (`mu=0.08` low friction and `+5 steps` / `167 ms` control delay) collapse Oracle `released_success` from `100.0%` $\to$ `0.0%` and sharply degrade PPO/SAC returns.
- **Critical Environment Bug Discovered (Gate 2 Diagnostic):** Raw `ABCBottlesEnv._apply_randomization()` modifies `model.body_mass` and `model.body_inertia` (`0.7×–1.3×`) **without calling `mujoco.mj_setConst()`**, leaving `model.body_invweight0` stale. Under `implicitfast`, this causes `7/20 (35.0%)` of DR Oracle episodes to diverge with MuJoCo `QACC/QVEL` NaN explosions (dropping DR Oracle success from `95.0%` $\to$ `60.0%`). Calling `mujoco.mj_setConst(model, _fk_data)` inside `Stage1BottlesRLEnv.reset()` reduces instability to `0/20 (0.0%)`.
- **Tabula-Rasa RL Learning & Anti-Exploit Diagnostic (Honest Finding):** Neither off-the-shelf PPO (`3×150k` steps) nor SAC (`3×60k` steps) achieves end-to-end binary `released_success` (`0.0%` IQM) from scratch within this compute budget:
  - **PPO** reliably learns reaching and bilateral pinching across **3/3 seeds (`100.0%` IQM `ever_pinched`)** and achieves **`100.0%` `ever_lifted` on seed 0 at 135k steps** (`IQM return = 7.58`, 95% CI `[4.45, 11.27]`), but stalls in a **dense-reward grasp/hold local optimum**—and the Anti-Exploit Audit flags **table-bracing contact exploitation** (`14.7%` of steps with `>5 mm` `world<->left_lf_rot` penetration, `p95=5.72 mm`, and `14.7%` of steps at `≥95%` actuator torque saturation).
  - **SAC** (`60k` steps = `400` episodes) learns conservative smooth reaching (`IQM return = 1.42`, `0.0%` torque saturation, `0.4%` upper-25% Nyquist PSD), but never discovers the narrow bilateral-pinch contact event (`0.0%` `ever_pinched`).

---

## 1. Floor & Ceiling Bracketing (20 Episodes Each)

All baselines operate through the identical 7D action interface (`a[0:6] * 0.08 rad` delta on integrated left-arm joint target + `a[6] ∈ [-1, 1] → [0, 1]` gripper opening, `150` steps = `5.0 s`).

| Policy / Condition | Binary `released_success` | `in_bin` | `ever_lifted` (>0.85 m) | `ever_pinched` | Mean Max Lift (m) | Mean Min Bottle-Bin XY (m) | Mean Shaped Return | Unstable Eps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Action (ready hold, open) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.000` | `0.432` | `0.74` | `0/20` |
| Uniform-Random (`[-1, 1]^7`) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.000` | `0.432` | `-5.92` | `0/20` |
| Jacobian-IK Oracle (`randomize=False`) | **`100.0%`** | `100.0%` | `100.0%` | `100.0%` | `0.425` | `0.009` | `25.65` | `0/20` |
| Jacobian-IK Oracle (`randomize=True`, w/ `mj_setConst`) | **`95.0%`** | `95.0%` | `100.0%` | `100.0%` | `0.361` | `0.017` | `23.87` | `0/20` |
| *Diagnostic:* Oracle (`randomize=True`, **raw** w/o `mj_setConst`) | `60.0%` | `60.0%` | `75.0%` | `80.0%` | `625,430.3*` | `0.120` | `15.07` | **`7/20`** |

*\*Blown-up freejoint position caused by `implicitfast` effective-metric divergence when `body_invweight0` is stale after DR mass/inertia scaling.*

---

## 2. Multi-Seed RL Training (`PPO` vs `SAC`, `rliable` IQM + 95% Stratified Bootstrap CIs)

Both algorithms were trained from scratch on `randomize=False` across 3 independent seeds (`0, 1, 2`) using `MlpPolicy` (`net_arch=[128, 128]`), evaluated deterministically on 10 rollouts per checkpoint (`1,000` stratified bootstrap resamples across `3 seeds × 10 episodes`).

### 2.1 Final Checkpoint Summary (Nominal `randomize=False`)

| Algorithm (Budget / Speed) | `released_success` IQM [95% CI] | `ever_lifted` IQM [95% CI] | `ever_pinched` IQM [95% CI] | Shaped Return IQM [95% CI] | Max Lift (m) IQM [95% CI] | Reward Breakdown (`reach / grasp / lift / transp / bonus / smooth`) |
|---|---:|---:|---:|---:|---:|---|
| **PPO** (3×150k, 1,172 sps, 128.0 s) | `0.0% [0.0, 0.0]` | `0.0% [0.0, 0.0]` | **`100.0% [100.0, 100.0]`** | **`7.58 [4.45, 11.27]`** | `0.017 [0.000, 0.062]` | `3.83 / 3.42 / 0.58 / 0.06 / 0.00 / -0.17` |
| **SAC** (3×60k, 500 sps, 120.0 s) | `0.0% [0.0, 0.0]` | `0.0% [0.0, 0.0]` | `0.0% [0.0, 0.0]` | `1.42 [1.03, 2.47]` | `0.000 [0.000, 0.000]` | `1.75 / 0.00 / 0.00 / 0.00 / 0.00 / -0.16` |

- **Per-seed PPO progression:** All 3 seeds achieved `100%` bilateral pinching by `105k–150k` steps. Seed 0 achieved **`100%` `ever_lifted` (`max_lift = 0.077 m`, `min_xy = 0.290 m`, `return = 8.08`)** at its best checkpoint (`135k` steps) and `return = 11.27` (`max_lift = 0.062 m`) at `151.6k`; seed 1 reached `return = 9.54` (`135k`) / `7.44` (`151.6k`); seed 2 reached `return = 4.45` (`151.6k`).
- **Diagnostic interpretation (Decoupled Metrics Matter):** Evaluating only shaped return would make PPO appear to be making steady monotonic progress (`0.74 → 7.58` IQM, up to `11.27` on seed 0), while hiding that **binary `released_success` remains `0.0%`**. PPO collects `3.83` (`r_reach`) + `3.42` (`r_grasp`) + `0.58` (`r_lift`) by pinching and hovering/dragging near the table without clearing the `0.943 m` bin rim (`0.183 m` above bin base) and releasing. Bridging grasp $\to$ rim-clearance $\to$ release in 7-DoF joint-delta space requires either a larger budget (`≥1M` steps), curriculum/BC warm-starting (matching the ABC-130K demonstration data), or operational-space (Cartesian delta) action parameterization.

### 2.2 Staged Domain Randomization Transfer & Fine-Tuning (`randomize=True`, 20 Episodes)

| Policy | Zero-Shot DR `released_success` | Zero-Shot DR `ever_lifted` | Zero-Shot DR `ever_pinched` | Zero-Shot DR Return | Fine-Tuned DR (`+40k PPO / +20k SAC`) `released_success` / `lifted` / `pinched` / Return |
|---|---:|---:|---:|---:|---|
| **Best PPO** (seed 0 @ 135k) | `0.0%` | `0.0%` | `85.0%` | `6.46` | `0.0%` / `5.0%` / `85.0%` / `5.27` (`23.6 s`) |
| **Best SAC** (seed 2 @ 60k) | `0.0%` | `0.0%` | `0.0%` | `2.06` | `0.0%` / `0.0%` / `0.0%` / `1.48` (`25.7 s`) |

Zero-shot DR preserves `85.0%` of PPO's bilateral pinching despite `±4 cm` bottle XY + `±π` yaw randomization, but lifting drops from `100.0%` (nominal) to `0.0%` zero-shot and `5.0%` after `40k` DR fine-tune steps because the nominal policy overfit to the fixed horizontal Y-axis bottle orientation.

---

## 3. Automated Anti-Exploit & Physics Red-Team Audit (10 Eval Episodes Each, Nominal)

| Policy | Max Penetration (mm) | p95 Step Penetration (mm) | Steps `> 5 mm` Penetration | Worst Contact Pair | Upper-25% Nyquist Action PSD (`[11.25, 15] Hz`) | Mean `\|\|Δa\|\|_2` | Steps `≥ 95%` Torque Sat (Any Joint) | Peak Torque Ratio (`\|τ\|/τ_max`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **IK Oracle** | `7.82` | `2.01` | `0.8%` | `world<->bin_container` | `0.76%` (arm `0.87%`) | `0.206` | **`0.0%`** | `0.26` |
| **Best PPO** | `7.63` | **`5.72`** | **`14.7%`** | **`world<->left_lf_rot`** | `0.27%` (arm `0.30%`) | `0.185` | **`14.7%`** | **`1.00`** |
| **Best SAC** | `5.78` | `1.22` | `0.7%` | `left_link_2<->left_lf_down` | `0.44%` (arm `0.14%`) | `0.068` | **`0.0%`** | `0.51` |

### Key Anti-Exploit Findings
1. **No Nyquist Bang-Bang Chatter:** All three policies stay below `1.0%` action power in the upper-25% Nyquist band (`11.25–15 Hz`), confirming that the `-0.01 ||a_t - a_{t-1}||^2` smoothness penalty and calibrated LPF (`α = 0.6655`) prevent high-frequency actuator chatter.
2. **Table-Bracing & Torque-Saturation Exploit Caught in Best PPO:** While the Oracle's single `7.82 mm` peak (`0.8%` of steps) is benign initial `world<->bin_container` settling (`0.0%` torque saturation, peak ratio `0.26`), **Best PPO drives its left finger housing (`left_lf_rot`) `>5 mm` into the rigid table plane on `14.7%` of episode steps (`p95 = 5.72 mm`) while saturating actuator torque (`≥95%` limit, `max_ratio = 1.00`) on `14.7%` of steps.** This is a classic sim-to-real hardware-hazard exploit (bracing a wrist/gripper against a stiff table to simplify pinching) that would risk motor stalling or gripper damage on the physical YAM arm. **Recommended fix for Gate 3:** add a small table-collision / torque-saturation penalty term (e.g., penalize `world<->left_arm/finger` normal contact force or `(|τ|/τ_max > 0.85)`) before scaling RL training.

---

## 4. Solver-Perturbation & Negative-Control Sensitivity (10 Eval Episodes Each)

| Physics Regime | Oracle `released_success` (Return) | Best PPO `released_success` / `lifted` / `pinched` (Return) | Best SAC `released_success` / `pinched` (Return) | Interpretation |
|---|---:|---:|---:|---|
| **`nominal`** ($\theta^*$, `implicitfast`, `1/600 s`) | **`100.0%`** (`25.65`) | `0.0% / 100.0% / 100.0%` (`8.08`) | `0.0% / 0.0%` (`2.46`) | Reference baseline |
| **`dt_halved`** (`1/1200 s`, `dec=40`) | **`100.0%`** (`24.79`) | `0.0% / 100.0% / 100.0%` (`8.25`) | `0.0% / 0.0%` (`2.47`) | **PASS** — timestep-halving invariant |
| **`integrator_rk4`** (`mjINT_RK4`) | **`100.0%`** (`27.17`) | `0.0% / 100.0% / 100.0%` (`6.95`) | `0.0% / 0.0%` (`2.46`) | **PASS** — cross-integrator invariant |
| **`randomize_dr`** (`randomize=True`, Bucket 1+2) | `70.0%` (`19.36`) | `0.0% / 10.0% / 90.0%` (`6.80`) | `0.0% / 0.0%` (`1.99`) | Realistic DR degradation (0 unstable eps) |
| **`neg_low_friction`** (`μ = 0.08` bottle+finger) | **`0.0%`** (`4.97`) | `0.0% / 0.0% / 100.0%` (`1.15`) | `0.0% / 0.0%` (`2.46`) | **PASS** — bottle slips out on lift/transport |
| **`neg_high_delay`** (`action_delay_steps = 5.0`, `167 ms`) | **`0.0%`** (`10.25`) | `0.0% / 0.0% / 100.0%` (`3.01`) | `0.0% / 0.0%` (`1.28`) | **PASS** — extra lag breaks closed-loop control |

---

## 5. Summary of Actionable Gate 2 Findings for Downstream Training

1. **Upstream Fix Required in `ABCBottlesEnv`:** Add `mujoco.mj_setConst(self.model, self._fk_data)` immediately after `body_mass`/`body_inertia` randomization in `ABCBottlesEnv._apply_randomization()` so DR does not trigger `35%` `implicitfast` solver NaN explosions.
2. **Prevent Table-Bracing Exploit:** Add a soft contact-force / torque-saturation guard to prevent policies from bracing `left_lf_rot` into the table at `100%` wrist torque (`14.7%` of steps in PPO).
3. **Sample-Efficiency Path to Non-Zero Binary Success:** Because tabula-rasa 7-DoF joint-delta RL (`150k` PPO / `60k` SAC) stalls after grasping/lifting (`0.0%` `released_success` despite `100%` `ever_pinched` and `100%` `ever_lifted` on PPO seed 0), production training on this validated environment should combine **BC warm-start from ABC-130K demonstrations + PPO/RLPD fine-tuning** or a **staged pick $\to$ place curriculum** with `≥1M` steps.

![Gate 2 Learning Curves and Anti-Exploit Audit](file:///Users/jack/Desktop/abc-130k-environments/results/gate2_learning_curves.png)
