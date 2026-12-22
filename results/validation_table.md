# Open-Loop Action-Replay & System-ID Validation Summary

## 1. Split-Level Summary: Baseline (`abc_sim` Defaults) vs. Calibrated (30 Hz + Train-Only SysID)

> **Strict Train/Val Discipline**: The 7D controller/timing parameters were fit **only** on the 4 `real_train` episodes (first 600 steps/ep during search) and evaluated full-length on all 8 episodes, including the 2 **Held-Out Real Val** episodes (`c23c6368`, `63d58f2b`). The full scene (bottles & bin at home poses) was kept intact.

| Split (Episodes, Transitions) | Arm RMSE Base → Cal (rad / deg) | Δ Arm RMSE | FK EE Pos Base → Cal (mm) | Δ EE Pos | FK EE Rot Base → Cal (deg) | Δ EE Rot | Phase Lag Base → Cal (ms) | Gripper Open Base → Cal (norm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real Train** (4 ep, 4003 steps) | 0.0343 (1.97°) → **0.0241 (1.38°)** | **-29.8%** | 27.06 → **20.72** | **-23.4%** | 4.58° → **3.06°** | **-33.2%** | +33.3 → **+0.0** | 0.0400 → 0.0449 |
| **Held-Out Real Val** (2 ep, 843 steps) | 0.0401 (2.29°) → **0.0248 (1.42°)** | **-38.2%** | 40.67 → **32.00** | **-21.3%** | 6.59° → **4.85°** | **-26.4%** | +33.3 → **+0.0** | 0.0328 → 0.0355 |
| All Real (Train + Val) (6 ep, 4846 steps) | 0.0354 (2.03°) → **0.0242 (1.39°)** | **-31.6%** | 29.88 → **23.08** | **-22.7%** | 4.99° → **3.44°** | **-31.0%** | +33.3 → **+0.0** | 0.0390 → 0.0435 |
| Sim Reference (`sim_put`) (2 ep, 1592 steps) | 0.0144 (0.82°) → **0.0396 (2.27°)** | **+176.0%** | 11.52 → **20.55** | **+78.3%** | 1.84° → **4.60°** | **+149.7%** | -33.3 → **-100.0** | 0.0203 → 0.0248 |

*Note on `sim_put` alignment*: `sim_put` logs the post-step state at index `t` (`sim_states[t+1]` vs `real_states[t]`), yielding a baseline same-tick arm RMSE of **0.0067 rad** (0.38°) and phase lag `-1` step (-33.3 ms) under causal `t -> t+1` indexing. Calibrating to real-hardware compliance intentionally slows sim relative to idealized `sim_put`.

## 2. Per-Episode Detailed Results (All 8 Episodes, Full Length)

| Episode | Split | Steps | Arm RMSE Base → Cal (rad) | Arm RMSE (No-Contact, Cal) | FK EE Pos Base → Cal (mm) | FK EE Rot Base → Cal (deg) | Lag Base → Cal (steps) | Grip Open / Close RMSE (Cal, norm) | Incidental Arm-Env Contacts (Cal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `episode_65b962d1…` (real_put) | `real_train` | 370 | 0.0346 → **0.0180** | 0.0141 | 27.9 → **17.4** | 4.79° → **2.41°** | +1 → **+0** | 0.0362 / 0.2911 | 23 (0 bottle, 21 bin) |
| `episode_182286a1…` (real_put) | `real_train` | 635 | 0.0280 → **0.0141** | 0.0123 | 23.6 → **13.9** | 4.08° → **1.87°** | +1 → **+0** | 0.0380 / 0.5751 | 21 (0 bottle, 21 bin) |
| `episode_843ced35…` (real_throw) | `real_train` | 1293 | 0.0349 → **0.0190** | 0.0150 | 27.7 → **20.3** | 4.78° → **2.73°** | +1 → **+0** | 0.0277 / 0.1187 | 146 (0 bottle, 103 bin) |
| `episode_1cda42f1…` (real_throw) | `real_train` | 1705 | 0.0359 → **0.0307** | 0.0149 | 27.6 → **23.6** | 4.55° → **3.71°** | +1 → **+0** | 0.0576 / N/A | 396 (5 bottle, 316 bin) |
| `episode_c23c6368…` (real_put) | `real_val` | 344 | 0.0421 → **0.0306** | 0.0145 | 45.0 → **40.1** | 7.57° → **6.46°** | +1 → **+0** | 0.0400 / 0.4280 | 45 (0 bottle, 45 bin) |
| `episode_63d58f2b…` (real_put) | `real_val` | 499 | 0.0386 → **0.0197** | 0.0175 | 37.4 → **24.9** | 5.82° → **3.33°** | +1 → **+0** | 0.0314 / 0.4009 | 90 (0 bottle, 90 bin) |
| `episode_019e1f82…` (sim_put) | `sim_ref` | 707 | 0.0131 → **0.0393** | 0.0404 | 7.7 → **17.7** | 1.23° → **4.18°** | -1 → **-3** | 0.0231 / 0.5090 | 47 (25 bottle, 0 bin) |
| `episode_019e226b…` (sim_put) | `sim_ref` | 885 | 0.0153 → **0.0399** | 0.0403 | 13.8 → **22.6** | 2.21° → **4.90°** | -1 → **-3** | 0.0261 / 0.4799 | 85 (15 bottle, 34 bin) |

## 3. Per-Joint-Type RMSE on Held-Out Real Val Split

| Joint | Motor Class | Baseline RMSE (rad / deg) | Calibrated RMSE (rad / deg) | Reduction |
| :--- | :---: | :---: | :---: | :---: |
| `j1` | DM4340 (prox) | 0.0207 (1.18°) | **0.0183 (1.05°)** | **-11.5%** |
| `j2` | DM4340 (prox) | 0.0445 (2.55°) | **0.0368 (2.11°)** | **-17.3%** |
| `j3` | DM4340 (prox) | 0.0408 (2.34°) | **0.0282 (1.61°)** | **-31.0%** |
| `j4` | DM4310 (wrist) | 0.0641 (3.67°) | **0.0317 (1.82°)** | **-50.6%** |
| `j5` | DM4310 (wrist) | 0.0251 (1.44°) | **0.0107 (0.61°)** | **-57.5%** |
| `j6` | DM4310 (wrist) | 0.0284 (1.63°) | **0.0086 (0.49°)** | **-69.9%** |

## 4. Calibrated Controller & Timing Parameters (Fit Strictly on 4 Real Train Episodes)

| Parameter | Baseline (`abc_sim` XML) | Calibrated Value | Search Bounds | Physical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| Control frequency | 29.41 Hz (`dt=0.002, dec=17`) | **30.00 Hz** (`dt=1/600, dec=20`) | Fixed exact 30 Hz | Eliminates 1.96% rate drift vs. 30 Hz dataset |
| `action_delay_steps` | 0.0000 | **0.1774** (5.9 ms) | [0.0, 5.0] | Sub-tick bus/transport delay |
| `action_lpf_alpha` | 1.0000 | **0.6655** | [0.1, 1.0] | First-order command smoothing / bandwidth |
| `kp_prox` (j1–j3) | 40.0000 | **44.3840** | [10.0, 120.0] | DM4340 proximal stiffness |
| `kv_prox` (j1–j3) | 2.5000 | **2.8342** | [0.5, 15.0] | DM4340 proximal damping |
| `kp_wrist` (j4–j6) | 20.0 (j4), 10.0 (j5–j6) | **8.2199** | [2.0, 40.0] | DM4310 wrist stiffness (fixes stiff j4=20) |
| `kv_wrist` (j4–j6) | 0.5 (j4), 1.0 (j5–j6) | **1.1682** | [0.1, 8.0] | DM4310 wrist damping (fixes underdamped j4=0.5) |
| `arm_gravcomp` | 1.0000 | **0.9443** | [0.6, 1.05] | Captures ~5.6% real gravity-comp sag |

## 5. Scripted Object-Interaction, Predicate, & Scorecard Summary

- **Joint-Limit Coverage (all 6 real eps)**: `67928/67928` (**100.00%**).
- **Bottle Settling Stability (3.0 s zero-action hold)**: max CoM drift = **3.00 mm** (pass `<= 5.0 mm`), zero NaNs.
- **Scripted Grasp-Lift-Transport-Place (`bottle_1` -> `bin_container`)**: **PASS** — `evaluate_bottles_in_bin()['num_in_bin']` transitioned `0 -> 1` with **103 two-finger pinch steps** and max lift **30.9 cm** above table.
- **Success Predicate Edge-Case Unit Tests**: **ALL PASSED** (`6/6` checks).
- **Headless Physics Throughput**: **2131.3 steps/s** (`71.0x` real-time); deterministic seeding verified (`True`).
- **Environment Quality Scorecard (Held-Out Real Val)**: Baseline = **90.96/100 (`WARN`)** → Calibrated = **95.08/100 (`WARN`)** (`real_transfer_claimed=False`, `real_hardware_eval_completed=False`).
