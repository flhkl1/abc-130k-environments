# Phase 2 Overnight Report: Pure-RL Ladder, Sim2Sim Gate 3 Proxy & Real Proprioceptive Alignment

> **Epistemic Scope:** All RL training and Gate 3 ranking metrics below are **Sim-to-Surrogate-Real** (evaluated against an unseen RK4 + unmodeled stiction/delay/compliance/PET-size holdout simulator), **not physical YAM hardware transfer**. Only Section 4 (Wasserstein-1 / RBF-MMD proprioceptive alignment) compares directly against recorded physical YAM trajectories (`data/episodes/`).

- **Total Wall-Clock Runtime:** `187.3 min` (`overnight_full` mode)
- **Artifacts:** [gate3_sim2sim_metrics.json](file:///Users/jack/Desktop/abc-130k-environments/results/gate3_sim2sim_metrics.json) · [gate3_sim2sim_plots.png](file:///Users/jack/Desktop/abc-130k-environments/results/gate3_sim2sim_plots.png)

## 1. Gate 3 Proxy: Policy-Ranking Predictive Validity (`Eval Sim` vs. `Unseen Surrogate-Real`)

| Evaluation Simulator | Policies Ranked | Success Spearman ρ | Success Pearson r | Success Kendall τ | SIMPLER MMRV (↓) | Success MAE (↓) | Return Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline XML (29.41 Hz, uncalibrated, DR)** | `19` | `0.939` | `0.944` | `0.921` | **`0.0026`** | `0.043` | `0.921` |
| **Calibrated θ* (30.00 Hz, Gate-1 SysID, DR)** | `19` | **`0.997`** | **`0.940`** | **`0.975`** | **`0.0026`** | `0.029` | `0.983` |

## 2. Transfer Comparison: Policies Trained on Baseline XML vs. Calibrated θ* (Final DR Checkpoints)

| Training Group | Mean Eval on θ* DR (%) | Mean Eval on Surrogate-Real (%) | Mean Pen >5mm (%) | Mean Torque Sat ≥95% (%) |
|---|---:|---:|---:|---:|
| `PPO_theta_star` (3 ckpts) | `0.8%` | **`2.5%`** | `0.21%` | `1.49%` |
| `PPO_baseline_xml` (3 ckpts) | `16.7%` | **`8.3%`** | `0.66%` | `1.79%` |
| `SAC_theta_star` (2 ckpts) | `0.0%` | **`0.0%`** | `0.44%` | `4.86%` |

## 3. Full Weak-to-Strong Checkpoint Ladder & Anti-Exploit Audit

| Policy ID | Group | Baseline DR Succ | θ* DR Succ | Surrogate-Real Succ | Pen >5mm (%) | Torque Sat ≥95% (%) | Nyquist PSD (%) | Top Surrogate-Real Mode |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `floor_zero` | `Floor` | `0.0%` | `0.0%` | **`0.0%`** | `0.00%` | `0.00%` | `0.00%` | `miss_grasp` |
| `ceiling_ik_oracle` | `Oracle` | `92.5%` | `77.5%` | **`75.0%`** | `0.33%` | `0.00%` | `0.90%` | `clean_success` |
| `ppo_baseline_xml_s0_nom_step1000002` | `PPO_baseline_xml` | `32.5%` | `35.0%` | **`12.5%`** | `1.16%` | `4.44%` | `2.34%` | `miss_grasp` |
| `ppo_baseline_xml_s0_nom_step300000` | `PPO_baseline_xml` | `2.5%` | `0.0%` | **`0.0%`** | `0.68%` | `0.73%` | `0.52%` | `rim_or_drop_miss` |
| `ppo_baseline_xml_s0_nom_final` | `PPO_baseline_xml` | `5.0%` | `5.0%` | **`5.0%`** | `17.03%` | `54.83%` | `5.55%` | `miss_grasp` |
| `ppo_baseline_xml_s0_dr_final` | `PPO_baseline_xml` | `65.0%` | `50.0%` | **`25.0%`** | `1.39%` | `5.37%` | `12.90%` | `rim_or_drop_miss` |
| `ppo_baseline_xml_s1_dr_final` | `PPO_baseline_xml` | `0.0%` | `0.0%` | **`0.0%`** | `0.00%` | `0.00%` | `6.40%` | `miss_grasp` |
| `ppo_baseline_xml_s2_dr_final` | `PPO_baseline_xml` | `0.0%` | `0.0%` | **`0.0%`** | `0.60%` | `0.00%` | `1.61%` | `miss_grasp` |
| `ppo_theta_star_s0_nom_step1000002` | `PPO_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `1.88%` | `43.72%` | `0.23%` | `miss_grasp` |
| `ppo_theta_star_s0_nom_step300000` | `PPO_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `1.10%` | `26.75%` | `0.25%` | `miss_grasp` |
| `ppo_theta_star_s0_nom_final` | `PPO_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `11.25%` | `24.90%` | `0.23%` | `miss_grasp` |
| `ppo_theta_star_s0_dr_final` | `PPO_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `0.13%` | `0.00%` | `0.76%` | `miss_grasp` |
| `ppo_theta_star_s1_dr_final` | `PPO_theta_star` | `5.0%` | `2.5%` | **`7.5%`** | `0.50%` | `4.48%` | `8.87%` | `miss_grasp` |
| `ppo_theta_star_s2_dr_final` | `PPO_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `0.00%` | `0.00%` | `1.52%` | `miss_grasp` |
| `sac_theta_star_s0_nom_step250000` | `SAC_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `3.03%` | `22.28%` | `0.60%` | `miss_grasp` |
| `sac_theta_star_s0_nom_step500000` | `SAC_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `0.78%` | `13.35%` | `0.68%` | `miss_grasp` |
| `sac_theta_star_s0_nom_final` | `SAC_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `1.08%` | `22.95%` | `0.96%` | `miss_grasp` |
| `sac_theta_star_s0_dr_final` | `SAC_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `0.80%` | `8.28%` | `3.60%` | `miss_grasp` |
| `sac_theta_star_s1_dr_final` | `SAC_theta_star` | `0.0%` | `0.0%` | **`0.0%`** | `0.08%` | `1.45%` | `1.26%` | `miss_grasp` |

## 4. Real ABC-130K Proprioceptive Distribution Alignment & Hardware Safety Envelope

| Policy ID | W1 Joint Vel (rad/s) | W1 Slew (rad) | W1 Grip (norm) | 13D RBF-MMD | Safe Slew ≤0.08 (%) | Safe Torque ≤70% (%) | Safe TCP Z (%) | RMS Accel (rad/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `floor_zero` | `0.261` | `0.0102` | `0.092` | `0.514` | `100.0%` | `100.0%` | `100.0%` | `0.02` |
| `ceiling_ik_oracle` | `0.326` | `0.0116` | `0.150` | `0.303` | `100.0%` | `100.0%` | `100.0%` | `5.00` |
| `ppo_baseline_xml_s0_nom_step1000002` | `0.584` | `0.0269` | `0.628` | `0.490` | `100.0%` | `99.0%` | `100.0%` | `11.70` |
| `ppo_baseline_xml_s0_nom_step300000` | `0.669` | `0.0294` | `0.448` | `0.550` | `100.0%` | `96.5%` | `100.0%` | `11.77` |
| `ppo_baseline_xml_s0_nom_final` | `0.354` | `0.0271` | `0.523` | `0.498` | `100.0%` | `24.9%` | `99.1%` | `10.60` |
| `ppo_baseline_xml_s0_dr_final` | `0.529` | `0.0530` | `0.297` | `0.638` | `100.0%` | `91.8%` | `100.0%` | `13.56` |
| `ppo_baseline_xml_s1_dr_final` | `0.158` | `0.0078` | `0.771` | `0.540` | `100.0%` | `100.0%` | `100.0%` | `4.22` |
| `ppo_baseline_xml_s2_dr_final` | `0.324` | `0.0139` | `0.853` | `0.546` | `100.0%` | `100.0%` | `100.0%` | `5.82` |
| `ppo_theta_star_s0_nom_step1000002` | `0.415` | `0.0214` | `0.705` | `0.481` | `100.0%` | `43.8%` | `100.0%` | `9.15` |
| `ppo_theta_star_s0_nom_step300000` | `0.346` | `0.0158` | `0.546` | `0.423` | `100.0%` | `55.7%` | `100.0%` | `7.25` |
| `ppo_theta_star_s0_nom_final` | `0.740` | `0.0307` | `0.609` | `0.540` | `100.0%` | `69.1%` | `100.0%` | `11.00` |
| `ppo_theta_star_s0_dr_final` | `0.373` | `0.0171` | `0.058` | `0.358` | `100.0%` | `100.0%` | `100.0%` | `5.94` |
| `ppo_theta_star_s1_dr_final` | `0.528` | `0.0278` | `0.519` | `0.508` | `100.0%` | `94.1%` | `100.0%` | `10.02` |
| `ppo_theta_star_s2_dr_final` | `0.211` | `0.0093` | `0.087` | `0.225` | `100.0%` | `100.0%` | `100.0%` | `3.75` |
| `sac_theta_star_s0_nom_step250000` | `0.371` | `0.0184` | `0.651` | `0.476` | `100.0%` | `76.6%` | `100.0%` | `7.12` |
| `sac_theta_star_s0_nom_step500000` | `0.280` | `0.0118` | `0.406` | `0.351` | `100.0%` | `81.7%` | `98.1%` | `7.53` |
| `sac_theta_star_s0_nom_final` | `0.257` | `0.0131` | `0.563` | `0.434` | `100.0%` | `66.2%` | `100.0%` | `5.82` |
| `sac_theta_star_s0_dr_final` | `0.168` | `0.0098` | `0.506` | `0.394` | `100.0%` | `91.5%` | `100.0%` | `5.12` |
| `sac_theta_star_s1_dr_final` | `0.203` | `0.0083` | `0.345` | `0.337` | `100.0%` | `100.0%` | `100.0%` | `4.75` |

![Gate 3 Overnight Results](file:///Users/jack/Desktop/abc-130k-environments/results/gate3_sim2sim_plots.png)
