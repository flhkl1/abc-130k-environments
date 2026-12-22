# ABC-130K Sim-to-Real RL Benchmark & Policy Quality Report

## 1. Real-to-Sim Trajectory Alignment Audit

- **Real ABC-130K episodes audited:** 16 (`put_the_plastic_bottles_in_the_bin`, 30 Hz YAM hardware)
- **Open-loop arm joint tracking RMSE (real -> MuJoCo YAM):** `2.36°` across 12 arm joints
- **Open-loop fingertip TCP RMSE (real -> MuJoCo YAM):** `27.7 mm` (left), `28.9 mm` (right)
- **Open-loop sim-episode replay RMSE:** `0.84°` (`8.9 mm` TCP)

## 2. Policy Quality Evaluation Across All 5 Tasks (5 Held-Out Seeds, 0% OmniReset)

| Task | Random SR | Scripted SR | **PPO-RL SR (95% CI)** | **PPO Progress** | **Time to Success** | **Throughput** | **Sat %** | **Wrong Bin** | **Quality Score** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `put_plastic_bottles_in_bin` | 0% | 80% | **80%** [38–96%] | 90.0% | 13.4s | 7.2/min | 14.3% | 0% | **72.7/100** |
| `turn_mug_right_side_up` | 0% | 60% | **40%** [12–77%] | 40.0% | 10.8s | 1.4/min | 13.6% | 0% | **42.2/100** |
| `sort_lego_blocks` | 0% | 0% | **0%** [0–43%] | 40.0% | — | 2.3/min | 13.8% | 0% | **14.5/100** |
| `sort_nuts_and_bolts` | 0% | 60% | **0%** [0–43%] | 70.0% | — | 6.5/min | 14.1% | 0% | **21.9/100** |
| `sweep_away_paper_scraps_from_table` | 0% | 40% | **40%** [12–77%] | 70.0% | 8.7s | 4.7/min | 12.6% | 0% | **51.6/100** |

## 3. Zero-Shot Full-Clutter Scaling vs Published ABC-DiT-XL (8GB BC) Reference

| Task | PPO-RL Full-Clutter SR | PPO-RL Full-Clutter Progress | PPO Throughput | Published ABC-DiT-XL BC SR | Published ABC-DiT-XL Progress |
| --- | ---: | ---: | ---: | ---: | ---: |
| `put_plastic_bottles_in_bin` | 50% | 75.0% | 4.1/min | 92.5% | 97.0% |
| `turn_mug_right_side_up` | 0% | 25.0% | 0.8/min | N/A | N/A |
| `sort_lego_blocks` | 0% | 2.2% | 0.0/min | 2.5% | 74.5% |
| `sort_nuts_and_bolts` | 0% | 2.2% | 1.1/min | 0.0% | 10.0% |
| `sweep_away_paper_scraps_from_table` | 0% | 37.5% | 0.8/min | 7.5% | 20.0% |
