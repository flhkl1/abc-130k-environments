# ABC-130K 5-Task Environment Verification Report

- **Overall Result:** `PASS (ALL CHECKS PASSED)`
- **Timestamp (UTC):** `2026-12-22T15:20:21.105319+00:00`
- **Environment:** Python `3.12.13` · MuJoCo `4.2.0` · Gymnasium `1.4.0` · NumPy `2.5.5` (macOS-26.5.2-arm64-arm-64bit)
- **Settings:** hold=`2.0s`, DR seeds=`20`, benchmark=`300` steps

## Summary Table

| Task                                       | 30Hz θ*        | check_env | Determinism    | Hold Drift     | Floor (0%/0%) | Predicates | DR (20 seeds)   | Throughput           | Status |
|--------------------------------------------|----------------|-----------|----------------|----------------|---------------|------------|-----------------|----------------------|--------|
| put_the_plastic_bottles_in_the_bin         | PASS (30.00Hz) | PASS      | PASS (0.0e+00) | PASS (7.95 mm) | PASS (0%/0%)  | PASS (6/6) | PASS (0/20 NaN) | 2025 st/s (67.5x RT) | PASS   |
| sort_the_legos_into_containers_by_color    | PASS (30.00Hz) | PASS      | PASS (0.0e+00) | PASS (0.41 mm) | PASS (0%/0%)  | PASS (6/6) | PASS (0/20 NaN) | 854 st/s (28.5x RT)  | PASS   |
| load_the_plates_into_the_dish_rack         | PASS (30.00Hz) | PASS      | PASS (0.0e+00) | PASS (0.08 mm) | PASS (0%/0%)  | PASS (6/6) | PASS (0/20 NaN) | 2015 st/s (67.2x RT) | PASS   |
| turn_the_mug_right_side_up                 | PASS (30.00Hz) | PASS      | PASS (0.0e+00) | PASS (0.15 mm) | PASS (0%/0%)  | PASS (5/5) | PASS (0/20 NaN) | 437 st/s (14.6x RT)  | PASS   |
| sweep_away_the_paper_scraps_from_the_table | PASS (30.00Hz) | PASS      | PASS (0.0e+00) | PASS (0.03 mm) | PASS (0%/0%)  | PASS (6/6) | PASS (0/20 NaN) | 864 st/s (28.8x RT)  | PASS   |

## Scene Overview Gallery

![All 5 ABC-130K Scenes](all5_scenes_overview.png)

## Detailed Predicate & Failure Diagnostics

### `put_the_plastic_bottles_in_the_bin` — PASS
- **Resting Stability (2.0s / 60 steps):** max drift = `7.951 mm` (worst body: `bin_container`, limit `< 10.0 mm`)
- **Predicate Self-Tests (6/6):** `reset_is_false`=PASS, `partial_placement_progress`=PASS, `all_placed_is_true`=PASS, `near_miss_above_rim_is_false`=PASS, `near_miss_outside_wall_is_false`=PASS, `tipped_bin_is_false`=PASS
- **DR Stability:** `0/20` NaN/Inf blowups

### `sort_the_legos_into_containers_by_color` — PASS
- **Resting Stability (2.0s / 60 steps):** max drift = `0.409 mm` (worst body: `blue_lego_sorting_bin`, limit `< 10.0 mm`)
- **Predicate Self-Tests (6/6):** `reset_is_false`=PASS, `wrong_color_bin_is_false`=PASS, `partial_sort_progress`=PASS, `all_sorted_is_true`=PASS, `hovering_above_bin_is_false`=PASS, `tipped_bin_is_false`=PASS
- **DR Stability:** `0/20` NaN/Inf blowups

### `load_the_plates_into_the_dish_rack` — PASS
- **Resting Stability (2.0s / 60 steps):** max drift = `0.077 mm` (worst body: `dishrack`, limit `< 10.0 mm`)
- **Predicate Self-Tests (6/6):** `reset_is_false`=PASS, `flat_in_rack_is_false`=PASS, `upright_outside_rack_is_false`=PASS, `hovering_above_rack_is_false`=PASS, `partial_loaded_progress`=PASS, `all_loaded_upright_stable_is_true`=PASS
- **DR Stability:** `0/20` NaN/Inf blowups

### `turn_the_mug_right_side_up` — PASS
- **Resting Stability (2.0s / 60 steps):** max drift = `0.150 mm` (worst body: `mug_4`, limit `< 10.0 mm`)
- **Predicate Self-Tests (5/5):** `reset_is_false`=PASS, `tilted_45deg_is_false`=PASS, `upright_midair_is_false`=PASS, `partial_flipped_progress`=PASS, `all_upright_at_rest_is_true`=PASS
- **DR Stability:** `0/20` NaN/Inf blowups

### `sweep_away_the_paper_scraps_from_the_table` — PASS
- **Resting Stability (2.0s / 60 steps):** max drift = `0.025 mm` (worst body: `trash_1`, limit `< 10.0 mm`)
- **Predicate Self-Tests (6/6):** `reset_is_false`=PASS, `partial_swept_progress`=PASS, `all_in_bin_is_true`=PASS, `hovering_above_rim_is_false`=PASS, `outside_bin_wall_is_false`=PASS, `tipped_bin_is_false`=PASS
- **DR Stability:** `0/20` NaN/Inf blowups
