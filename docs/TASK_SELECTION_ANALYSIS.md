# ABC-130K Task Selection & Analysis (5-Task RL Benchmark)

## 1. Dataset Survey (`XDOF/ABC-130k`)
The open-source **ABC-130K** corpus ([`arXiv:2606.27375`](https://arxiv.org/abs/2606.27375), [`huggingface.co/datasets/XDOF/ABC-130k`](https://huggingface.co/datasets/XDOF/ABC-130k)) contains **~134,800 bimanual teleoperation episodes (~3,550 hours)** across **201 real-world tasks** collected on the dual 6-DoF **i2rt YAM** desktop station (14-DoF policy space: 6 arm joints + 1 parallel-jaw gripper per arm at 30 Hz, with overhead + dual wrist RealSense D405 cameras).

Auditing all 201 task directories in `XDOF/ABC-130k/data/train` splits the dataset into four physical regimes:

| Physical Regime | Share of 201 Tasks | Examples in ABC-130K | Sim-to-Real MuJoCo RL Suitability |
| :--- | :---: | :--- | :--- |
| **Cloth / Apparel / Soft Deformables** | ~32% | `fold_and_stack_the_t_shirts`, `zip_up_the_jacket`, `tie_the_shoes`, `roll_the_socks` | Poor first target: high-DoF soft-body simulation is 10–50× slower and dominates sim-to-real mismatch |
| **Cables / Bags / Knots / Packaging** | ~24% | `untangle_the_cables`, `zip_tie_the_wires`, `place_the_food_into_the_grocery_bag_and_tie_it` | Poor first target: thin-shell / knot topology and non-convex bag deformation |
| **Rigid & Articulated Pick / Sort / Orient / Insert** | ~34% | `put_the_plastic_bottles_in_the_bin`, `turn_the_mug_right_side_up`, `sort_the_legos_into_containers_by_color`, `sort_the_screws_and_nuts_into_containers`, `insert_the_pens_into_the_pen_caps` | **Ideal for MuJoCo RL:** fast rigid-body contact dynamics, unambiguous geometric success predicates, high RL speed/dexterity upside |
| **Multi-Object Tabletop Clearing & Tool Use** | ~10% | `sweep_away_the_paper_scraps_from_table`, `organize_the_desk`, `erase_the_whiteboard` | **Strong RL target:** multi-step horizon & contact-rich interaction where imitation policies compound errors |

---

## 2. Selection Criteria for the 5 Benchmark Tasks
To maximize research signal per compute dollar under our critical path, we filtered the 201 ABC-130K tasks using five strict criteria:

1. **Real-Data Scale & Grounding:** Large real teleoperation support in `XDOF/ABC-130k` (150 to 1,000+ real episodes per task) plus exact embodiment match to the calibrated `i2rt_yam` MuJoCo model.
2. **Rigid / Contact-Rich MuJoCo Tractability:** Clean convex/mesh rigid-body contact dynamics capable of 300–800 Hz single-core stepping (zero soft-body bottlenecks).
3. **Unambiguous Official Geometric Evaluators:** Every task ships with an exact, verifiable geometric success predicate in `abc_sim.task_eval` (no subjective VLM-only labels).
4. **Progressive Skill Ladder (Single-Arm → Bimanual → Reorientation → Precision → Clutter):** Together the 5 tasks cover pick-and-place, non-prehensile/wrist 180° reorientation, multi-bin color sorting with bimanual midline handoffs, sub-centimeter precision grasping, and multi-object tabletop clearing.
5. **High RL Upside Over Published Behavior Cloning (`ABC-DiT-XL`):** Prioritizing tasks where even an 8 GB Diffusion Transformer trained on 3.5k+ hours of demos struggles (0%–10% success), directly testing the core thesis that online RL discovers faster, more reliable policies than teleoperation imitation.

---

## 3. Why We Picked These Exact 5 Tasks

| # | ABC-130K Task (`XDOF/ABC-130k`) | Sim Task ID (`abc_sim`) | Real Train Episodes | Core Manipulation Challenge | Published ABC-DiT-XL BC Baseline | Why It Earned a Slot |
| :-: | :--- | :--- | :---: | :--- | :---: | :--- |
| **1** | `put_the_plastic_bottles_in_the_bin` | `put_plastic_bottles_in_bin` | **1,000+** *(16 public real eps downloaded)* | Bimanual orientation-aligned grasping of cylindrical bottles + tapered-bin placement | 92.5% SR / 97.0% prog *(20k ft)* | **Anchor & Real-to-Sim Calibration Task:** Publicly downloadable real YAM episodes allow direct 30 Hz open-loop real-to-sim trajectory alignment (`2.36°` joint RMSE) before scaling to RL. |
| **2** | `turn_the_mug_right_side_up` | `turn_mug_right_side_up` | **660** | Contact-rich 180° reorientation (`up_z: -1.0 → +1.0`) and stable upright set-down (`lift ≤ 3 cm`) | *(in 200k parent; no v3 per-task row)* | **Rotational Dexterity Test:** Pure XYZ pick-and-place fails completely; requires multi-phase wrist pitch/grasp sequencing and tests whether RL discovers faster flip motions than scripted/teleop trajectories. |
| **3** | `sort_the_legos_into_containers_by_color` | `sort_lego_blocks` | **1,000+** | Multi-object, 3-bin color classification + cross-table bimanual midline handoffs | **2.5% SR** / 74.5% prog *(400 chunks)* | **Long-Horizon & Bimanual Relay Test:** Small 10×10 cm bins punish drop inaccuracy; ABC's BC policy timed out at 97.5% failure. Tests object-centric RL scaling from 3 blocks to full 9–27 block clutter zero-shot. |
| **4** | `sort_the_screws_and_nuts_into_containers` | `sort_nuts_and_bolts` | **150** | Fine sub-centimeter precision grasping (`r_nut ≈ 1.0 cm`, `z = 75.6 cm`) + 2-bin separation | **0.0% SR** / 10.0% prog *(236 chunks)* | **Fine-Motor Precision Frontier:** Hardest small-object task in ABC (`0/40` BC trials!). Exposes real MuJoCo timestep/contact sensitivity (`dt=0.001s` needed for 10g steel nuts) and proves RL precision capability. |
| **5** | `sweep_away_the_paper_scraps_from_table` | `sweep_away_paper_scraps_from_table` | **483** | Multi-object tabletop clearing into a cylindrical garbage bin with distractor tools (brush/dustpan) | **7.5% SR** / 20.0% prog *(236 chunks)* | **Creative RL Local Minima Test:** Teleoperators struggle coordinating brush+dustpan (`7.5%` BC SR); RL can exploit agile bimanual pickup-and-drop directly into the bin to achieve dramatically higher speed and reliability. |

---

## 4. Scope Boundary
Every downstream artifact in this repository — environment wrappers, verification tests, RL training runs, checkpoints, and policy-quality evaluations — operates **strictly on these 5 tasks** using their unmodified official `abc_sim` MuJoCo scenes and geometric success evaluators.
