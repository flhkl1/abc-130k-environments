Objective: find 5 tasks on XDOF-ABC-130K trajectories. Build good SIM environments for them. Verify those SIM environments by running RL on them.

I first sought out what it meant for a SIM environment to be faithful.
First I had to precisely define the shape of the tasks and datasets under question.

First we verified from the paper that we used 2 6-DoF YAM arms + 2 1-DoF parallel jaw grippers (14-DoF total). Also from `states_actions.bin` found that data was arrayed as 28 float64 numbers per step `[14 states, 14 actions]` ordered as `[left_j1..6, left_grip, right_j1..6, right_grip]`, which is captured at 30 Hz.

Furthermore, actions are absolute joint-position targets in radians, and gripper values are normalized (0 closed, 1 open) which maps to `[0, 0.0475]` m per finger.

During this process we found that these real ABC-130K episodes record joint states and 3 RGB cameras but not 6-DoF object poses. At this point I had enough information to decide the tasks.

Out of 197 tasks, I read from the paper's Appendix A that there were 7 rough categories. Listed: {pick-and-place, fine pick-and-place, folding, insertion/ejection, tool use, sorting, tying/untying}. At this time, I want to situate my reasoning for picking these tasks in first principles thinking as well as what I believed to be the implicit goals from my conversation with Himanshu. The goal was to produce one to five environments where recorded actions led to comparable states in-sim as IRL. It seemed that there were longer term examples of cutting a carrot, playing chess, or some set of actions involved in building a PC (attaching screws to a standoff, etc.) as examples of our 1st draft ambition. Seeing as dexterous tasks were what we wanted to build towards, I decided to choose tasks from three first principles:
1. Rigid body contact (this is fast and stable in MuJoCo and better given my limited compute, which as a constraint I am currently solving)
2. Abundant real episodes (more data is better)
3. Clear geometric success check (so writing a reward function is easier)

We chose these 5 tasks, which fit the above criteria: {put_the_plastic_bottles_in_the_bin,
  sort_the_legos_into_containers_by_color,
  load_the_plates_into_the_dish_rack, turn_the_mug_right_side_up,
  sweep_away_the_paper_scraps_from_the_table}

To validate the pipeline end-to-end before scaling to all 5 tasks, we construct an initial prototype on the plastic bottles task.

My mental model is that we are trying to build a simulation of a task, which is a virtual copy of the real robot in some environment where there is also the object that reflects the task that has been done in the dataset. We would like it such that we can feed this digital robot action commands, and it will act as if it were in the real world. The current state of my understanding was to abstract RL to just letting the robot practice in some way so that it can succeed, such that it can transfer this ability to the real world in the future. In order to do this, we need the state and action data that comes from the specific trajectory that we identified in the dataset for that given task, as well as 6-DoF data for every single thing that is in the environment.

Naively we have that time-series `[state, action]` data. I understood from that that we had to use that 28-dimensional data as a ground-truth benchmark to calibrate the simulated robot's motors. I learned that this was called "system identification."
How it works: replay the action sequence in MuJoCo (physics sim), measure deviation of simulated joint angles from the real state (i.e., $s_{t+1} = f(s_t, a_t)$), and then "tune" the simulator's hidden control parameters until they match.

What this tuning implies is in MuJoCo, each motor (an `<actuator>` in MuJoCo) acts as a small physics equation, $\tau = k_p(a - q) - k_v\dot{q}$, that exposes some tunable parameters (stiffness ($k_p$), damping ($k_v$), torque limits, joint friction, and command delay + gravity compensation). So producing a "good" virtual robot basically reduces to producing faithful actuators. In practice this can be represented as:

$$L(\theta) = \text{RMSE}(\text{12 joint state angles})$$
$$\min_\theta L(\theta)$$
via a derivative-free optimizer (std. MuJoCo, it turns out, is not auto-diffable. Learned that in PyTorch or JAX, every operation is tracked so `loss.backward()` gets $\nabla_\theta L(\theta)$ automatically, but CPU MuJoCo is a C-compiled physics engine that takes $\theta$ and does not compute intermediate gradients so there is no `.backward()`).

This $\theta^*$ is literally a 7-dim config vector (`SimPhysicsConfig`) that defines how virtual YAM motors behave. Plugging this into MuJoCo effectively "calibrates" our virtual YAM robot whose motion tracks held-out real episodes (we found, 38% more accurately), with 0 phase lag.

So in summary a faithful virtual YAM robot is:
1. The 3D arm model, which is a CAD blueprint (`yam_bottles_scene.xml` + 19 `.stl` shape files from the robot maker)
2. 7 shared numbers, basically our $\theta^*$ (nuance here: there are 12 arm motors in the YAM robot of two types—big DM4340 motors on joints 1–3 and smaller DM4310 motors on joints 4–6, ×2 for bimanual—so sharing stiffness and damping ($k_p, k_v$) within each motor type (4 numbers) + arm-wide delay, smoothing, and gravity compensation means we avoid overfitting to our 4 small training episodes)

But a faithful virtual YAM robot is only one part of the equation. A robot also sits in its surrounding environment, which I learned is generally formalized (i.e., ANY MuJoCo environment) as two layers:
1. An XML file that declares for every object: a `<body>` tree, collision `<geom>` shapes (either a simple geometry like box or cylinder or a 3D `.obj`/`.stl` mesh), `<freejoint>`, mass, and friction,
which gets compiled into:
2. A Python class that loads that XML file into `MjModel`/`MjData`, resets object positions, steps physics on actions taken, and computes reward/success.

In that formalism, the rest of the environment can be defined as a set of objects, where each object has a `<body>` with a `<freejoint>` that evolves under 6-DoF rigid-body (because we chose them for this property) dynamics. At each substep (0.002 s), MuJoCo detects when collision `<geom>` shapes in the XML file touch, and solves for normal and friction contact forces using each geom's `friction`, `condim`, and contact stiffness (`solref`/`solimp`) so the robot can grasp, lift, and drop the objects.

The asymmetry here should immediately be obvious: while the virtual robot is well defined by its rigid skeleton in CAD and its motor dynamics $\theta^*$ can be system-ID'd directly from real `[state, action]` replay, we cannot similarly trivially define any other objects in the environment. Namely, any object (rigid-body) in an environment can be strictly defined by:

1. 3D shape (`.stl` file)
2. Initial state (starting 6-DoF pose: $(x, y, z, \text{quat})$ determining position/rotation, initial velocity)
3. Inertial properties: mass, center of mass, $3 \times 3$ inertia tensor (mass distribution)
4. Contact / surface parameters (how forces transfer on touch): friction and contact compliance / damping coefficients.

Clearly while we can hand-sculpt a CAD file for 3D shape of every object, and initial $(x, y, z)$ state can be approximated as well as rotation and initial velocity is 0, ABC-130K does not record real 6-DoF object trajectories. What is harder still to tell are inertial properties as well as contact/surface parameters, which are not present in the dataset at all.

You can imagine as a counterfactual that if we had those trajectories, we could simply spawn the simulated bottles at accurate initial $t=0$ positions, replay `action[t]`, and verify whether the simulated bottle actually gets manipulated in the way that's shown in the dataset. We could also run the same $\arg\min$ RMSE loop on the bottle mass, friction, and contact stiffness on those trajectories until simulated motion matches real object motion, and in the RL case we could feed those real episodes straight through state-based RL as full `(robot + object state, action, reward)` demonstrations.

So what to do.

The approach that we take in this first attempt is to do something called Domain Randomization. We basically say, okay, we have some idea (some hand-crafted approximation) of the object under question. We don't know exactly what the initial position is from the data, we don't have the 6-DoF path that matches to our `(state, action)` data from the robot, and we don't know parameters that define the contact physics. This basically defines a massive search space which we use RL to learn a policy invariant to all of these variables. So we randomize each of those unknown parameters.

How do we do this randomization? We use two parameter buckets and expand them via a training schedule.
We sort each of the parameters into ones for which we have ground-truth availability and ones for which this is unmeasured.

1. **Bucket 1 — Robot dynamics (data-anchored):** Even after calibrating $\theta^*$, our model still has `1.42°` held-out residual error and real hardware drifts over time (motors warm up, cables tug, and real lag varied by `~16 ms` between `real_put` and `real_throw`). So we center motor randomization on $\theta^*$ with tight, data-motivated jitter (`kp_scales ±15%`, `kv_scales ±15%`, `effective_delay_steps = max(0, 0.18 ± 0.5)` steps) rather than guessing blindly around an uncalibrated default.
2. **Bucket 2 — Unmeasured objects & contact (physical prior, no dataset ground truth):** Because ABC-130K lacks 6-DoF object trajectories, we initialize the bin and bottles to `amazon-far/abc`'s hand-authored `"home"` keyframe in `yam_bottles_scene.xml` (bin at `(0.70, 0.00, 0.76) m`, 4 lying bottles at `15 g` and friction `1.0`) and apply conservative physical starter jitter around those defaults (`bin_dxy ±3 cm`, `bottle_dxy ±4 cm` clipped to the reachable tabletop and clear of the bin, `bottle_yaw` $\in [-\pi, \pi]$, `bottle_mass_scale ±30%`, `bottle_friction_scale ±30%`). Crucially, these are unverified physical priors rather than data-identified bounds.

**Training schedule (learnability):** Rather than a third bucket of parameters, *learnability* governs how wide we open Buckets 1 and 2 during RL training. To avoid a chicken-and-egg collapse (where wide randomization yields zero reward and hides which parameter broke learning), you first verify learning at `randomize=False` (0% DR), then turn on and widen one parameter axis at a time—or automate widening via Automatic Domain Randomization (ADR) once policy success stays high at the boundary. As of currently writing this, we have not run RL or ADR yet; the starter ranges above are implemented in `env/abc_bottles_env.py` and verified for clean, drift-free resets ready for Stage-1 RL.

At this point, faithfully simulating our calibrated robot arm with data-given state-action pairs, paired with modelled task objects from reasonable priors, a geometric reward (which is easily defined by construction), and Domain Randomization over the environment unknowns as prescribed above, gives us a complete method for building an RL environment. The next step is to evaluate whether this RL environment is actually faithful.

How do we do this?

RL environments in real labs and academia (DeepMind, NVIDIA, ETH Zurich, Amazon FAR, Physical Intelligence, Boston Dynamics) are evaluated across three sequential gates:
1. **Gate 1 — Pre-Training Physics & Replay Sanity:** Deterministic resets, passive contact/energy stability, open-loop real-to-sim action replay, and bracketing the task between a ~0% zero/random-action floor and a ~100% scripted/privileged oracle ceiling.
2. **Gate 2 — In-Sim RL Trainability & Anti-Exploit Red-Teaming:** Training at least two distinct off-the-shelf RL algorithms (e.g., PPO and SAC) across multiple seeds (reported via `rliable` IQM + 95% bootstrap CIs) on a **decoupled binary task success metric**—not just shaped reward—then auditing top-scoring rollouts for simulator exploits (mesh interpenetration depth, Nyquist action chatter, torque/velocity saturation) and testing zero-shot transfer under perturbed solvers/timesteps (or a second physics engine).
3. **Gate 3 — Sim-to-Real Predictive Validity (True Gold Standard):** Evaluating a spectrum of 8–12 weak-to-strong policy checkpoints in both simulation and physical hardware to verify **policy-ranking correlation** (Pearson $r$ / Spearman $\rho \gtrsim 0.85\text{–}0.92$, low SIMPLER **MMRV**), matched perturbation failure modes, and low proprioceptive state-distribution mismatch (Wasserstein/MMD).

With current limitations we can't do Gate 3 yet (we don't have a physical YAM arm), so we explicitly do not claim real-world transfer.

As of Dec 22 11pm, we completed **Gate 1** (including bidirectional cross-task & 6-fold LOEO SysID generalization) and ran our first **Gate 2** RL + anti-exploit suite on `put_the_plastic_bottles_in_the_bin`:

### Gate 1 Out-of-Sample & Cross-Task SysID Generalization (`scripts/validate_unseen_real_episodes.py`)
- **6-Fold Leave-One-Episode-Out CV** (all 6 real episodes held out in turn): **6/6 folds improved** over baseline XML (`-27.8%` full-scene arm RMSE to `1.46°`, **`-54.4%` contact-free** to `0.87°`, and `0.0 ms` phase lag on all 6 folds).
- **Bidirectional Cross-Task Zero-Shot (`put ↔ throw`):** Wrist stiffness `kp_wrist` stayed within `8.22–8.24` (`0.27%` spread across disjoint tasks). Parameters fit *only* on slow placement (`put`) slashed unseen ballistic throwing error (`>=1.5 rad/s`) by **`-48.7%`** (within `0.006°` of the in-domain throwing oracle), and parameters fit *only* on throwing slashed unseen placement error by **`-37.7%`** (`-50.2%` contact-free).

### Gate 2 Results: Bracketing, Multi-Seed PPO/SAC, & Anti-Exploit Audit (`scripts/run_gate2_rl_eval.py`)
1. **Critical Physics Bug Caught & Fixed by Gate 2:** Running DR rollouts caught a MuJoCo bug in `ABCBottlesEnv._apply_randomization()`—scaling `model.body_mass`/`body_inertia` without calling `mujoco.mj_setConst()` left `body_invweight0` stale, causing **7/20 (35%) DR episodes** to diverge with `QACC/QVEL` NaN blowups. Fixing `mj_setConst()` upstream in `env/abc_bottles_env.py` eliminated instability (`0/20`) and restored DR Oracle success from `60% → 95%`.
2. **Floor vs. Ceiling Bracketing (20 eps each, identical 7D action space):**
   - Zero-action floor: **`0.0%`** binary `released_success` (return `0.74`).
   - Uniform-random floor: **`0.0%`** binary `released_success` (return `-5.92`).
   - Jacobian-IK Oracle ceiling: **`100.0%`** nominal (`randomize=False`, return `25.65`) and **`95.0%`** under Bucket 1+2 DR (`randomize=True`, return `23.87`).
3. **Multi-Seed RL Trainability (`rliable` IQM + 95% bootstrap CI, Stage-1 single bottle, `randomize=False`):**
   - **PPO (3 seeds × 150k steps):** Shaped return climbed `0.74 → 7.58 [4.45, 11.27]` IQM and hit **`100%` bilateral pinching** (and `100%` lifting to `7.7 cm` on seed 0), **yet binary `released_success` stayed `0.0% [0.0, 0.0]`**—trapped in a classic dense-reward grasp-and-hold local optimum without clearing the `0.943 m` bin rim.
   - **SAC (3 seeds × 60k steps):** Reached only `1.42 [1.03, 2.47]` IQM return (`0.0%` pinch / `0.0%` binary success) within 60k off-policy steps.
4. **Automated Anti-Exploit & Solver-Sensitivity Audit (10 eps each):**
   - **Genuine exploit caught:** Best PPO drove `left_lf_rot` into the rigid table plane (`14.7%` of steps `>5 mm` penetration, `14.7%` of steps saturating actuator torque to `100%`), whereas the IK Oracle had `0.8%` `>5 mm` penetration and `0.0%` torque saturation. Nyquist action chatter stayed clean (`<0.8%`) across all policies.
   - **Solver invariance & negative controls passed:** IK Oracle held **`100.0%`** success under both `dt/2` (`1/1200 s`) and `RK4` integration, and dropped cleanly to **`0.0%`** under both negative controls (`μ=0.08` low friction and `+5 steps` extra delay).

**Takeaway & Immediate Next Fixes:** Gate 2 did its exact job—catching both a real MuJoCo `mj_setConst` DR crash and PPO's table-bracing / grasp-hold local optimum *before* scaling compute or touching hardware. We subsequently wrapped all 5 rigid-body tasks behind a unified verified registry (`scripts/verify_all_envs.py`, `5/5 PASS`) and ran a bounded object-interaction transition audit.

### Phase 1 Contact-Anchored Open-Loop Object-Interaction Replay Audit (`scripts/validate_object_interaction.py`)
To test whether recorded real ABC-130K actions produce credible state transitions *around object interaction* (not just free-space arm motion) without physical YAM hardware, we extracted all `17` tabletop grasp-lift-release cycles from the 4 local `real_put` episodes (`10` held-out val) plus `5` `sim_put` reference cycles purely from recorded FK & gripper-stall signatures (`50.2–72.6 mm` real stall width), spawned a bottle on the tabletop beneath each cycle's grasp pose, and replayed recorded `actions[t]` **strictly open-loop** from 0.5 s pre-grasp through post-release:
- **Object-interaction replay closes the Gate-1 contact blind spot:** Compared to the default XML layout (`0.0%` pinch, `30.75 mm` gripper-stall RMSE), reconstructing initial bottle poses on calibrated $\theta^*$ achieves **`70.6%` pinch / `64.7%` delivery to release zone** (`12.23 mm` stall RMSE, `0.83°` loaded arm RMSE) at fixed XML radius `r=27 mm`, and **`82.3%` pinch / `76.5%` delivery** (`8.13 mm` stall RMSE, `0.84°` loaded vs. `0.79°` unloaded arm RMSE) with stall-matched PET bottle radii. On `sim_put` reference cycles, the same reconstruction hits **`100.0%` (5/5) pinch, lift, and delivery** (`4.71 mm` stall RMSE).
- **Causal SysID payoff on real object interactions:** Holding geometry identical (`stall-matched r`), Gate-1 calibrated $\theta^*$ outperforms uncalibrated Baseline XML (`29.41 Hz`) across every contact metric on `real_put`: **`82.3%` vs. `70.6%`** pinch capture, **`76.5%` vs. `52.9%`** retained delivery (**`80.0%` vs. `50.0%`** on held-out `real_val`), **`8.13` vs. `12.79 mm`** stall RMSE, and **`0.84°` vs. `2.21°`** loaded arm RMSE (`-62%`).
- **Physics & pose-sensitivity findings:** Lowering bottle-table friction (`μ_b = 0.4`, letting lying bottles self-center into closing jaws) raises open-loop real delivery to **`88.2%` (`15/17`)** (`6.30 mm` stall RMSE), while making the gripper too compliant (`kp_g = 60`) degrades delivery to `41.2%`. Perturbing initial bottle XY by `±1 / ±2 / ±3 cm` degrades real delivery smoothly (`76.5% → 75.0% → 67.7% → 52.9%`).
- **Remaining missing data / hardware access (no real transfer claimed):** (1) 3-camera RGB videos & `sim_put` `initial_qpos.npy` for vision-initialized full-scene replay, (2) real trajectories for the other 4 tasks (`lego_sorting`, `dishrack`, `mug_flip`, `sweep`), (3) motor torque/current logs to separate PET crushability from bottle diameter, and (4) physical i2rt YAM hardware for closed-loop Gate 3 ranking. See [results/object_interaction_report.md](results/object_interaction_report.md).

### Phase 2 Overnight Gate 3 Prep (`scripts/run_gate3_overnight.py`)
Upgraded `Stage1BottlesRLEnv` (`reward_version="gate3_clean"`, `anti_exploit_penalties=True`, `include_extra_obs=True`) to eliminate table-bracing/torque exploits and expose bottle yaw + rim-clearance targets for pure-RL training from scratch across **Baseline XML vs. Calibrated $\theta^*$** (`PPO` + `SAC`, Nominal → DR), followed by a **Sim-to-Surrogate-Real** predictive-validity benchmark (`Spearman ρ`, `Pearson r`, `SIMPLER MMRV` on an unseen `RK4` + stiction/delay/PET-size holdout domain) and **real ABC-130K proprioceptive alignment** (`Wasserstein-1` & `RBF-MMD` vs. `data/episodes/`).





