"""Executable formalization of simulation environment quality for real-robot datasets.

This module defines a principled, quantitative rubric for answering:
    "What makes a simulation environment 'good' for a real robot dataset task?"

It is grounded in sim-to-real robotics engineering for teleoperation datasets such as
ABC-130K (specifically bimanual i2rt YAM `put_the_plastic_bottles_in_the_bin`), where:
  - Robot proprioception (14-DoF joint/gripper positions), 14-DoF absolute position
    commands at 30 Hz, and multi-view RGB frames are MEASURED in real episodes.
  - Real 6-DoF object states (bottle poses, bin pose), contact forces, object mass/fill,
    and surface friction are UNMEASURED in real episodes.

The rubric evaluates four weighted dimensions:
  1. Schema & Control-Semantics Fidelity (weight 0.25)
  2. Kinematic & Dynamic Action-Replay Consistency (weight 0.35)
  3. Task-Geometry & Predicate Sufficiency (weight 0.20)
  4. RL-Readiness & Sim-to-Real Transfer Leverage (weight 0.20)

Usage from validation scripts (e.g., `scripts/replay_and_validate.py`):
    from env.formalization import (
        SchemaControlEvidence,
        ReplayConsistencyEvidence,
        TaskGeometryEvidence,
        RLReadinessEvidence,
        evaluate_environment_quality,
    )

    report = evaluate_environment_quality(
        schema_control=SchemaControlEvidence(...),
        replay_consistency=ReplayConsistencyEvidence(...),
        task_geometry=TaskGeometryEvidence(...),
        rl_readiness=RLReadinessEvidence(...),
    )
    report.write_artifacts("results/quality_scorecard.json", "results/quality_scorecard.md")
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

RUBRIC_VERSION = "1.0.0"

DEFAULT_DIMENSION_WEIGHTS: dict[str, float] = {
    "schema_control_semantics": 0.25,
    "kinematic_dynamic_replay": 0.35,
    "task_geometry_predicates": 0.20,
    "rl_readiness_sim2real": 0.20,
}


class QualityStatus(str, Enum):
    """Categorical audit outcome for a check, dimension, or overall report."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    UNVERIFIED = "UNVERIFIED"


class ObservabilityClass(str, Enum):
    """Explicitly distinguishes what is measured in real data vs sim-only."""

    MEASURED_IN_DATASET = "MEASURED_IN_DATASET"
    DERIVED_FROM_MODEL = "DERIVED_FROM_MODEL"
    UNMEASURED_IN_REAL = "UNMEASURED_IN_REAL"


@dataclass(frozen=True)
class RubricThresholds:
    """Explicit quantitative pass/warn thresholds for the 4-dimension rubric.

    Defaults are calibrated for a 30 Hz bimanual tabletop manipulator (~0.6 m arm reach,
    5.4 cm diameter plastic bottles, ~10 cm max gripper stroke).
    """

    # Dimension 1: Schema & Control Semantics
    control_rate_rel_err_pass: float = 0.025  # <= 2.5% rate mismatch (e.g., 17x2ms = 29.41 Hz vs 30 Hz)
    control_rate_rel_err_warn: float = 0.05  # <= 5% rate mismatch
    joint_limit_coverage_pass: float = 0.995  # >= 99.5% dataset samples in sim limits
    joint_limit_coverage_warn: float = 0.95  # >= 95.0%

    # Dimension 2: Kinematic & Dynamic Action-Replay Consistency
    arm_joint_rmse_pass_rad: float = 0.05  # ~2.9 deg mean joint RMSE
    arm_joint_rmse_warn_rad: float = 0.12  # ~6.9 deg
    ee_pos_rmse_pass_m: float = 0.020  # 2.0 cm (< 1x bottle radius of 2.7 cm)
    ee_pos_rmse_warn_m: float = 0.045  # 4.5 cm
    ee_rot_rmse_pass_rad: float = 0.10  # ~5.7 deg geodesic orientation error
    ee_rot_rmse_warn_rad: float = 0.25  # ~14.3 deg
    gripper_rmse_pass_norm: float = 0.05  # 5% of stroke (~2.5 mm/finger)
    gripper_rmse_warn_norm: float = 0.12  # 12% of stroke
    phase_lag_pass_steps: float = 1.0  # <= 1 tick (33 ms at 30 Hz)
    phase_lag_warn_steps: float = 2.5  # <= 2.5 ticks (83 ms at 30 Hz)

    # Dimension 3: Task-Geometry & Predicate Sufficiency
    bottle_settling_drift_pass_m: float = 0.005  # 5 mm resting stability
    bottle_settling_drift_warn_m: float = 0.020  # 20 mm
    reset_coverage_pass: float = 0.80
    reset_coverage_warn: float = 0.50

    # Dimension 4: RL-Readiness & Sim-to-Real Transfer Leverage
    physics_steps_per_sec_pass: float = 100.0  # >= 3.3x real-time at 30 Hz
    physics_steps_per_sec_warn: float = 30.0  # >= 1.0x real-time at 30 Hz


@dataclass
class StateAuditItem:
    """Documents real vs simulation observability for a physical state variable."""

    state_name: str
    observability: ObservabilityClass
    sim_available: bool
    real_available: bool
    impact_on_validation: str
    minimal_real_instrumentation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_name": self.state_name,
            "observability": self.observability.value,
            "sim_available": self.sim_available,
            "real_available": self.real_available,
            "impact_on_validation": self.impact_on_validation,
            "minimal_real_instrumentation": self.minimal_real_instrumentation,
        }


def default_abc130k_yam_bottles_state_audit() -> list[StateAuditItem]:
    """Canonical measured-vs-unmeasured state audit for ABC-130K YAM bottles task."""
    return [
        StateAuditItem(
            state_name="Arm joint positions (12-DoF, rad)",
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            sim_available=True,
            real_available=True,
            impact_on_validation="Primary ground truth for open-loop action replay and joint-limit checks.",
            minimal_real_instrumentation="Already logged at 30 Hz in states_actions.bin.",
        ),
        StateAuditItem(
            state_name="Gripper aperture (2-DoF, normalized [0, 1])",
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            sim_available=True,
            real_available=True,
            impact_on_validation="Validates finger stroke scaling, sign convention, and PD tracking.",
            minimal_real_instrumentation="Already logged; verify linear calibration against millimeter caliper at 0/50/100%.",
        ),
        StateAuditItem(
            state_name="Commanded joint/gripper targets (14-DoF, 30 Hz)",
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            sim_available=True,
            real_available=True,
            impact_on_validation="Drives deterministic open-loop replay; exposes real tracking lag vs sim PD.",
            minimal_real_instrumentation="Already logged; log actuator send/recv timestamps for sub-tick delay ID.",
        ),
        StateAuditItem(
            state_name="End-effector TCP / grasp-site 6-DoF pose",
            observability=ObservabilityClass.DERIVED_FROM_MODEL,
            sim_available=True,
            real_available=False,
            impact_on_validation="Computed via MuJoCo FK on real vs sim joint trajectories; catches link-length/frame bugs.",
            minimal_real_instrumentation="Spot-check 3-5 static poses with checkerboard/AprilTag on wrist if kinematic bias suspected.",
        ),
        StateAuditItem(
            state_name="Joint velocities & motor torques (14-DoF)",
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            sim_available=True,
            real_available=False,
            impact_on_validation="Prevents direct torque/friction/damping system ID; must infer PD mismatch from position lag.",
            minimal_real_instrumentation="Log Damiao DM4340/DM4310 motor velocity & current feedback during a 60 s chirp/step ID sweep.",
        ),
        StateAuditItem(
            state_name="Plastic bottle 6-DoF poses (up to 4 bottles)",
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            sim_available=True,
            real_available=False,
            impact_on_validation="Open-loop replay cannot assert real bottle pick/drop contact fidelity; only kinematics/dynamics of robot are verified.",
            minimal_real_instrumentation="Calibrated top D405 RGB-D + lightweight 2D/3D bottle detector or AprilTag on cap for eval-time pose logging.",
        ),
        StateAuditItem(
            state_name="Orange bin 6-DoF pose & geometry",
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            sim_available=True,
            real_available=False,
            impact_on_validation="Bin placement and sliding resistance are modeled from visual inspection rather than measured trajectory.",
            minimal_real_instrumentation="Tape fiducial / measure bin center (x, y) on table grid and weigh bin once with kitchen scale.",
        ),
        StateAuditItem(
            state_name="Bottle mass, residual liquid, crush compliance, & surface friction",
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            sim_available=True,
            real_available=False,
            impact_on_validation="Rigid-body sim approximates thin-walled PET deformation; grasp force transfer requires DR and real check.",
            minimal_real_instrumentation="Weigh representative bottles (empty/crushed), measure slip angle on table, and run 1-bottle real grasp check.",
        ),
        StateAuditItem(
            state_name="Camera extrinsics & intrinsics (top/left/right D405)",
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            sim_available=True,
            real_available=False,
            impact_on_validation="RGB frames exist in dataset, but sim-to-real visual alignment requires extrinsic/FOV calibration check.",
            minimal_real_instrumentation="Capture 1 checkerboard frame per camera (top, left, right) on known table pose + export RealSense intrinsics.",
        ),
    ]


@dataclass
class MetricCheck:
    """Single executable check inside a rubric dimension."""

    name: str
    value: Any
    unit: str
    target_pass: str
    target_warn: str
    status: QualityStatus
    observability: ObservabilityClass
    score_0_100: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "target_pass": self.target_pass,
            "target_warn": self.target_warn,
            "status": self.status.value,
            "observability": self.observability.value,
            "score_0_100": round(self.score_0_100, 2),
            "notes": self.notes,
        }


@dataclass
class DimensionScore:
    """Aggregated evaluation result for one rubric dimension."""

    dimension_id: str
    name: str
    weight: float
    score: float
    status: QualityStatus
    checks: list[MetricCheck]
    summary: str
    gaps: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension_id": self.dimension_id,
            "name": self.name,
            "weight": self.weight,
            "score": round(self.score, 2),
            "status": self.status.value,
            "summary": self.summary,
            "checks": [c.to_dict() for c in self.checks],
            "gaps": list(self.gaps),
            "recommendations": list(self.recommendations),
        }


@dataclass
class SchemaControlEvidence:
    """Inputs for Dimension 1: Schema & Control-Semantics Fidelity."""

    dof_count_expected: int = 14
    dof_count_actual: int = 14
    dof_ordering_verified: bool = False
    units_verified: bool = False
    action_semantics: str = "absolute_joint_position_targets"
    action_semantics_verified: bool = False
    frame_conventions_verified: bool = False
    gripper_mapping_verified: bool = False
    dataset_control_hz: float = 30.0
    sim_control_hz: float = 30.0
    sim_substeps_per_control_step: int = 17
    joint_limits_coverage_frac: float | None = None
    notes: str = ""


@dataclass
class ReplayConsistencyEvidence:
    """Inputs for Dimension 2: Kinematic & Dynamic Action-Replay Consistency."""

    num_episodes_evaluated: int = 0
    num_steps_evaluated: int = 0
    arm_joint_rmse_rad: float | None = None
    arm_joint_p95_rad: float | None = None
    arm_joint_max_abs_rad: float | None = None
    per_joint_rmse_rad: dict[str, float] = field(default_factory=dict)
    ee_pos_rmse_m: float | None = None
    ee_pos_p95_m: float | None = None
    ee_rot_rmse_rad: float | None = None
    gripper_rmse_norm: float | None = None
    gripper_open_space_rmse_norm: float | None = None
    optimal_phase_lag_steps: float | None = None
    lag_compensated_joint_rmse_rad: float | None = None
    command_tracking_residual_real_rad: float | None = None
    command_tracking_residual_sim_rad: float | None = None
    real_vs_sim_split: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


@dataclass
class TaskGeometryEvidence:
    """Inputs for Dimension 3: Task-Geometry & Predicate Sufficiency."""

    contact_stability_verified: bool = False
    max_bottle_settling_drift_m: float | None = None
    grasp_lift_place_sanity_verified: bool = False
    success_predicate_implemented: bool = False
    success_predicate_edge_cases_tested: bool = False
    reset_distribution_randomized: bool = False
    reset_coverage_score: float | None = None
    unmeasured_real_states_documented: bool = True
    missing_measurements_audit: list[StateAuditItem] = field(
        default_factory=default_abc130k_yam_bottles_state_audit
    )
    notes: str = ""


@dataclass
class RLReadinessEvidence:
    """Inputs for Dimension 4: RL-Readiness & Sim-to-Real Transfer Leverage."""

    gymnasium_api_compliant: bool = False
    steps_per_sec_physics: float | None = None
    steps_per_sec_with_rgb: float | None = None
    deterministic_seeding_verified: bool = False
    dense_sparse_reward_aligned: bool = False
    domain_randomization_hook_available: bool = False
    dr_tied_to_replay_diagnostics: bool = False
    real_transfer_claimed: bool = False
    real_hardware_eval_completed: bool = False
    notes: str = ""


@dataclass
class EnvironmentQualityReport:
    """Complete executable scorecard evaluating a sim environment against real data."""

    env_name: str
    task_name: str
    dataset_name: str
    rubric_version: str
    generated_at_utc: str
    overall_score: float
    overall_status: QualityStatus
    dimensions: list[DimensionScore]
    state_observability_audit: list[StateAuditItem]
    targeted_dr_recommendations: list[dict[str, Any]]
    validation_scope_disclaimer: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_name": self.env_name,
            "task_name": self.task_name,
            "dataset_name": self.dataset_name,
            "rubric_version": self.rubric_version,
            "generated_at_utc": self.generated_at_utc,
            "overall_score": round(self.overall_score, 2),
            "overall_status": self.overall_status.value,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "state_observability_audit": [s.to_dict() for s in self.state_observability_audit],
            "targeted_dr_recommendations": list(self.targeted_dr_recommendations),
            "validation_scope_disclaimer": self.validation_scope_disclaimer,
            "metadata": dict(self.metadata),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def to_markdown(self) -> str:
        """Render a structured Markdown scorecard suitable for reports and CI artifacts."""
        lines: list[str] = [
            f"# Environment Quality Scorecard: `{self.env_name}`",
            "",
            f"- **Task**: `{self.task_name}`",
            f"- **Dataset**: `{self.dataset_name}`",
            f"- **Rubric Version**: `{self.rubric_version}`",
            f"- **Generated (UTC)**: `{self.generated_at_utc}`",
            f"- **Overall Score**: **{self.overall_score:.1f} / 100.0** (`{self.overall_status.value}`)",
            "",
            "## 1. Dimension Summary",
            "",
            "| Dimension | Weight | Score (/100) | Status | Summary |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
        for dim in self.dimensions:
            lines.append(
                f"| {dim.name} | {dim.weight:.2f} | {dim.score:.1f} | **{dim.status.value}** | {dim.summary} |"
            )

        lines.extend(["", "## 2. Quantitative Check Breakdown", ""])
        for dim in self.dimensions:
            lines.append(f"### {dim.name} (`{dim.status.value}`, {dim.score:.1f}/100)")
            lines.append("")
            lines.append("| Check | Measured Value | Pass Target | Warn Target | Observability | Status | Notes |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
            for chk in dim.checks:
                val_str = _format_value(chk.value, chk.unit)
                lines.append(
                    f"| {chk.name} | {val_str} | {chk.target_pass} | {chk.target_warn} "
                    f"| `{chk.observability.value}` | **{chk.status.value}** | {chk.notes} |"
                )
            if dim.gaps:
                lines.append("")
                lines.append("**Identified Gaps:**")
                for gap in dim.gaps:
                    lines.append(f"- {gap}")
            if dim.recommendations:
                lines.append("")
                lines.append("**Actionable Recommendations:**")
                for rec in dim.recommendations:
                    lines.append(f"- {rec}")
            lines.append("")

        lines.extend(
            [
                "## 3. Measured vs. Unmeasured State Observability Audit",
                "",
                "| State Variable | Observability | Sim | Real | Validation Impact | Minimal Real Instrumentation |",
                "| :--- | :---: | :---: | :---: | :--- | :--- |",
            ]
        )
        for item in self.state_observability_audit:
            lines.append(
                f"| {item.state_name} | `{item.observability.value}` "
                f"| {'Yes' if item.sim_available else 'No'} | {'Yes' if item.real_available else 'No'} "
                f"| {item.impact_on_validation} | {item.minimal_real_instrumentation} |"
            )

        lines.extend(
            [
                "",
                "## 4. Targeted Domain Randomization Parameterization (Replay-Driven)",
                "",
                "| Parameter / Lever | Evidence Driver | Recommended Range | Priority | Rationale |",
                "| :--- | :--- | :--- | :---: | :--- |",
            ]
        )
        for rec in self.targeted_dr_recommendations:
            lines.append(
                f"| `{rec['parameter']}` | {rec['evidence_driver']} | {rec['recommended_range']} "
                f"| **{rec['priority']}** | {rec['rationale']} |"
            )

        lines.extend(
            [
                "",
                "## 5. Validation Scope & Sim-to-Real Caveat",
                "",
                f"> {self.validation_scope_disclaimer}",
                "",
            ]
        )
        return "\n".join(lines)

    def write_artifacts(
        self,
        json_path: str | Path,
        markdown_path: str | Path | None = None,
    ) -> tuple[Path, Path | None]:
        """Persist JSON and optional Markdown scorecards to disk."""
        jpath = Path(json_path)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(self.to_json() + "\n", encoding="utf-8")

        mpath: Path | None = None
        if markdown_path is not None:
            mpath = Path(markdown_path)
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(self.to_markdown(), encoding="utf-8")
        return jpath, mpath


# ---------------------------------------------------------------------------
# Scoring Helpers
# ---------------------------------------------------------------------------


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float, np.floating, np.integer)) and math.isfinite(float(val))


def _format_value(value: Any, unit: str) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "True" if value else "False"
    if _is_finite_number(value):
        v = float(value)
        if abs(v) >= 100.0 or (abs(v) > 0 and v.is_integer() and unit in ("DoF", "steps", "episodes")):
            num_str = f"{v:.1f}" if not v.is_integer() else f"{int(v)}"
        elif abs(v) >= 1.0:
            num_str = f"{v:.3f}"
        else:
            num_str = f"{v:.4f}"
        return f"{num_str} {unit}".strip()
    return f"{value} {unit}".strip()


def _score_upper_bound(
    name: str,
    value: float | None,
    unit: str,
    pass_max: float,
    warn_max: float,
    observability: ObservabilityClass,
    notes: str = "",
) -> MetricCheck:
    """Lower-is-better metric (e.g., RMSE, phase lag, drift)."""
    target_pass = f"<= {pass_max:g} {unit}".strip()
    target_warn = f"<= {warn_max:g} {unit}".strip()
    if value is None or not _is_finite_number(value):
        return MetricCheck(
            name=name,
            value=None,
            unit=unit,
            target_pass=target_pass,
            target_warn=target_warn,
            status=QualityStatus.UNVERIFIED,
            observability=observability,
            score_0_100=0.0,
            notes=notes or "Not yet measured.",
        )

    v = abs(float(value))
    if v <= pass_max:
        # 100 at 0 error, 85 at pass_max
        frac = 0.0 if pass_max <= 0 else min(1.0, v / pass_max)
        score = 100.0 - 15.0 * frac
        status = QualityStatus.PASS
    elif v <= warn_max:
        # 85 down to 55 across [pass_max, warn_max]
        span = max(warn_max - pass_max, 1e-12)
        frac = (v - pass_max) / span
        score = 85.0 - 30.0 * frac
        status = QualityStatus.WARN
    else:
        # Decay smoothly from 50 toward 0 beyond warn_max
        excess = (v - warn_max) / max(warn_max, 1e-12)
        score = max(0.0, 50.0 * math.exp(-excess))
        status = QualityStatus.FAIL

    return MetricCheck(
        name=name,
        value=float(value),
        unit=unit,
        target_pass=target_pass,
        target_warn=target_warn,
        status=status,
        observability=observability,
        score_0_100=score,
        notes=notes,
    )


def _score_lower_bound(
    name: str,
    value: float | None,
    unit: str,
    pass_min: float,
    warn_min: float,
    observability: ObservabilityClass,
    notes: str = "",
) -> MetricCheck:
    """Higher-is-better metric (e.g., stepping rate, limit coverage)."""
    target_pass = f">= {pass_min:g} {unit}".strip()
    target_warn = f">= {warn_min:g} {unit}".strip()
    if value is None or not _is_finite_number(value):
        return MetricCheck(
            name=name,
            value=None,
            unit=unit,
            target_pass=target_pass,
            target_warn=target_warn,
            status=QualityStatus.UNVERIFIED,
            observability=observability,
            score_0_100=0.0,
            notes=notes or "Not yet measured.",
        )

    v = float(value)
    if v >= pass_min:
        score = 100.0
        status = QualityStatus.PASS
    elif v >= warn_min:
        span = max(pass_min - warn_min, 1e-12)
        frac = (v - warn_min) / span
        score = 60.0 + 25.0 * frac
        status = QualityStatus.WARN
    else:
        ratio = max(0.0, v / max(warn_min, 1e-12))
        score = 50.0 * min(1.0, ratio)
        status = QualityStatus.FAIL

    return MetricCheck(
        name=name,
        value=v,
        unit=unit,
        target_pass=target_pass,
        target_warn=target_warn,
        status=status,
        observability=observability,
        score_0_100=score,
        notes=notes,
    )


def _score_bool(
    name: str,
    passed: bool,
    observability: ObservabilityClass,
    fail_is_warn: bool = False,
    notes: str = "",
) -> MetricCheck:
    if passed:
        status = QualityStatus.PASS
        score = 100.0
    elif fail_is_warn:
        status = QualityStatus.WARN
        score = 55.0
    else:
        status = QualityStatus.FAIL
        score = 0.0
    return MetricCheck(
        name=name,
        value=bool(passed),
        unit="",
        target_pass="True",
        target_warn="True" if not fail_is_warn else "Optional",
        status=status,
        observability=observability,
        score_0_100=score,
        notes=notes,
    )


def _aggregate_checks(checks: Sequence[MetricCheck], critical_names: set[str] | None = None) -> tuple[float, QualityStatus]:
    """Combine check scores and statuses into a dimension score and gate status."""
    if not checks:
        return 0.0, QualityStatus.UNVERIFIED

    critical_names = critical_names or set()
    evaluated = [c for c in checks if c.status != QualityStatus.UNVERIFIED]
    if not evaluated:
        return 0.0, QualityStatus.UNVERIFIED

    mean_score = sum(c.score_0_100 for c in evaluated) / len(evaluated)
    # Apply mild penalty if some checks are still unverified
    unverified_count = len(checks) - len(evaluated)
    if unverified_count > 0:
        coverage = len(evaluated) / len(checks)
        mean_score *= 0.5 + 0.5 * coverage

    if any(c.status == QualityStatus.FAIL and c.name in critical_names for c in checks):
        return mean_score, QualityStatus.FAIL
    if any(c.status == QualityStatus.FAIL for c in checks):
        return mean_score, QualityStatus.FAIL if mean_score < 60.0 else QualityStatus.WARN
    if unverified_count > 0 or any(c.status == QualityStatus.WARN for c in checks):
        return mean_score, QualityStatus.WARN
    return mean_score, QualityStatus.PASS


# ---------------------------------------------------------------------------
# Signal Alignment Utility (Reusable by Validation Scripts)
# ---------------------------------------------------------------------------


def compute_phase_lag_steps(
    sim_traj: np.ndarray,
    real_traj: np.ndarray,
    max_lag_steps: int = 10,
) -> tuple[int, float]:
    """Estimate integer control-step lag minimizing L2 error between sim and real trajectories.

    Convention:
        Positive lag `k > 0` means `sim_traj[t]` best matches `real_traj[t + k]`
        (i.e., the REAL robot lags the SIM robot by `k` control ticks, typical when real
        hardware has unmodeled communication/actuator delay or softer PD tracking).
        Negative lag `k < 0` means SIM lags REAL by `|k|` control ticks.

    Args:
        sim_traj: Array of shape `(T, D)` simulated joint trajectories.
        real_traj: Array of shape `(T, D)` real measured joint trajectories.
        max_lag_steps: Maximum absolute lag (in control steps) to search.

    Returns:
        Tuple `(best_lag_steps, lag_compensated_rmse)`.
    """
    sim = np.asarray(sim_traj, dtype=np.float64)
    real = np.asarray(real_traj, dtype=np.float64)
    if sim.shape != real.shape or sim.ndim != 2 or sim.shape[0] < 3:
        raise ValueError(
            f"Expected matching 2D arrays of length >= 3; got sim={sim.shape}, real={real.shape}."
        )

    t_len = sim.shape[0]
    bound = min(int(max_lag_steps), t_len // 4)
    best_lag = 0
    best_rmse = float("inf")

    for lag in range(-bound, bound + 1):
        if lag > 0:
            diff = sim[:-lag] - real[lag:]
        elif lag < 0:
            diff = sim[-lag:] - real[:lag]
        else:
            diff = sim - real
        rmse = float(np.sqrt(np.mean(diff * diff)))
        if rmse < best_rmse - 1e-12 or (abs(rmse - best_rmse) <= 1e-12 and abs(lag) < abs(best_lag)):
            best_rmse = rmse
            best_lag = lag

    return best_lag, best_rmse


# ---------------------------------------------------------------------------
# Targeted Domain Randomization Synthesizer (Replay-Driven)
# ---------------------------------------------------------------------------


def derive_targeted_dr_recommendations(
    replay: ReplayConsistencyEvidence,
    thresholds: RubricThresholds = RubricThresholds(),
) -> list[dict[str, Any]]:
    """Map measured replay discrepancy modes to concrete, non-ad-hoc DR ranges.

    Instead of blindly randomizing every physics parameter, each DR lever is explicitly
    anchored either to a measured replay error mode (e.g., transport delay, wrist vs base
    actuator tracking mismatch, gripper aperture error) or to an explicitly identified
    unmeasured real physical state (bottle mass/radius/friction, bin pose).
    """
    recs: list[dict[str, Any]] = []

    # 1. Action transport / communication delay from measured phase lag
    lag = replay.optimal_phase_lag_steps
    if lag is not None and _is_finite_number(lag):
        abs_lag = abs(float(lag))
        max_delay_ticks = max(1, int(math.ceil(abs_lag)) + 1)
        priority = "HIGH" if abs_lag >= thresholds.phase_lag_pass_steps else "MEDIUM"
        recs.append(
            {
                "parameter": "action_latency_ticks (30 Hz control buffer)",
                "evidence_driver": f"Measured optimal phase lag = {float(lag):+.2f} steps ({float(lag) * 33.33:+.1f} ms)",
                "recommended_range": f"Discrete delay in [0, {max_delay_ticks}] ticks (0–{max_delay_ticks * 33.3:.0f} ms) + sub-tick jitter",
                "priority": priority,
                "rationale": (
                    "Compensates for real USB/CAN bus latency and teleop/controller pipeline lag "
                    "between 30 Hz command issuance and observable joint response."
                ),
            }
        )
    else:
        recs.append(
            {
                "parameter": "action_latency_ticks (30 Hz control buffer)",
                "evidence_driver": "Phase lag unmeasured (pending replay validation)",
                "recommended_range": "Discrete delay in [0, 2] ticks (0–66.7 ms)",
                "priority": "MEDIUM",
                "rationale": "Default conservative latency bracket until cross-correlation lag is measured.",
            }
        )

    # 2. Actuator PD stiffness/damping & joint friction from arm RMSE and per-joint breakdown
    dm4340_errs = [v for k, v in replay.per_joint_rmse_rad.items() if any(j in k for j in ("joint1", "joint2", "joint3"))]
    dm4310_errs = [v for k, v in replay.per_joint_rmse_rad.items() if any(j in k for j in ("joint4", "joint5", "joint6"))]
    base_rmse = float(np.mean(dm4340_errs)) if dm4340_errs else replay.arm_joint_rmse_rad
    wrist_rmse = float(np.mean(dm4310_errs)) if dm4310_errs else replay.arm_joint_rmse_rad

    if replay.arm_joint_rmse_rad is not None and _is_finite_number(replay.arm_joint_rmse_rad):
        arm_err = float(replay.arm_joint_rmse_rad)
        wide = arm_err > thresholds.arm_joint_rmse_pass_rad
        kp_scale = "[0.65, 1.35]x nominal" if wide else "[0.80, 1.20]x nominal"
        kv_scale = "[0.60, 1.50]x nominal" if wide else "[0.75, 1.30]x nominal"
        fric_range = "[0.05, 0.35] N·m" if wide else "[0.05, 0.20] N·m"
        driver_parts = [f"Mean arm joint RMSE = {arm_err:.4f} rad"]
        if dm4340_errs and dm4310_errs:
            driver_parts.append(f"DM4340(j1-3)={base_rmse:.4f} vs DM4310(j4-6)={wrist_rmse:.4f} rad")
        if replay.lag_compensated_joint_rmse_rad is not None:
            driver_parts.append(f"lag-comp RMSE={replay.lag_compensated_joint_rmse_rad:.4f} rad")
        recs.append(
            {
                "parameter": "actuator_kp, actuator_kv, joint_frictionloss",
                "evidence_driver": "; ".join(driver_parts),
                "recommended_range": f"kp {kp_scale}, kv {kv_scale}, frictionloss {fric_range}",
                "priority": "HIGH" if wide else "MEDIUM",
                "rationale": (
                    "Bridges lag-compensated tracking residual between MuJoCo implicit PD "
                    "and real Damiao DM4340/DM4310 motor controller compliance and stiction."
                ),
            }
        )
    else:
        recs.append(
            {
                "parameter": "actuator_kp, actuator_kv, joint_frictionloss",
                "evidence_driver": "Arm joint RMSE unmeasured (pending replay validation)",
                "recommended_range": "kp [0.75, 1.25]x, kv [0.70, 1.35]x, frictionloss [0.05, 0.25] N·m",
                "priority": "HIGH",
                "rationale": "Standard actuator compliance bracket pending replay-measured residual.",
            }
        )

    # 3. Gripper compliance & aperture calibration
    g_err = (
        replay.gripper_open_space_rmse_norm
        if replay.gripper_open_space_rmse_norm is not None
        else replay.gripper_rmse_norm
    )
    if g_err is not None and _is_finite_number(g_err):
        g_val = float(g_err)
        g_wide = g_val > thresholds.gripper_rmse_pass_norm
        recs.append(
            {
                "parameter": "gripper_kp, finger_friction, aperture_offset",
                "evidence_driver": f"Normalized gripper RMSE = {g_val:.4f} ({g_val * 100:.1f}% stroke)",
                "recommended_range": (
                    "gripper kp [0.5, 1.3]x, pad friction [2.0, 5.0], aperture bias +/- 0.04 norm"
                    if g_wide
                    else "gripper kp [0.75, 1.25]x, pad friction [2.5, 4.5], aperture bias +/- 0.02 norm"
                ),
                "priority": "HIGH" if g_wide else "MEDIUM",
                "rationale": (
                    "Covers finger compliance under deformable PET bottle squeeze and stroke-calibration "
                    "mismatch between normalized [0, 1] dataset commands and MuJoCo slide joints."
                ),
            }
        )
    else:
        recs.append(
            {
                "parameter": "gripper_kp, finger_friction, aperture_offset",
                "evidence_driver": "Gripper RMSE unmeasured (pending replay validation)",
                "recommended_range": "gripper kp [0.6, 1.25]x, pad friction [2.5, 4.5], aperture bias +/- 0.03 norm",
                "priority": "MEDIUM",
                "rationale": "Accounts for parallel-jaw compliance and finger-pad friction uncertainty.",
            }
        )

    # 4. Unmeasured object physics (explicitly tied to observability audit, NOT guessed from robot replay)
    recs.append(
        {
            "parameter": "bottle_mass, bottle_radius, bottle_table_friction",
            "evidence_driver": "UNMEASURED_IN_REAL (bottle 6-DoF, fill, crushability, and friction absent in ABC-130K)",
            "recommended_range": "mass [0.012, 0.080] kg (empty to ~10% liquid), radius [0.024, 0.033] m, sliding friction [0.4, 1.4]",
            "priority": "HIGH",
            "rationale": (
                "Prevents policy overfitting to 15 g rigid ideal cylinders when real bottles vary in "
                "diameter, denting, rolling resistance, and center-of-mass."
            ),
        }
    )

    # 5. Unmeasured scene geometry & camera alignment
    ee_err = replay.ee_pos_rmse_m
    ee_note = (
        f"FK EE pos RMSE = {float(ee_err) * 1000:.1f} mm + UNMEASURED bin/camera extrinsics"
        if ee_err is not None and _is_finite_number(ee_err)
        else "UNMEASURED_IN_REAL bin pose & camera extrinsics"
    )
    recs.append(
        {
            "parameter": "bin_xy_jitter, table_height_offset, wrist_camera_extrinsics (for RGB distillation)",
            "evidence_driver": ee_note,
            "recommended_range": "bin XY +/- 0.04 m, yaw +/- 15 deg, table Z +/- 0.005 m; cam pos +/- 1 cm / rot +/- 2 deg",
            "priority": "MEDIUM",
            "rationale": (
                "Absorbs uncalibrated table/bin shifts and residual EE positioning error so grasps "
                "and bin drops remain robust without real-time 6-DoF object tracking."
            ),
        }
    )

    return recs


# ---------------------------------------------------------------------------
# Dimension Evaluators
# ---------------------------------------------------------------------------


def _evaluate_schema_control(
    ev: SchemaControlEvidence,
    th: RubricThresholds,
) -> DimensionScore:
    rate_rel_err = abs(ev.sim_control_hz - ev.dataset_control_hz) / max(ev.dataset_control_hz, 1e-9)
    checks = [
        _score_bool(
            name="DoF count exact match",
            passed=(ev.dof_count_actual == ev.dof_count_expected),
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes=f"actual={ev.dof_count_actual}, expected={ev.dof_count_expected}",
        ),
        _score_bool(
            name="DoF ordering verified (L_j1..6, L_g, R_j1..6, R_g)",
            passed=ev.dof_ordering_verified,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes="Must match states_actions.bin 14D layout exactly.",
        ),
        _score_bool(
            name="Units & gripper mapping verified",
            passed=(ev.units_verified and ev.gripper_mapping_verified),
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes="Arm joints in radians; gripper [0,1] -> [0, 0.0475] m finger slide (GRIPPER_MAX_OPEN).",
        ),
        _score_bool(
            name="Action semantics verified",
            passed=ev.action_semantics_verified,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes=f"Declared semantics: {ev.action_semantics}",
        ),
        _score_bool(
            name="Kinematic frame conventions verified",
            passed=ev.frame_conventions_verified,
            observability=ObservabilityClass.DERIVED_FROM_MODEL,
            notes="Base frames, joint axes, and left/right arm symmetry.",
        ),
        _score_upper_bound(
            name="Control rate relative error",
            value=rate_rel_err,
            unit="ratio",
            pass_max=th.control_rate_rel_err_pass,
            warn_max=th.control_rate_rel_err_warn,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes=f"sim={ev.sim_control_hz:.2f} Hz vs dataset={ev.dataset_control_hz:.2f} Hz ({ev.sim_substeps_per_control_step} substeps/tick)",
        ),
        _score_lower_bound(
            name="Dataset joint-limit coverage in sim",
            value=ev.joint_limits_coverage_frac,
            unit="frac",
            pass_min=th.joint_limit_coverage_pass,
            warn_min=th.joint_limit_coverage_warn,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes="Fraction of real dataset joint samples strictly inside MuJoCo joint limits.",
        ),
    ]

    score, status = _aggregate_checks(
        checks,
        critical_names={
            "DoF count exact match",
            "DoF ordering verified (L_j1..6, L_g, R_j1..6, R_g)",
            "Action semantics verified",
        },
    )
    gaps: list[str] = []
    recs: list[str] = []
    for c in checks:
        if c.status in (QualityStatus.FAIL, QualityStatus.WARN, QualityStatus.UNVERIFIED):
            gaps.append(f"{c.name}: {c.status.value} ({_format_value(c.value, c.unit)})")
    if ev.joint_limits_coverage_frac is not None and ev.joint_limits_coverage_frac < th.joint_limit_coverage_pass:
        recs.append("Inspect out-of-range dataset joint samples and confirm URDF/MJCF joint limits or zero-offsets.")
    if rate_rel_err > th.control_rate_rel_err_pass:
        recs.append("Adjust MuJoCo timestep / substeps so effective control frequency matches 30.0 Hz (33.33 ms/step).")

    summary = (
        f"Schema & control interface ({ev.dof_count_actual} DoF, {ev.sim_control_hz:.1f} Hz, "
        f"{ev.action_semantics}) — {status.value}."
    )
    if ev.notes:
        summary = f"{summary} {ev.notes}"

    return DimensionScore(
        dimension_id="schema_control_semantics",
        name="1. Schema & Control-Semantics Fidelity",
        weight=DEFAULT_DIMENSION_WEIGHTS["schema_control_semantics"],
        score=score,
        status=status,
        checks=checks,
        summary=summary,
        gaps=gaps,
        recommendations=recs,
    )


def _evaluate_replay_consistency(
    ev: ReplayConsistencyEvidence,
    th: RubricThresholds,
) -> DimensionScore:
    checks = [
        _score_upper_bound(
            name="Open-loop arm joint RMSE (12-DoF)",
            value=ev.arm_joint_rmse_rad,
            unit="rad",
            pass_max=th.arm_joint_rmse_pass_rad,
            warn_max=th.arm_joint_rmse_warn_rad,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes=(
                f"n_ep={ev.num_episodes_evaluated}, n_steps={ev.num_steps_evaluated}"
                + (f", p95={ev.arm_joint_p95_rad:.4f} rad" if ev.arm_joint_p95_rad is not None else "")
            ),
        ),
        _score_upper_bound(
            name="FK end-effector position RMSE (L/R)",
            value=ev.ee_pos_rmse_m,
            unit="m",
            pass_max=th.ee_pos_rmse_pass_m,
            warn_max=th.ee_pos_rmse_warn_m,
            observability=ObservabilityClass.DERIVED_FROM_MODEL,
            notes=(
                f"p95={ev.ee_pos_p95_m:.4f} m"
                if ev.ee_pos_p95_m is not None
                else "Computed via MuJoCo FK on real vs sim joint angles."
            ),
        ),
        _score_upper_bound(
            name="FK end-effector orientation RMSE (L/R)",
            value=ev.ee_rot_rmse_rad,
            unit="rad",
            pass_max=th.ee_rot_rmse_pass_rad,
            warn_max=th.ee_rot_rmse_warn_rad,
            observability=ObservabilityClass.DERIVED_FROM_MODEL,
            notes="Geodesic SO(3) angle error between real-FK and sim-FK wrist/grasp frames.",
        ),
        _score_upper_bound(
            name="Gripper aperture RMSE (normalized)",
            value=(
                ev.gripper_open_space_rmse_norm
                if ev.gripper_open_space_rmse_norm is not None
                else ev.gripper_rmse_norm
            ),
            unit="norm",
            pass_max=th.gripper_rmse_pass_norm,
            warn_max=th.gripper_rmse_warn_norm,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes=(
                f"Free-space (unobstructed) RMSE; full-ep RMSE={ev.gripper_rmse_norm:.4f} includes unmeasured bottle-grasp blockage."
                if ev.gripper_open_space_rmse_norm is not None and ev.gripper_rmse_norm is not None
                else "Normalized [0, 1] stroke error across left & right parallel grippers (note: grasp steps reflect unmeasured bottle blockage)."
            ),
        ),
        _score_upper_bound(
            name="Sim-vs-real phase lag",
            value=ev.optimal_phase_lag_steps,
            unit="steps",
            pass_max=th.phase_lag_pass_steps,
            warn_max=th.phase_lag_warn_steps,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            notes=(
                f"lag-comp arm RMSE={ev.lag_compensated_joint_rmse_rad:.4f} rad"
                if ev.lag_compensated_joint_rmse_rad is not None
                else "Cross-correlation lag in 30 Hz control steps (+ = real lags sim)."
            ),
        ),
    ]

    score, status = _aggregate_checks(
        checks,
        critical_names={"Open-loop arm joint RMSE (12-DoF)", "FK end-effector position RMSE (L/R)"},
    )

    gaps: list[str] = []
    recs: list[str] = []
    for c in checks:
        if c.status in (QualityStatus.FAIL, QualityStatus.WARN, QualityStatus.UNVERIFIED):
            gaps.append(f"{c.name}: {c.status.value} ({_format_value(c.value, c.unit)})")

    if (
        ev.optimal_phase_lag_steps is not None
        and abs(ev.optimal_phase_lag_steps) > th.phase_lag_pass_steps
    ):
        recs.append(
            f"Add a {int(round(abs(ev.optimal_phase_lag_steps)))}-tick action delay model (and randomize around it in RL) "
            "to match real hardware transport/PD lag."
        )
    if (
        ev.arm_joint_rmse_rad is not None
        and ev.lag_compensated_joint_rmse_rad is not None
        and ev.lag_compensated_joint_rmse_rad < 0.7 * ev.arm_joint_rmse_rad
    ):
        recs.append(
            "Over 30% of replay RMSE is explained by pure phase lag; separating latency ID from PD gain tuning will yield highest fidelity gain."
        )
    if ev.per_joint_rmse_rad:
        worst_joint, worst_val = max(ev.per_joint_rmse_rad.items(), key=lambda kv: kv[1])
        if worst_val > th.arm_joint_rmse_warn_rad:
            recs.append(
                f"Inspect worst-tracking joint `{worst_joint}` (RMSE={worst_val:.4f} rad) for PD gain, armature, or gravity-comp mismatch."
            )

    if ev.num_episodes_evaluated == 0:
        summary = "No episodes replayed yet (UNVERIFIED)."
        status = QualityStatus.UNVERIFIED
        score = 0.0
    else:
        j_str = f"{ev.arm_joint_rmse_rad:.4f} rad" if ev.arm_joint_rmse_rad is not None else "N/A"
        ee_str = f"{ev.ee_pos_rmse_m * 1000:.1f} mm" if ev.ee_pos_rmse_m is not None else "N/A"
        g_str = f"{ev.gripper_rmse_norm:.4f}" if ev.gripper_rmse_norm is not None else "N/A"
        summary = (
            f"Replayed {ev.num_episodes_evaluated} ep ({ev.num_steps_evaluated} steps): "
            f"arm RMSE={j_str}, EE pos RMSE={ee_str}, gripper RMSE={g_str}."
        )
    if ev.notes:
        summary = f"{summary} {ev.notes}"

    return DimensionScore(
        dimension_id="kinematic_dynamic_replay",
        name="2. Kinematic & Dynamic Action-Replay Consistency",
        weight=DEFAULT_DIMENSION_WEIGHTS["kinematic_dynamic_replay"],
        score=score,
        status=status,
        checks=checks,
        summary=summary,
        gaps=gaps,
        recommendations=recs,
    )


def _evaluate_task_geometry(
    ev: TaskGeometryEvidence,
    th: RubricThresholds,
) -> DimensionScore:
    checks = [
        _score_bool(
            name="Contact physics stability (no NaN / blow-up)",
            passed=ev.contact_stability_verified,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes="Verified in MuJoCo across bottle-table, bottle-finger, and bottle-bin contacts.",
        ),
        _score_upper_bound(
            name="Bottle resting settling drift",
            value=ev.max_bottle_settling_drift_m,
            unit="m",
            pass_max=th.bottle_settling_drift_pass_m,
            warn_max=th.bottle_settling_drift_warn_m,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes="Max bottle COM displacement during zero-action settling sanity check.",
        ),
        _score_bool(
            name="Scripted grasp-lift-place feasibility verified",
            passed=ev.grasp_lift_place_sanity_verified,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes="Confirms task is physically solvable with YAM collision geometry and finger friction.",
        ),
        _score_bool(
            name="Unambiguous geometric success predicate implemented",
            passed=ev.success_predicate_implemented,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes="Geometric containment check (e.g., BottlesInBinEvaluator) using bin-frame bounds + settling.",
        ),
        _score_bool(
            name="Success predicate edge cases unit-tested",
            passed=ev.success_predicate_edge_cases_tested,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            fail_is_warn=True,
            notes="Covers inside bin, rim balancing, outside tipped, and displaced/tilted bin.",
        ),
        _score_bool(
            name="Randomized reset distribution implemented",
            passed=ev.reset_distribution_randomized,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            fail_is_warn=True,
            notes="Collision-free randomized bottle positions/orientations + bin placement jitter.",
        ),
        _score_lower_bound(
            name="Reset workspace coverage score",
            value=ev.reset_coverage_score,
            unit="frac",
            pass_min=th.reset_coverage_pass,
            warn_min=th.reset_coverage_warn,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes="Fraction of reachable tabletop workspace & bottle orientation modes covered.",
        ),
        _score_bool(
            name="Unmeasured real states explicitly audited",
            passed=(ev.unmeasured_real_states_documented and len(ev.missing_measurements_audit) > 0),
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes=f"{len(ev.missing_measurements_audit)} state variables audited with minimal instrumentation.",
        ),
    ]

    score, status = _aggregate_checks(
        checks,
        critical_names={
            "Contact physics stability (no NaN / blow-up)",
            "Unambiguous geometric success predicate implemented",
        },
    )

    gaps: list[str] = [
        "Real 6-DoF bottle & bin trajectories are absent in ABC-130K; contact fidelity is verified in sim only."
    ]
    for c in checks:
        if c.status in (QualityStatus.FAIL, QualityStatus.WARN, QualityStatus.UNVERIFIED):
            gaps.append(f"{c.name}: {c.status.value} ({_format_value(c.value, c.unit)})")

    recs: list[str] = []
    if not ev.grasp_lift_place_sanity_verified:
        recs.append("Run a scripted pick-and-place oracle test to prove bottles are graspable and droppable into the bin.")
    if not ev.success_predicate_edge_cases_tested:
        recs.append("Add unit tests for BottlesInBinEvaluator edge cases (rim perch, tipped bin, resting outside).")
    recs.append(
        "Collect minimal real validation telemetry (top-camera checkerboard extrinsics + bottle weights) before closed-loop transfer."
    )

    summary = (
        f"Task geometry & predicate ({'stable' if ev.contact_stability_verified else 'unverified'}, "
        f"predicate={'yes' if ev.success_predicate_implemented else 'no'}, "
        f"grasp-place={'verified' if ev.grasp_lift_place_sanity_verified else 'pending'})."
    )
    if ev.notes:
        summary = f"{summary} {ev.notes}"

    return DimensionScore(
        dimension_id="task_geometry_predicates",
        name="3. Task-Geometry & Predicate Sufficiency",
        weight=DEFAULT_DIMENSION_WEIGHTS["task_geometry_predicates"],
        score=score,
        status=status,
        checks=checks,
        summary=summary,
        gaps=gaps,
        recommendations=recs,
    )


def _evaluate_rl_readiness(
    ev: RLReadinessEvidence,
    th: RubricThresholds,
) -> DimensionScore:
    no_unverified_claim = (not ev.real_transfer_claimed) or ev.real_hardware_eval_completed
    checks = [
        _score_bool(
            name="Gymnasium API compliance (reset/step/spaces)",
            passed=ev.gymnasium_api_compliant,
            observability=ObservabilityClass.DERIVED_FROM_MODEL,
            notes="Verified observation/action spaces, truncated/terminated semantics, info dict.",
        ),
        _score_lower_bound(
            name="Headless physics stepping throughput",
            value=ev.steps_per_sec_physics,
            unit="steps/s",
            pass_min=th.physics_steps_per_sec_pass,
            warn_min=th.physics_steps_per_sec_warn,
            observability=ObservabilityClass.DERIVED_FROM_MODEL,
            notes=(
                f"RGB throughput={ev.steps_per_sec_with_rgb:.1f} steps/s"
                if ev.steps_per_sec_with_rgb is not None
                else "Single-env 30 Hz control steps/s on CPU."
            ),
        ),
        _score_bool(
            name="Deterministic seeding verified",
            passed=ev.deterministic_seeding_verified,
            observability=ObservabilityClass.DERIVED_FROM_MODEL,
            fail_is_warn=True,
            notes="Same seed produces bit-identical resets and trajectories.",
        ),
        _score_bool(
            name="Dense + sparse reward alignment",
            passed=ev.dense_sparse_reward_aligned,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes="Staged shaping aligns monotonically with terminal BottlesInBinEvaluator without reward hacking.",
        ),
        _score_bool(
            name="Domain randomization interface available",
            passed=ev.domain_randomization_hook_available,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            fail_is_warn=True,
            notes="Supports per-episode randomization of PD gains, delay, friction, mass, and layout.",
        ),
        _score_bool(
            name="DR parameterized by measured replay error modes",
            passed=ev.dr_tied_to_replay_diagnostics,
            observability=ObservabilityClass.MEASURED_IN_DATASET,
            fail_is_warn=True,
            notes="DR bounds derived from replay phase lag, joint RMSE, and observability audit.",
        ),
        _score_bool(
            name="Transfer-claim epistemic guard",
            passed=no_unverified_claim,
            observability=ObservabilityClass.UNMEASURED_IN_REAL,
            notes=(
                "Real transfer is NOT claimed without hardware testing."
                if no_unverified_claim
                else "VIOLATION: real_transfer_claimed=True without real_hardware_eval_completed=True."
            ),
        ),
    ]

    score, status = _aggregate_checks(
        checks,
        critical_names={
            "Gymnasium API compliance (reset/step/spaces)",
            "Transfer-claim epistemic guard",
        },
    )

    gaps: list[str] = []
    recs: list[str] = []
    for c in checks:
        if c.status in (QualityStatus.FAIL, QualityStatus.WARN, QualityStatus.UNVERIFIED):
            gaps.append(f"{c.name}: {c.status.value} ({_format_value(c.value, c.unit)})")
    if not ev.real_hardware_eval_completed:
        gaps.append("Closed-loop real hardware evaluation not yet run (expected prior to Phase 4 deployment).")
        recs.append("Follow staged real-robot deployment protocol (replay dry-run -> zero-object -> 1-bottle -> 4-bottle).")
    if ev.steps_per_sec_physics is not None and ev.steps_per_sec_physics < th.physics_steps_per_sec_pass:
        recs.append("Vectorize headless rollouts (AsyncVectorEnv / MJX / MuJoCo Warp) for fast privileged-state RL.")

    sps_str = f"{ev.steps_per_sec_physics:.1f} steps/s" if ev.steps_per_sec_physics is not None else "N/A"
    summary = (
        f"RL readiness (Gymnasium={'yes' if ev.gymnasium_api_compliant else 'no'}, "
        f"speed={sps_str}, DR-hook={'yes' if ev.domain_randomization_hook_available else 'no'})."
    )
    if ev.notes:
        summary = f"{summary} {ev.notes}"

    return DimensionScore(
        dimension_id="rl_readiness_sim2real",
        name="4. RL-Readiness & Sim-to-Real Transfer Leverage",
        weight=DEFAULT_DIMENSION_WEIGHTS["rl_readiness_sim2real"],
        score=score,
        status=status,
        checks=checks,
        summary=summary,
        gaps=gaps,
        recommendations=recs,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def _coerce_evidence(obj: Any, cls: type) -> Any:
    if isinstance(obj, cls):
        return obj
    if isinstance(obj, Mapping):
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in obj.items() if k in valid_fields}
        return cls(**filtered)
    raise TypeError(f"Expected {cls.__name__} or mapping, got {type(obj).__name__}.")


def evaluate_environment_quality(
    schema_control: SchemaControlEvidence | Mapping[str, Any],
    replay_consistency: ReplayConsistencyEvidence | Mapping[str, Any],
    task_geometry: TaskGeometryEvidence | Mapping[str, Any],
    rl_readiness: RLReadinessEvidence | Mapping[str, Any],
    *,
    env_name: str = "YamBottlesInBin-v0",
    task_name: str = "put_the_plastic_bottles_in_the_bin",
    dataset_name: str = "ABC-130K (i2rt YAM bimanual slice)",
    thresholds: RubricThresholds | None = None,
    metadata: dict[str, Any] | None = None,
) -> EnvironmentQualityReport:
    """Evaluate a simulation environment against the 4-dimension sim-to-real rubric.

    Accepts either typed evidence dataclasses or plain dictionaries for seamless
    integration with validation scripts.
    """
    th = thresholds or RubricThresholds()
    sc = _coerce_evidence(schema_control, SchemaControlEvidence)
    rc = _coerce_evidence(replay_consistency, ReplayConsistencyEvidence)
    tg = _coerce_evidence(task_geometry, TaskGeometryEvidence)
    rl = _coerce_evidence(rl_readiness, RLReadinessEvidence)

    dimensions = [
        _evaluate_schema_control(sc, th),
        _evaluate_replay_consistency(rc, th),
        _evaluate_task_geometry(tg, th),
        _evaluate_rl_readiness(rl, th),
    ]

    total_weight = sum(d.weight for d in dimensions)
    overall_score = sum(d.score * d.weight for d in dimensions) / max(total_weight, 1e-12)

    # Gating rules:
    # - Schema or Replay FAIL -> overall FAIL (you cannot trust downstream RL on a broken interface/dynamics)
    # - Epistemic guard violation -> overall FAIL
    # - Any UNVERIFIED dimension -> overall cannot exceed WARN
    dim_by_id = {d.dimension_id: d for d in dimensions}
    if (
        dim_by_id["schema_control_semantics"].status == QualityStatus.FAIL
        or dim_by_id["kinematic_dynamic_replay"].status == QualityStatus.FAIL
        or (rl.real_transfer_claimed and not rl.real_hardware_eval_completed)
    ):
        overall_status = QualityStatus.FAIL
    elif any(d.status == QualityStatus.FAIL for d in dimensions):
        overall_status = QualityStatus.FAIL if overall_score < 65.0 else QualityStatus.WARN
    elif any(d.status in (QualityStatus.WARN, QualityStatus.UNVERIFIED) for d in dimensions):
        overall_status = QualityStatus.WARN
    else:
        overall_status = QualityStatus.PASS

    dr_recs = derive_targeted_dr_recommendations(rc, th)

    disclaimer = (
        "Open-loop action replay validates robot schema, kinematics (FK), and unloaded/teleop "
        "joint-tracking dynamics ONLY on measured proprioceptive channels. Because ABC-130K real "
        "episodes do not include 6-DoF bottle/bin ground truth, contact forces, or motor torques, "
        "passing this scorecard certifies RL-readiness and kinematic/dynamic fidelity in simulation, "
        "NOT zero-shot sim-to-real transfer. Closed-loop hardware transfer must be verified via "
        "staged physical robot trials."
    )

    return EnvironmentQualityReport(
        env_name=env_name,
        task_name=task_name,
        dataset_name=dataset_name,
        rubric_version=RUBRIC_VERSION,
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        overall_score=overall_score,
        overall_status=overall_status,
        dimensions=dimensions,
        state_observability_audit=list(tg.missing_measurements_audit),
        targeted_dr_recommendations=dr_recs,
        validation_scope_disclaimer=disclaimer,
        metadata=dict(metadata or {}),
    )


def _run_self_test() -> None:
    """Quick deterministic unit test suite for env.formalization."""
    # 1. Verify phase-lag estimator
    t = np.linspace(0.0, 4.0 * np.pi, 120)
    sim_sig = np.stack([np.sin(t), np.cos(t)], axis=1)
    real_sig = np.roll(sim_sig, shift=2, axis=0)
    real_sig[:2] = sim_sig[0]
    lag, lag_rmse = compute_phase_lag_steps(sim_sig, real_sig, max_lag_steps=5)
    assert lag == 2, f"Expected lag=2, got {lag}"
    assert lag_rmse < 1e-6, f"Expected near-zero lag-compensated RMSE, got {lag_rmse}"

    # 2. Verify high-quality passing report
    report = evaluate_environment_quality(
        schema_control=SchemaControlEvidence(
            dof_count_expected=14,
            dof_count_actual=14,
            dof_ordering_verified=True,
            units_verified=True,
            action_semantics="absolute_joint_position_targets",
            action_semantics_verified=True,
            frame_conventions_verified=True,
            gripper_mapping_verified=True,
            dataset_control_hz=30.0,
            sim_control_hz=30.0,
            sim_substeps_per_control_step=17,
            joint_limits_coverage_frac=1.0,
        ),
        replay_consistency=ReplayConsistencyEvidence(
            num_episodes_evaluated=6,
            num_steps_evaluated=4852,
            arm_joint_rmse_rad=0.032,
            arm_joint_p95_rad=0.068,
            per_joint_rmse_rad={"left_joint1": 0.025, "left_joint5": 0.041},
            ee_pos_rmse_m=0.014,
            ee_pos_p95_m=0.028,
            ee_rot_rmse_rad=0.055,
            gripper_rmse_norm=0.031,
            optimal_phase_lag_steps=1.0,
            lag_compensated_joint_rmse_rad=0.019,
        ),
        task_geometry=TaskGeometryEvidence(
            contact_stability_verified=True,
            max_bottle_settling_drift_m=0.002,
            grasp_lift_place_sanity_verified=True,
            success_predicate_implemented=True,
            success_predicate_edge_cases_tested=True,
            reset_distribution_randomized=True,
            reset_coverage_score=0.90,
        ),
        rl_readiness=RLReadinessEvidence(
            gymnasium_api_compliant=True,
            steps_per_sec_physics=240.0,
            steps_per_sec_with_rgb=35.0,
            deterministic_seeding_verified=True,
            dense_sparse_reward_aligned=True,
            domain_randomization_hook_available=True,
            dr_tied_to_replay_diagnostics=True,
            real_transfer_claimed=False,
            real_hardware_eval_completed=False,
        ),
    )
    assert report.overall_status == QualityStatus.PASS, f"Expected PASS, got {report.overall_status}"
    assert report.overall_score >= 85.0, f"Expected score >= 85, got {report.overall_score}"
    parsed = json.loads(report.to_json())
    assert len(parsed["dimensions"]) == 4
    assert len(parsed["targeted_dr_recommendations"]) == 5
    md = report.to_markdown()
    assert "## 3. Measured vs. Unmeasured State Observability Audit" in md
    assert "NOT zero-shot sim-to-real transfer" in md

    # 3. Verify gating failure when unverified real transfer is claimed or schema fails
    bad_claim_report = evaluate_environment_quality(
        schema_control={"dof_ordering_verified": True, "units_verified": True, "action_semantics_verified": True, "frame_conventions_verified": True, "gripper_mapping_verified": True, "joint_limits_coverage_frac": 1.0},
        replay_consistency={"num_episodes_evaluated": 2, "num_steps_evaluated": 500, "arm_joint_rmse_rad": 0.03, "ee_pos_rmse_m": 0.01, "ee_rot_rmse_rad": 0.04, "gripper_rmse_norm": 0.02, "optimal_phase_lag_steps": 0.0},
        task_geometry={"contact_stability_verified": True, "max_bottle_settling_drift_m": 0.001, "grasp_lift_place_sanity_verified": True, "success_predicate_implemented": True, "success_predicate_edge_cases_tested": True, "reset_distribution_randomized": True, "reset_coverage_score": 0.85},
        rl_readiness={"gymnasium_api_compliant": True, "steps_per_sec_physics": 150.0, "deterministic_seeding_verified": True, "dense_sparse_reward_aligned": True, "domain_randomization_hook_available": True, "dr_tied_to_replay_diagnostics": True, "real_transfer_claimed": True, "real_hardware_eval_completed": False},
    )
    assert bad_claim_report.overall_status == QualityStatus.FAIL, "Unverified transfer claim must fail overall status"

    print(
        f"[env.formalization self-test PASSED] "
        f"pass_score={report.overall_score:.2f} ({report.overall_status.value}), "
        f"epistemic_guard_status={bad_claim_report.overall_status.value}, "
        f"phase_lag={lag}"
    )


if __name__ == "__main__":
    _run_self_test()
