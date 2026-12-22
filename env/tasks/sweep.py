"""ABC-130K task 5: `sweep_away_the_paper_scraps_from_the_table`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from gymnasium import spaces

from env.base_yam_env import BaseYAMEnv, SimPhysicsConfig

SWEEP_XML_PATH: Path = (
    Path(__file__).resolve().parent.parent / "models" / "yam_sweep_scene.xml"
)

SWEEP_BIN_BODY_NAME: str = "bin_container"
SWEEP_BRUSH_BODY_NAME: str = "brush"
SWEEP_DUSTPAN_BODY_NAME: str = "dustpan"
SWEEP_SCRAP_BODY_NAMES: tuple[str, ...] = tuple(f"trash_{i}" for i in range(1, 8))


class SweepTaskEnv(BaseYAMEnv):
    """Bimanual YAM tabletop sweeping environment (7 paper scraps, brush, dustpan, bin).

    Success predicate (matching `SweepAwayEvaluator`):
    all 7 paper scraps have their centers of mass inside the upright `bin_container`
    interior volume (extracted directly from the compiled `garbage_can_vis` mesh;
    note that `garbage_can.obj` is Y-up in body frame so local `+Y` aligns with world `+Z`).
    """

    def __init__(
        self,
        config: SimPhysicsConfig | None = None,
        xml_path: str | Path | None = None,
        reward_mode: Literal["dense", "sparse"] = "dense",
        max_episode_steps: int | None = None,
        render_mode: str | None = None,
        render_camera: str = "top",
        render_width: int = 224,
        render_height: int = 224,
    ) -> None:
        super().__init__(
            xml_path=xml_path if xml_path is not None else SWEEP_XML_PATH,
            config=config,
            reward_mode=reward_mode,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            render_camera=render_camera,
            render_width=render_width,
            render_height=render_height,
        )

    def _setup_task_handles(self) -> None:
        self._bin_body_id: int = self._require_id(mujoco.mjtObj.mjOBJ_BODY, SWEEP_BIN_BODY_NAME)
        self._bin_jnt_qpos_adr: int = int(
            self.model.jnt_qposadr[self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "bin_joint")]
        )
        self._brush_body_id: int = self._require_id(
            mujoco.mjtObj.mjOBJ_BODY, SWEEP_BRUSH_BODY_NAME
        )
        self._brush_jnt_qpos_adr: int = int(
            self.model.jnt_qposadr[self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "brush_jnt")]
        )
        self._dustpan_body_id: int = self._require_id(
            mujoco.mjtObj.mjOBJ_BODY, SWEEP_DUSTPAN_BODY_NAME
        )
        self._dustpan_jnt_qpos_adr: int = int(
            self.model.jnt_qposadr[self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "dustpan_jnt")]
        )

        self._scrap_body_ids: dict[str, int] = {
            name: self._require_id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in SWEEP_SCRAP_BODY_NAMES
        }
        self._scrap_jnt_qpos_adr: dict[str, int] = {
            name: int(
                self.model.jnt_qposadr[self._require_id(mujoco.mjtObj.mjOBJ_JOINT, f"{name}_jnt")]
            )
            for name in SWEEP_SCRAP_BODY_NAMES
        }
        self._dr_body_ids: dict[str, int] = {
            SWEEP_BRUSH_BODY_NAME: self._brush_body_id,
            SWEEP_DUSTPAN_BODY_NAME: self._dustpan_body_id,
            **self._scrap_body_ids,
        }
        self._dr_geom_ids: np.ndarray = self._collect_body_geom_ids(
            list(self._dr_body_ids.values())
        )
        self._tool_body_id_to_name: dict[int, str] = {
            self._brush_body_id: SWEEP_BRUSH_BODY_NAME,
            self._dustpan_body_id: SWEEP_DUSTPAN_BODY_NAME,
        }

        # Extract bin interior bounds in bin body frame directly from compiled `gc_vis` mesh
        (
            self._bin_floor_y,
            self._bin_rim_y,
            self._bin_inner_radius,
        ) = self._extract_sweep_bin_geometry()

    def _extract_sweep_bin_geometry(self) -> tuple[float, float, float]:
        """Extract (floor_y_local, rim_y_local, inner_radius) in `bin_container` body frame."""
        gid = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "gc_vis")
        mid = int(self.model.geom_dataid[gid])
        vadr = int(self.model.mesh_vertadr[mid])
        vnum = int(self.model.mesh_vertnum[mid])
        verts_mesh = self.model.mesh_vert[vadr : vadr + vnum]

        # Transform vertices from mesh frame -> world frame -> bin body frame
        wverts = (verts_mesh @ self.data.geom_xmat[gid].reshape(3, 3).T) + self.data.geom_xpos[gid]
        bin_pos = self.data.xpos[self._bin_body_id]
        bin_mat = self.data.xmat[self._bin_body_id].reshape(3, 3)
        bverts = (wverts - bin_pos) @ bin_mat

        # In bin body frame, local +Y points upward (world +Z)
        floor_y = float(bverts[:, 1].min())
        rim_y = float(bverts[:, 1].max())
        # Slight wall thickness margin inside outer rim radius (~0.0869 m -> ~0.082 m)
        outer_r = float(np.max(np.hypot(bverts[:, 0], bverts[:, 2])))
        inner_r = max(0.05, outer_r - 0.005)
        return floor_y, rim_y, inner_r

    def _get_task_obs_space(self) -> dict[str, spaces.Space]:
        n = len(SWEEP_SCRAP_BODY_NAMES)
        return {
            "scraps_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(n, 3), dtype=np.float64),
            "bin_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
            "brush_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
            "dustpan_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
        }

    def _get_task_obs(self) -> dict[str, np.ndarray]:
        scraps_pos = np.stack(
            [self.data.xipos[self._scrap_body_ids[n]].copy() for n in SWEEP_SCRAP_BODY_NAMES],
            axis=0,
        )
        return {
            "scraps_pos": scraps_pos,
            "bin_pos": self.data.xpos[self._bin_body_id].copy(),
            "brush_pos": self.data.xpos[self._brush_body_id].copy(),
            "dustpan_pos": self.data.xpos[self._dustpan_body_id].copy(),
        }

    def evaluate_task(self) -> dict[str, Any]:
        bin_pos = self.data.xpos[self._bin_body_id]
        bin_mat = self.data.xmat[self._bin_body_id].reshape(3, 3)
        # Local +Y is the bin's upward axis
        bin_upright = bool(bin_mat[2, 1] > 0.5)

        per_scrap: dict[str, bool] = {}
        scrap_bin_distances: dict[str, float] = {}
        num_in_bin = 0

        for name in SWEEP_SCRAP_BODY_NAMES:
            bid = self._scrap_body_ids[name]
            com = self.data.xipos[bid]
            scrap_bin_distances[name] = float(np.linalg.norm(com - bin_pos))
            rel = bin_mat.T @ (com - bin_pos)
            radial = float(math.hypot(rel[0], rel[2]))
            in_bin = bool(
                bin_upright
                and radial <= self._bin_inner_radius
                and (self._bin_floor_y - 0.005) <= float(rel[1]) <= self._bin_rim_y
            )
            per_scrap[name] = in_bin
            if in_bin:
                num_in_bin += 1

        total = len(SWEEP_SCRAP_BODY_NAMES)
        return {
            "success": num_in_bin == total,
            "progress": float(num_in_bin) / float(total),
            "num_in_bin": num_in_bin,
            "total_scraps": total,
            "bin_upright": bin_upright,
            "per_scrap": per_scrap,
            "scrap_bin_distances": scrap_bin_distances,
        }

    def _compute_reward(self, task_eval: dict[str, Any]) -> float:
        if self.reward_mode == "sparse":
            return float(task_eval["progress"])

        tcp = self.get_tcp_poses()
        bin_xy = self.data.xpos[self._bin_body_id][:2]
        brush_pos = self.data.xpos[self._brush_body_id]
        dustpan_pos = self.data.xpos[self._dustpan_body_id]

        d_brush = min(
            float(np.linalg.norm(tcp["left_pos"] - brush_pos)),
            float(np.linalg.norm(tcp["right_pos"] - brush_pos)),
        )
        d_pan = min(
            float(np.linalg.norm(tcp["left_pos"] - dustpan_pos)),
            float(np.linalg.norm(tcp["right_pos"] - dustpan_pos)),
        )
        reach_reward = 0.20 * (1.0 - math.tanh(4.0 * min(d_brush, d_pan)))

        tool_contacts = self.get_gripper_object_contacts(self._tool_body_id_to_name)
        pinched_tools = set(tool_contacts["left_both_fingers"]) | set(
            tool_contacts["right_both_fingers"]
        )
        tool_reward = 0.15 * float(len(pinched_tools))

        transport_sum = 0.0
        for name in SWEEP_SCRAP_BODY_NAMES:
            spos = self.data.xipos[self._scrap_body_ids[name]]
            dist_xy = float(np.linalg.norm(spos[:2] - bin_xy))
            transport_sum += 1.0 - math.tanh(3.0 * dist_xy)
        transport_reward = 0.55 * (transport_sum / float(len(SWEEP_SCRAP_BODY_NAMES)))

        placement_reward = float(task_eval["num_in_bin"]) + (2.0 if task_eval["success"] else 0.0)
        return float(reach_reward + tool_reward + transport_reward + placement_reward)

    def _apply_task_randomization(self, rng: np.random.Generator) -> dict[str, Any]:
        # 1. Bin XY perturbation
        bin_adr = self._bin_jnt_qpos_adr
        bin_dxy = rng.uniform(-0.02, 0.02, size=2)
        self.data.qpos[bin_adr : bin_adr + 2] += bin_dxy
        bin_xy = self.data.qpos[bin_adr : bin_adr + 2].copy()

        # 2. Brush XY & yaw perturbation (rejecting overlap with bin)
        brush_adr = self._brush_jnt_qpos_adr
        base_bxy = self.data.qpos[brush_adr : brush_adr + 2].copy()
        new_bxy = base_bxy.copy()
        for _ in range(20):
            cand = base_bxy + rng.uniform(-0.025, 0.025, size=2)
            cand[0] = float(np.clip(cand[0], 0.42, 0.60))
            cand[1] = float(np.clip(cand[1], 0.14, 0.30))
            if np.linalg.norm(cand - bin_xy) >= 0.18:
                new_bxy = cand
                break
        self.data.qpos[brush_adr : brush_adr + 2] = new_bxy
        brush_yaw = float(rng.uniform(-0.35, 0.35))
        self._apply_world_yaw_to_freejoint(brush_adr, brush_yaw)

        # 3. Dustpan XY & yaw perturbation (rejecting overlap with bin & brush)
        pan_adr = self._dustpan_jnt_qpos_adr
        base_pxy = self.data.qpos[pan_adr : pan_adr + 2].copy()
        new_pxy = base_pxy.copy()
        for _ in range(20):
            cand = base_pxy + rng.uniform(-0.025, 0.025, size=2)
            cand[0] = float(np.clip(cand[0], 0.62, 0.76))
            cand[1] = float(np.clip(cand[1], -0.32, -0.17))
            if np.linalg.norm(cand - bin_xy) >= 0.18 and np.linalg.norm(cand - new_bxy) >= 0.22:
                new_pxy = cand
                break
        self.data.qpos[pan_adr : pan_adr + 2] = new_pxy
        pan_yaw = float(rng.uniform(-0.35, 0.35))
        self._apply_world_yaw_to_freejoint(pan_adr, pan_yaw)

        # 4. Paper scraps XY & yaw perturbation (clear of bin, brush, dustpan, and each other)
        placed_scraps: list[np.ndarray] = []
        scraps_record: dict[str, list[float]] = {}
        for name in SWEEP_SCRAP_BODY_NAMES:
            adr = self._scrap_jnt_qpos_adr[name]
            base_sxy = self.data.qpos[adr : adr + 2].copy()
            new_sxy = base_sxy.copy()
            for _ in range(30):
                cand = base_sxy + rng.uniform(-0.035, 0.035, size=2)
                cand[0] = float(np.clip(cand[0], 0.40, 0.70))
                cand[1] = float(np.clip(cand[1], -0.22, 0.18))
                clear_bin = float(np.linalg.norm(cand - bin_xy)) >= self._bin_inner_radius + 0.06
                clear_brush = float(np.linalg.norm(cand - new_bxy)) >= 0.09
                clear_pan = float(np.linalg.norm(cand - new_pxy)) >= 0.11
                clear_scraps = all(np.linalg.norm(cand - prev) >= 0.045 for prev in placed_scraps)
                if clear_bin and clear_brush and clear_pan and clear_scraps:
                    new_sxy = cand
                    break
            self.data.qpos[adr : adr + 2] = new_sxy
            placed_scraps.append(new_sxy)

            syaw = float(rng.uniform(-math.pi, math.pi))
            self._apply_world_yaw_to_freejoint(adr, syaw)
            scraps_record[name] = [float(new_sxy[0]), float(new_sxy[1]), syaw]

        # 5. Mass & friction DR on scraps, brush, dustpan
        phys_dr = self._scale_bodies_mass_and_friction(
            rng, self._dr_body_ids, self._dr_geom_ids
        )
        return {
            "bin_xy": bin_xy.tolist(),
            "brush_xy_yaw": [float(new_bxy[0]), float(new_bxy[1]), brush_yaw],
            "dustpan_xy_yaw": [float(new_pxy[0]), float(new_pxy[1]), pan_yaw],
            "scraps_xy_yaw": scraps_record,
            **phys_dr,
        }

    def run_predicate_self_test(self) -> dict[str, bool]:
        saved_randomize = self.config.randomize
        self.config.randomize = False
        results: dict[str, bool] = {}
        try:
            self.reset(seed=0)
            ev0 = self.evaluate_task()
            results["reset_is_false"] = (
                (not ev0["success"]) and ev0["num_in_bin"] == 0 and ev0["progress"] == 0.0
            )

            bin_pos = self.data.xpos[self._bin_body_id].copy()
            inside_z = float(bin_pos[2] + self._bin_floor_y + 0.04)

            # Partial: 3/7 scraps inside bin
            for idx, name in enumerate(SWEEP_SCRAP_BODY_NAMES[:3]):
                adr = self._scrap_jnt_qpos_adr[name]
                angle = idx * (2.0 * math.pi / 3.0)
                self.data.qpos[adr : adr + 3] = [
                    bin_pos[0] + 0.02 * math.cos(angle),
                    bin_pos[1] + 0.02 * math.sin(angle),
                    inside_z,
                ]
            mujoco.mj_forward(self.model, self.data)
            ev_part = self.evaluate_task()
            results["partial_swept_progress"] = (
                (not ev_part["success"])
                and ev_part["num_in_bin"] == 3
                and abs(ev_part["progress"] - 3.0 / 7.0) < 1e-9
            )

            # Valid: all 7 scraps inside upright bin -> True
            for idx, name in enumerate(SWEEP_SCRAP_BODY_NAMES):
                adr = self._scrap_jnt_qpos_adr[name]
                angle = idx * (2.0 * math.pi / 7.0)
                self.data.qpos[adr : adr + 3] = [
                    bin_pos[0] + 0.025 * math.cos(angle),
                    bin_pos[1] + 0.025 * math.sin(angle),
                    inside_z + 0.015 * (idx % 3),
                ]
            mujoco.mj_forward(self.model, self.data)
            ev_all = self.evaluate_task()
            results["all_in_bin_is_true"] = (
                ev_all["success"] and ev_all["num_in_bin"] == 7 and ev_all["progress"] == 1.0
            )

            # Near-miss: hovering above bin rim -> False
            above_z = float(bin_pos[2] + self._bin_rim_y + 0.05)
            for name in SWEEP_SCRAP_BODY_NAMES:
                adr = self._scrap_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [bin_pos[0], bin_pos[1], above_z]
            mujoco.mj_forward(self.model, self.data)
            ev_above = self.evaluate_task()
            results["hovering_above_rim_is_false"] = (
                (not ev_above["success"]) and ev_above["num_in_bin"] == 0
            )

            # Near-miss: just outside bin wall -> False
            out_r = float(self._bin_inner_radius + 0.04)
            for idx, name in enumerate(SWEEP_SCRAP_BODY_NAMES):
                adr = self._scrap_jnt_qpos_adr[name]
                angle = idx * (2.0 * math.pi / 7.0)
                self.data.qpos[adr : adr + 3] = [
                    bin_pos[0] + out_r * math.cos(angle),
                    bin_pos[1] + out_r * math.sin(angle),
                    inside_z,
                ]
            mujoco.mj_forward(self.model, self.data)
            ev_out = self.evaluate_task()
            results["outside_bin_wall_is_false"] = (
                (not ev_out["success"]) and ev_out["num_in_bin"] == 0
            )

            # Invalid: tipped bin 90 deg (quat=[1, 0, 0, 0] puts local +Y horizontal!) -> False
            self.data.qpos[self._bin_jnt_qpos_adr + 3 : self._bin_jnt_qpos_adr + 7] = [
                1.0,
                0.0,
                0.0,
                0.0,
            ]
            for name in SWEEP_SCRAP_BODY_NAMES:
                adr = self._scrap_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [bin_pos[0], bin_pos[1], inside_z]
            mujoco.mj_forward(self.model, self.data)
            ev_tip = self.evaluate_task()
            results["tipped_bin_is_false"] = (
                (not ev_tip["bin_upright"])
                and (not ev_tip["success"])
                and ev_tip["num_in_bin"] == 0
            )
        finally:
            self.config.randomize = saved_randomize
            self.reset(seed=0)
        return results


__all__ = [
    "SWEEP_BIN_BODY_NAME",
    "SWEEP_BRUSH_BODY_NAME",
    "SWEEP_DUSTPAN_BODY_NAME",
    "SWEEP_SCRAP_BODY_NAMES",
    "SWEEP_XML_PATH",
    "SweepTaskEnv",
]
