"""ABC-130K task 3: `load_the_plates_into_the_dish_rack`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from gymnasium import spaces

from env.base_yam_env import TABLE_SURFACE_Z, BaseYAMEnv, SimPhysicsConfig

DISHRACK_XML_PATH: Path = (
    Path(__file__).resolve().parent.parent / "models" / "yam_dishrack_scene.xml"
)

DISHRACK_BODY_NAME: str = "dishrack"
PLATE_BODY_NAMES: tuple[str, ...] = ("plate", "plate_1", "plate_2")
PLATE_JOINT_NAMES: dict[str, str] = {
    "plate": "plate_joint",
    "plate_1": "plate_joint_1",
    "plate_2": "plate_joint_2",
}
PLATE_RADIUS_M: float = 0.092
RACK_SLOT_Y_OFFSETS: tuple[float, ...] = (-0.0675, -0.0225, 0.0225, 0.0675)


class DishrackTaskEnv(BaseYAMEnv):
    """Bimanual YAM plate-loading-into-dishrack environment (3 ceramic plates, 4 rack slots).

    Success predicate (matching `DishrackEvaluator`):
    for every plate:
      1. Dishrack is upright (`rack_z_world_z > 0.7`).
      2. Plate CoM lies inside the dishrack horizontal interior XY bounds.
      3. Plate CoM height is elevated above table (`z >= TABLE_SURFACE_Z + 0.055`)
         and seated inside the rack (`z_local <= 0.165`).
      4. Plate normal is near horizontal (`|n_z| <= 0.55`, i.e., standing upright).
      5. Plate is released (no active contact with either gripper's fingers).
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
            xml_path=xml_path if xml_path is not None else DISHRACK_XML_PATH,
            config=config,
            reward_mode=reward_mode,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            render_camera=render_camera,
            render_width=render_width,
            render_height=render_height,
        )

    def _setup_task_handles(self) -> None:
        self._rack_body_id: int = self._require_id(mujoco.mjtObj.mjOBJ_BODY, DISHRACK_BODY_NAME)
        self._rack_jnt_qpos_adr: int = int(
            self.model.jnt_qposadr[
                self._require_id(mujoco.mjtObj.mjOBJ_JOINT, "dishrack_joint")
            ]
        )
        self._rack_goal_site_id: int = self._require_id(
            mujoco.mjtObj.mjOBJ_SITE, "dishrack_goal_region"
        )
        site_half = self.model.site_size[self._rack_goal_site_id]
        self._rack_half_x: float = float(site_half[0])
        self._rack_half_y: float = float(site_half[1])
        self._rack_min_world_z: float = TABLE_SURFACE_Z + 0.055
        self._rack_max_local_z: float = 0.165

        self._plate_body_ids: dict[str, int] = {
            name: self._require_id(mujoco.mjtObj.mjOBJ_BODY, name) for name in PLATE_BODY_NAMES
        }
        self._plate_body_id_to_name: dict[int, str] = {
            bid: name for name, bid in self._plate_body_ids.items()
        }
        self._plate_jnt_qpos_adr: dict[str, int] = {
            name: int(
                self.model.jnt_qposadr[
                    self._require_id(mujoco.mjtObj.mjOBJ_JOINT, PLATE_JOINT_NAMES[name])
                ]
            )
            for name in PLATE_BODY_NAMES
        }
        self._task_body_ids: dict[str, int] = {
            DISHRACK_BODY_NAME: self._rack_body_id,
            **self._plate_body_ids,
        }
        self._task_geom_ids: np.ndarray = self._collect_body_geom_ids(
            list(self._task_body_ids.values())
        )

    def _get_task_obs_space(self) -> dict[str, spaces.Space]:
        n = len(PLATE_BODY_NAMES)
        return {
            "plates_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(n, 3), dtype=np.float64),
            "plates_normal": spaces.Box(low=-1.0, high=1.0, shape=(n, 3), dtype=np.float64),
            "dishrack_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
        }

    def _get_task_obs(self) -> dict[str, np.ndarray]:
        plates_pos = np.stack(
            [self.data.xipos[self._plate_body_ids[n]].copy() for n in PLATE_BODY_NAMES], axis=0
        )
        plates_normal = np.stack(
            [
                np.clip(self.data.xmat[self._plate_body_ids[n]].reshape(3, 3)[:, 2], -1.0, 1.0)
                for n in PLATE_BODY_NAMES
            ],
            axis=0,
        )
        return {
            "plates_pos": plates_pos,
            "plates_normal": plates_normal,
            "dishrack_pos": self.data.xpos[self._rack_body_id].copy(),
        }

    def evaluate_task(self) -> dict[str, Any]:
        rack_pos = self.data.xpos[self._rack_body_id]
        rack_mat = self.data.xmat[self._rack_body_id].reshape(3, 3)
        rack_upright = bool(rack_mat[2, 2] > 0.7)

        contacts = self.get_gripper_object_contacts(self._plate_body_id_to_name)
        gripped_set = set(contacts["left"]) | set(contacts["right"])

        per_plate: dict[str, bool] = {}
        per_plate_normal_z: dict[str, float] = {}
        num_loaded = 0

        for name in PLATE_BODY_NAMES:
            bid = self._plate_body_ids[name]
            com = self.data.xipos[bid]
            plate_mat = self.data.xmat[bid].reshape(3, 3)
            normal_z = float(plate_mat[2, 2])
            per_plate_normal_z[name] = normal_z

            rel = rack_mat.T @ (com - rack_pos)
            in_xy = abs(float(rel[0])) <= self._rack_half_x and abs(float(rel[1])) <= self._rack_half_y
            height_ok = (float(com[2]) >= self._rack_min_world_z) and (
                float(rel[2]) <= self._rack_max_local_z
            )
            upright_ok = abs(normal_z) <= 0.55
            released_ok = name not in gripped_set

            loaded = bool(rack_upright and in_xy and height_ok and upright_ok and released_ok)
            per_plate[name] = loaded
            if loaded:
                num_loaded += 1

        total = len(PLATE_BODY_NAMES)
        return {
            "success": num_loaded == total,
            "progress": float(num_loaded) / float(total),
            "num_loaded": num_loaded,
            "total_plates": total,
            "rack_upright": rack_upright,
            "per_plate": per_plate,
            "per_plate_normal_z": per_plate_normal_z,
            "gripped_plates": sorted(gripped_set),
        }

    def _compute_reward(self, task_eval: dict[str, Any]) -> float:
        if self.reward_mode == "sparse":
            return float(task_eval["progress"])

        tcp = self.get_tcp_poses()
        rack_xy = self.data.xpos[self._rack_body_id][:2]
        contacts = self.get_gripper_object_contacts(self._plate_body_id_to_name)

        unloaded_dists: list[float] = []
        transport_sum = 0.0
        upright_sum = 0.0
        for name in PLATE_BODY_NAMES:
            bid = self._plate_body_ids[name]
            ppos = self.data.xipos[bid]
            dist_xy = float(np.linalg.norm(ppos[:2] - rack_xy))
            transport_sum += 1.0 - math.tanh(2.5 * dist_xy)
            if dist_xy < 0.16:
                upright_sum += 1.0 - abs(float(task_eval["per_plate_normal_z"][name]))
            if not task_eval["per_plate"][name]:
                d_l = float(np.linalg.norm(tcp["left_pos"] - ppos))
                d_r = float(np.linalg.norm(tcp["right_pos"] - ppos))
                unloaded_dists.append(min(d_l, d_r))

        reach_reward = (
            0.25 * (1.0 - math.tanh(4.0 * min(unloaded_dists))) if unloaded_dists else 0.25
        )
        transport_reward = 0.45 * (transport_sum / float(len(PLATE_BODY_NAMES)))
        upright_reward = 0.30 * (upright_sum / float(len(PLATE_BODY_NAMES)))

        pinched = set(contacts["left_both_fingers"]) | set(contacts["right_both_fingers"])
        touched = set(contacts["left"]) | set(contacts["right"])
        grasp_reward = 0.20 if pinched else (0.08 if touched else 0.0)

        placement_reward = float(task_eval["num_loaded"]) + (2.0 if task_eval["success"] else 0.0)
        return float(reach_reward + grasp_reward + transport_reward + upright_reward + placement_reward)

    def _apply_task_randomization(self, rng: np.random.Generator) -> dict[str, Any]:
        # 1. Dishrack XY & mild yaw jitter on right table half
        rack_adr = self._rack_jnt_qpos_adr
        rack_dxy = rng.uniform(-0.025, 0.025, size=2)
        self.data.qpos[rack_adr : rack_adr + 2] += rack_dxy
        self.data.qpos[rack_adr] = float(np.clip(self.data.qpos[rack_adr], 0.56, 0.68))
        self.data.qpos[rack_adr + 1] = float(np.clip(self.data.qpos[rack_adr + 1], -0.36, -0.18))
        rack_yaw = float(rng.uniform(-0.15, 0.15))
        self._apply_world_yaw_to_freejoint(rack_adr, rack_yaw)
        rack_xy = self.data.qpos[rack_adr : rack_adr + 2].copy()

        # 2. Plate XY & full yaw jitter on left table half with non-overlap check
        placed_xys: list[np.ndarray] = []
        plates_record: dict[str, list[float]] = {}
        for name in PLATE_BODY_NAMES:
            adr = self._plate_jnt_qpos_adr[name]
            base_xy = self.data.qpos[adr : adr + 2].copy()
            new_xy = base_xy.copy()
            for _ in range(30):
                cand = base_xy + rng.uniform(-0.025, 0.025, size=2)
                cand[0] = float(np.clip(cand[0], 0.42, 0.74))
                cand[1] = float(np.clip(cand[1], 0.14, 0.50))
                clear_plates = all(
                    np.linalg.norm(cand - prev) >= 2.0 * PLATE_RADIUS_M + 0.008
                    for prev in placed_xys
                )
                clear_rack = float(np.linalg.norm(cand - rack_xy)) >= 0.25
                if clear_plates and clear_rack:
                    new_xy = cand
                    break
            self.data.qpos[adr : adr + 2] = new_xy
            placed_xys.append(new_xy)

            yaw = float(rng.uniform(-math.pi, math.pi))
            self._apply_world_yaw_to_freejoint(adr, yaw)
            plates_record[name] = [float(new_xy[0]), float(new_xy[1]), yaw]

        # 3. Mass & friction DR on rack and plates
        phys_dr = self._scale_bodies_mass_and_friction(
            rng,
            self._task_body_ids,
            self._task_geom_ids,
            mass_range=(0.75, 1.25),
            friction_range=(0.7, 1.3),
        )
        return {
            "dishrack_xy_yaw": [float(rack_xy[0]), float(rack_xy[1]), rack_yaw],
            "plates_xy_yaw": plates_record,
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
                (not ev0["success"]) and ev0["num_loaded"] == 0 and ev0["progress"] == 0.0
            )

            rack_pos = self.data.xpos[self._rack_body_id].copy()
            q_upright = np.array([math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0])

            # Invalid: flat plates inside rack XY bounds (|n_z| = 1.0) -> False
            for name, sy in zip(PLATE_BODY_NAMES, RACK_SLOT_Y_OFFSETS[:3]):
                adr = self._plate_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [
                    rack_pos[0],
                    rack_pos[1] + sy,
                    rack_pos[2] + 0.095,
                ]
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            ev_flat = self.evaluate_task()
            results["flat_in_rack_is_false"] = (
                (not ev_flat["success"]) and ev_flat["num_loaded"] == 0
            )

            # Invalid: upright plates outside rack -> False
            for idx, name in enumerate(PLATE_BODY_NAMES):
                adr = self._plate_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [0.50 + 0.08 * idx, 0.25, TABLE_SURFACE_Z + 0.095]
                self.data.qpos[adr + 3 : adr + 7] = q_upright
            mujoco.mj_forward(self.model, self.data)
            ev_out = self.evaluate_task()
            results["upright_outside_rack_is_false"] = (
                (not ev_out["success"]) and ev_out["num_loaded"] == 0
            )

            # Invalid: upright plates hovering high above rack -> False
            for name, sy in zip(PLATE_BODY_NAMES, RACK_SLOT_Y_OFFSETS[:3]):
                adr = self._plate_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [
                    rack_pos[0],
                    rack_pos[1] + sy,
                    rack_pos[2] + 0.25,
                ]
                self.data.qpos[adr + 3 : adr + 7] = q_upright
            mujoco.mj_forward(self.model, self.data)
            ev_high = self.evaluate_task()
            results["hovering_above_rack_is_false"] = (
                (not ev_high["success"]) and ev_high["num_loaded"] == 0
            )

            # Partial load: 1 plate upright in slot 0 -> 1/3
            self.reset(seed=0)
            rack_pos = self.data.xpos[self._rack_body_id].copy()
            adr0 = self._plate_jnt_qpos_adr[PLATE_BODY_NAMES[0]]
            self.data.qpos[adr0 : adr0 + 3] = [
                rack_pos[0],
                rack_pos[1] + RACK_SLOT_Y_OFFSETS[0],
                rack_pos[2] + 0.006 + PLATE_RADIUS_M + 0.001,
            ]
            self.data.qpos[adr0 + 3 : adr0 + 7] = q_upright
            mujoco.mj_forward(self.model, self.data)
            ev_part = self.evaluate_task()
            results["partial_loaded_progress"] = (
                (not ev_part["success"])
                and ev_part["num_loaded"] == 1
                and abs(ev_part["progress"] - 1.0 / 3.0) < 1e-9
            )

            # Valid: all 3 plates upright in slots 0, 1, 2 AND physically settled for 1.0 s -> True
            for name, sy in zip(PLATE_BODY_NAMES, RACK_SLOT_Y_OFFSETS[:3]):
                adr = self._plate_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [
                    rack_pos[0],
                    rack_pos[1] + sy,
                    rack_pos[2] + 0.006 + PLATE_RADIUS_M + 0.001,
                ]
                self.data.qpos[adr + 3 : adr + 7] = q_upright
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            hold_action = self.get_arm_state()
            for _ in range(30):  # 1.0 s at 30 Hz
                self.step(hold_action)
            ev_all = self.evaluate_task()
            results["all_loaded_upright_stable_is_true"] = (
                ev_all["success"]
                and ev_all["num_loaded"] == 3
                and ev_all["progress"] == 1.0
                and all(abs(nz) <= 0.55 for nz in ev_all["per_plate_normal_z"].values())
            )
        finally:
            self.config.randomize = saved_randomize
            self.reset(seed=0)
        return results


__all__ = [
    "DISHRACK_BODY_NAME",
    "DISHRACK_XML_PATH",
    "PLATE_BODY_NAMES",
    "PLATE_RADIUS_M",
    "RACK_SLOT_Y_OFFSETS",
    "DishrackTaskEnv",
]
