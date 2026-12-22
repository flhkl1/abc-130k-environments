"""ABC-130K task 2: `sort_the_legos_into_containers_by_color`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from gymnasium import spaces

from env.base_yam_env import TABLE_SURFACE_Z, BaseYAMEnv, SimPhysicsConfig

LEGO_SORTING_XML_PATH: Path = (
    Path(__file__).resolve().parent.parent / "models" / "yam_lego_sorting_scene.xml"
)

LEGO_COLORS: tuple[str, ...] = ("red", "yellow", "blue")
LEGO_BIN_NAMES: dict[str, str] = {
    "red": "red_lego_sorting_bin",
    "yellow": "yellow_lego_sorting_bin",
    "blue": "blue_lego_sorting_bin",
}
LEGO_GOAL_SITE_NAMES: dict[str, str] = {
    "red": "red_lego_bin_goal_region",
    "yellow": "yellow_lego_bin_goal_region",
    "blue": "blue_lego_bin_goal_region",
}
LEGO_BLOCK_COLORS: dict[str, str] = {
    "red_lego_1": "red",
    "red_lego_2": "red",
    "red_lego_3": "red",
    "yellow_lego_1": "yellow",
    "yellow_lego_2": "yellow",
    "yellow_lego_3": "yellow",
    "blue_lego_1": "blue",
    "blue_lego_2": "blue",
    "blue_lego_3": "blue",
}
LEGO_BLOCK_NAMES: tuple[str, ...] = tuple(LEGO_BLOCK_COLORS.keys())


class LegoSortingTaskEnv(BaseYAMEnv):
    """Bimanual YAM LEGO color-sorting environment (9 blocks into 3 colored bins).

    Success predicate (matching `LegoBlocksSortingEvaluator`):
    every block's center of mass resides inside its matching color bin's
    `*_lego_bin_goal_region` oriented bounding box while that bin is upright.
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
            xml_path=xml_path if xml_path is not None else LEGO_SORTING_XML_PATH,
            config=config,
            reward_mode=reward_mode,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            render_camera=render_camera,
            render_width=render_width,
            render_height=render_height,
        )

    def _setup_task_handles(self) -> None:
        self._bin_body_ids: dict[str, int] = {
            c: self._require_id(mujoco.mjtObj.mjOBJ_BODY, LEGO_BIN_NAMES[c]) for c in LEGO_COLORS
        }
        self._bin_jnt_qpos_adr: dict[str, int] = {
            c: int(
                self.model.jnt_qposadr[
                    self._require_id(mujoco.mjtObj.mjOBJ_JOINT, f"{LEGO_BIN_NAMES[c]}_joint")
                ]
            )
            for c in LEGO_COLORS
        }
        self._goal_site_ids: dict[str, int] = {
            c: self._require_id(mujoco.mjtObj.mjOBJ_SITE, LEGO_GOAL_SITE_NAMES[c])
            for c in LEGO_COLORS
        }
        self._goal_half_extents: dict[str, np.ndarray] = {
            c: self.model.site_size[self._goal_site_ids[c]].copy() for c in LEGO_COLORS
        }

        self._block_body_ids: dict[str, int] = {
            name: self._require_id(mujoco.mjtObj.mjOBJ_BODY, name) for name in LEGO_BLOCK_NAMES
        }
        self._block_body_id_to_name: dict[int, str] = {
            bid: name for name, bid in self._block_body_ids.items()
        }
        self._block_jnt_qpos_adr: dict[str, int] = {
            name: int(
                self.model.jnt_qposadr[
                    self._require_id(mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
                ]
            )
            for name in LEGO_BLOCK_NAMES
        }
        self._block_geom_ids: np.ndarray = self._collect_body_geom_ids(
            list(self._block_body_ids.values())
        )

    def _get_task_obs_space(self) -> dict[str, spaces.Space]:
        return {
            "blocks_pos": spaces.Box(
                low=-np.inf, high=np.inf, shape=(len(LEGO_BLOCK_NAMES), 3), dtype=np.float64
            ),
            "bins_pos": spaces.Box(
                low=-np.inf, high=np.inf, shape=(len(LEGO_COLORS), 3), dtype=np.float64
            ),
        }

    def _get_task_obs(self) -> dict[str, np.ndarray]:
        blocks_pos = np.stack(
            [self.data.xipos[self._block_body_ids[n]].copy() for n in LEGO_BLOCK_NAMES], axis=0
        )
        bins_pos = np.stack(
            [self.data.xpos[self._bin_body_ids[c]].copy() for c in LEGO_COLORS], axis=0
        )
        return {"blocks_pos": blocks_pos, "bins_pos": bins_pos}

    def _is_point_in_bin(self, point_world: np.ndarray, color: str) -> bool:
        bin_mat = self.data.xmat[self._bin_body_ids[color]].reshape(3, 3)
        if float(bin_mat[2, 2]) <= 0.5:
            return False
        sid = self._goal_site_ids[color]
        site_pos = self.data.site_xpos[sid]
        site_mat = self.data.site_xmat[sid].reshape(3, 3)
        rel = site_mat.T @ (point_world - site_pos)
        half = self._goal_half_extents[color]
        return bool(np.all(np.abs(rel) <= half))

    def evaluate_task(self) -> dict[str, Any]:
        bins_upright = {
            c: bool(self.data.xmat[self._bin_body_ids[c]].reshape(3, 3)[2, 2] > 0.5)
            for c in LEGO_COLORS
        }
        per_block: dict[str, bool] = {}
        per_color_sorted: dict[str, int] = {c: 0 for c in LEGO_COLORS}
        num_sorted = 0
        num_wrong_bin = 0

        for name in LEGO_BLOCK_NAMES:
            target_color = LEGO_BLOCK_COLORS[name]
            com = self.data.xipos[self._block_body_ids[name]]
            in_target = self._is_point_in_bin(com, target_color)
            per_block[name] = in_target
            if in_target:
                num_sorted += 1
                per_color_sorted[target_color] += 1
            else:
                for other_c in LEGO_COLORS:
                    if other_c != target_color and self._is_point_in_bin(com, other_c):
                        num_wrong_bin += 1
                        break

        total = len(LEGO_BLOCK_NAMES)
        return {
            "success": num_sorted == total,
            "progress": float(num_sorted) / float(total),
            "num_sorted": num_sorted,
            "total_blocks": total,
            "num_wrong_bin": num_wrong_bin,
            "bins_upright": bins_upright,
            "per_block": per_block,
            "per_color_sorted": per_color_sorted,
        }

    def _compute_reward(self, task_eval: dict[str, Any]) -> float:
        if self.reward_mode == "sparse":
            return float(task_eval["progress"])

        tcp = self.get_tcp_poses()
        contacts = self.get_gripper_object_contacts(self._block_body_id_to_name)

        unsorted_dists: list[float] = []
        transport_sum = 0.0
        for name in LEGO_BLOCK_NAMES:
            bid = self._block_body_ids[name]
            bpos = self.data.xipos[bid]
            target_bin_xy = self.data.xpos[self._bin_body_ids[LEGO_BLOCK_COLORS[name]]][:2]
            dist_xy = float(np.linalg.norm(bpos[:2] - target_bin_xy))
            transport_sum += 1.0 - math.tanh(3.0 * dist_xy)
            if not task_eval["per_block"][name]:
                d_l = float(np.linalg.norm(tcp["left_pos"] - bpos))
                d_r = float(np.linalg.norm(tcp["right_pos"] - bpos))
                unsorted_dists.append(min(d_l, d_r))

        reach_reward = (
            0.25 * (1.0 - math.tanh(5.0 * min(unsorted_dists))) if unsorted_dists else 0.25
        )
        transport_reward = 0.50 * (transport_sum / float(len(LEGO_BLOCK_NAMES)))

        pinched = set(contacts["left_both_fingers"]) | set(contacts["right_both_fingers"])
        touched = set(contacts["left"]) | set(contacts["right"])
        grasp_reward = 0.0
        if pinched:
            grasp_reward += 0.25
            max_lift = max(
                float(self.data.xipos[self._block_body_ids[b]][2] - TABLE_SURFACE_Z - 0.008)
                for b in pinched
            )
            grasp_reward += 0.25 * float(np.clip(max_lift / 0.12, 0.0, 1.0))
        elif touched:
            grasp_reward += 0.10

        placement_reward = (
            float(task_eval["num_sorted"])
            - 0.25 * float(task_eval["num_wrong_bin"])
            + (2.0 if task_eval["success"] else 0.0)
        )
        return float(reach_reward + grasp_reward + transport_reward + placement_reward)

    def _apply_task_randomization(self, rng: np.random.Generator) -> dict[str, Any]:
        # 1. Small bin XY jitter (bins spaced 0.30 m apart along Y)
        bin_xy_record: dict[str, list[float]] = {}
        bin_xys: list[np.ndarray] = []
        for c in LEGO_COLORS:
            adr = self._bin_jnt_qpos_adr[c]
            dxy = rng.uniform(-0.02, 0.02, size=2)
            self.data.qpos[adr : adr + 2] += dxy
            self.data.qpos[adr] = float(np.clip(self.data.qpos[adr], 0.66, 0.75))
            self.data.qpos[adr + 1] = float(np.clip(self.data.qpos[adr + 1], -0.45, 0.45))
            xy = self.data.qpos[adr : adr + 2].copy()
            bin_xys.append(xy)
            bin_xy_record[c] = xy.tolist()

        # 2. Block XY & yaw jitter with non-overlap rejection
        placed_xys: list[np.ndarray] = []
        block_record: dict[str, list[float]] = {}
        for name in LEGO_BLOCK_NAMES:
            adr = self._block_jnt_qpos_adr[name]
            base_xy = self.data.qpos[adr : adr + 2].copy()
            new_xy = base_xy.copy()
            for _ in range(30):
                cand = base_xy + rng.uniform(-0.025, 0.025, size=2)
                cand[0] = float(np.clip(cand[0], 0.35, 0.59))
                cand[1] = float(np.clip(cand[1], -0.22, 0.25))
                clear_blocks = all(np.linalg.norm(cand - prev) >= 0.055 for prev in placed_xys)
                clear_bins = all(np.linalg.norm(cand - bxy) >= 0.12 for bxy in bin_xys)
                if clear_blocks and clear_bins:
                    new_xy = cand
                    break
            self.data.qpos[adr : adr + 2] = new_xy
            placed_xys.append(new_xy)

            yaw = float(rng.uniform(-math.pi, math.pi))
            self._apply_world_yaw_to_freejoint(adr, yaw)
            block_record[name] = [float(new_xy[0]), float(new_xy[1]), yaw]

        # 3. Mass & friction scaling on blocks
        phys_dr = self._scale_bodies_mass_and_friction(
            rng, self._block_body_ids, self._block_geom_ids
        )
        return {"bins_xy": bin_xy_record, "blocks_xy_yaw": block_record, **phys_dr}

    def run_predicate_self_test(self) -> dict[str, bool]:
        saved_randomize = self.config.randomize
        self.config.randomize = False
        results: dict[str, bool] = {}
        try:
            self.reset(seed=0)
            ev0 = self.evaluate_task()
            results["reset_is_false"] = (
                (not ev0["success"]) and ev0["num_sorted"] == 0 and ev0["progress"] == 0.0
            )

            # Wrong color bins -> 0 sorted, 9 wrong bin
            wrong_map = {"red": "blue", "yellow": "red", "blue": "yellow"}
            offsets = [(-0.02, 0.0), (0.0, 0.0), (0.02, 0.0)]
            for idx, name in enumerate(LEGO_BLOCK_NAMES):
                wrong_c = wrong_map[LEGO_BLOCK_COLORS[name]]
                site_pos = self.data.site_xpos[self._goal_site_ids[wrong_c]]
                dx, dy = offsets[idx % 3]
                adr = self._block_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [site_pos[0] + dx, site_pos[1] + dy, site_pos[2]]
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            ev_wrong = self.evaluate_task()
            results["wrong_color_bin_is_false"] = (
                (not ev_wrong["success"])
                and ev_wrong["num_sorted"] == 0
                and ev_wrong["num_wrong_bin"] == len(LEGO_BLOCK_NAMES)
            )

            # Partial sort: only red blocks in red bin -> 3/9
            self.reset(seed=0)
            red_site = self.data.site_xpos[self._goal_site_ids["red"]].copy()
            for idx, name in enumerate(("red_lego_1", "red_lego_2", "red_lego_3")):
                dx, dy = offsets[idx]
                adr = self._block_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [red_site[0] + dx, red_site[1] + dy, red_site[2]]
            mujoco.mj_forward(self.model, self.data)
            ev_part = self.evaluate_task()
            results["partial_sort_progress"] = (
                (not ev_part["success"])
                and ev_part["num_sorted"] == 3
                and abs(ev_part["progress"] - 3.0 / 9.0) < 1e-9
            )

            # All 9 blocks in matching color bins -> True
            for idx, name in enumerate(LEGO_BLOCK_NAMES):
                target_c = LEGO_BLOCK_COLORS[name]
                site_pos = self.data.site_xpos[self._goal_site_ids[target_c]]
                dx, dy = offsets[idx % 3]
                adr = self._block_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [site_pos[0] + dx, site_pos[1] + dy, site_pos[2]]
            mujoco.mj_forward(self.model, self.data)
            ev_all = self.evaluate_task()
            results["all_sorted_is_true"] = (
                ev_all["success"] and ev_all["num_sorted"] == 9 and ev_all["progress"] == 1.0
            )

            # Hovering above bin rims -> False
            for idx, name in enumerate(LEGO_BLOCK_NAMES):
                target_c = LEGO_BLOCK_COLORS[name]
                site_pos = self.data.site_xpos[self._goal_site_ids[target_c]]
                half_z = float(self._goal_half_extents[target_c][2])
                adr = self._block_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [
                    site_pos[0],
                    site_pos[1],
                    site_pos[2] + half_z + 0.05,
                ]
            mujoco.mj_forward(self.model, self.data)
            ev_above = self.evaluate_task()
            results["hovering_above_bin_is_false"] = (
                (not ev_above["success"]) and ev_above["num_sorted"] == 0
            )

            # Tipped bins -> False
            for c in LEGO_COLORS:
                b_adr = self._bin_jnt_qpos_adr[c]
                self.data.qpos[b_adr + 3 : b_adr + 7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            for idx, name in enumerate(LEGO_BLOCK_NAMES):
                target_c = LEGO_BLOCK_COLORS[name]
                site_pos = self.data.site_xpos[self._goal_site_ids[target_c]]
                adr = self._block_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = site_pos
            mujoco.mj_forward(self.model, self.data)
            ev_tip = self.evaluate_task()
            results["tipped_bin_is_false"] = (
                (not ev_tip["success"]) and ev_tip["num_sorted"] == 0
            )
        finally:
            self.config.randomize = saved_randomize
            self.reset(seed=0)
        return results


__all__ = [
    "LEGO_BIN_NAMES",
    "LEGO_BLOCK_COLORS",
    "LEGO_BLOCK_NAMES",
    "LEGO_COLORS",
    "LEGO_SORTING_XML_PATH",
    "LegoSortingTaskEnv",
]
