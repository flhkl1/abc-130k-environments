"""ABC-130K task 4: `turn_the_mug_right_side_up`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from gymnasium import spaces

from env.base_yam_env import TABLE_SURFACE_Z, BaseYAMEnv, SimPhysicsConfig

MUG_FLIP_XML_PATH: Path = (
    Path(__file__).resolve().parent.parent / "models" / "yam_mug_flip_scene.xml"
)

MUG_BODY_NAMES: tuple[str, ...] = ("mug_1", "mug_2", "mug_3", "mug_4")
TRAY_BODY_NAME: str = "tray"


class MugFlipTaskEnv(BaseYAMEnv):
    """Bimanual YAM mug-flipping environment (4 upside-down mugs on a tray).

    Success predicate (matching `MugFlipUprightEvaluator`):
    for every mug:
      1. `local_z_world_z >= 0.95` (mug local +Z within ~18.2 deg of world +Z).
      2. `TABLE_SURFACE_Z <= height <= rest_height + 0.03` (resting on tray/table,
         not suspended midair or knocked off the table).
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
            xml_path=xml_path if xml_path is not None else MUG_FLIP_XML_PATH,
            config=config,
            reward_mode=reward_mode,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            render_camera=render_camera,
            render_width=render_width,
            render_height=render_height,
        )

    def _setup_task_handles(self) -> None:
        self._tray_body_id: int = self._require_id(mujoco.mjtObj.mjOBJ_BODY, TRAY_BODY_NAME)
        self._mug_body_ids: dict[str, int] = {
            name: self._require_id(mujoco.mjtObj.mjOBJ_BODY, name) for name in MUG_BODY_NAMES
        }
        self._mug_body_id_to_name: dict[int, str] = {
            bid: name for name, bid in self._mug_body_ids.items()
        }
        self._mug_jnt_qpos_adr: dict[str, int] = {
            name: int(
                self.model.jnt_qposadr[self._require_id(mujoco.mjtObj.mjOBJ_JOINT, f"{name}_jnt")]
            )
            for name in MUG_BODY_NAMES
        }
        self._mug_geom_ids: np.ndarray = self._collect_body_geom_ids(
            list(self._mug_body_ids.values())
        )
        # Resting height of a mug seated on the tray (measured at home keyframe ~0.803 m)
        self._rest_height: float = float(
            np.mean([self.data.xpos[bid][2] for bid in self._mug_body_ids.values()])
        )

    def _get_task_obs_space(self) -> dict[str, spaces.Space]:
        n = len(MUG_BODY_NAMES)
        return {
            "mugs_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(n, 3), dtype=np.float64),
            "mugs_up_vec": spaces.Box(low=-1.0, high=1.0, shape=(n, 3), dtype=np.float64),
            "tray_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float64),
        }

    def _get_task_obs(self) -> dict[str, np.ndarray]:
        mugs_pos = np.stack(
            [self.data.xpos[self._mug_body_ids[n]].copy() for n in MUG_BODY_NAMES], axis=0
        )
        mugs_up = np.stack(
            [
                np.clip(self.data.xmat[self._mug_body_ids[n]].reshape(3, 3)[:, 2], -1.0, 1.0)
                for n in MUG_BODY_NAMES
            ],
            axis=0,
        )
        return {
            "mugs_pos": mugs_pos,
            "mugs_up_vec": mugs_up,
            "tray_pos": self.data.xpos[self._tray_body_id].copy(),
        }

    def evaluate_task(self) -> dict[str, Any]:
        per_mug: dict[str, bool] = {}
        per_mug_z_dot: dict[str, float] = {}
        per_mug_height: dict[str, float] = {}
        num_upright = 0

        max_rest_z = self._rest_height + 0.03
        for name in MUG_BODY_NAMES:
            bid = self._mug_body_ids[name]
            pos = self.data.xpos[bid]
            mat = self.data.xmat[bid].reshape(3, 3)
            local_z_world_z = float(mat[2, 2])
            height = float(pos[2])

            per_mug_z_dot[name] = local_z_world_z
            per_mug_height[name] = height

            is_upright = bool(
                local_z_world_z >= 0.95 and TABLE_SURFACE_Z <= height <= max_rest_z
            )
            per_mug[name] = is_upright
            if is_upright:
                num_upright += 1

        total = len(MUG_BODY_NAMES)
        return {
            "success": num_upright == total,
            "progress": float(num_upright) / float(total),
            "num_upright": num_upright,
            "total_mugs": total,
            "rest_height": self._rest_height,
            "per_mug": per_mug,
            "per_mug_z_dot": per_mug_z_dot,
            "per_mug_height": per_mug_height,
        }

    def _compute_reward(self, task_eval: dict[str, Any]) -> float:
        if self.reward_mode == "sparse":
            return float(task_eval["progress"])

        tcp = self.get_tcp_poses()
        contacts = self.get_gripper_object_contacts(self._mug_body_id_to_name)

        unflipped_dists: list[float] = []
        orient_sum = 0.0
        for name in MUG_BODY_NAMES:
            bid = self._mug_body_ids[name]
            mpos = self.data.xpos[bid]
            z_dot = float(task_eval["per_mug_z_dot"][name])
            orient_sum += 0.5 * (z_dot + 1.0)
            if not task_eval["per_mug"][name]:
                d_l = float(np.linalg.norm(tcp["left_pos"] - mpos))
                d_r = float(np.linalg.norm(tcp["right_pos"] - mpos))
                unflipped_dists.append(min(d_l, d_r))

        reach_reward = (
            0.25 * (1.0 - math.tanh(5.0 * min(unflipped_dists))) if unflipped_dists else 0.25
        )
        orient_reward = 0.50 * (orient_sum / float(len(MUG_BODY_NAMES)))

        pinched = set(contacts["left_both_fingers"]) | set(contacts["right_both_fingers"])
        touched = set(contacts["left"]) | set(contacts["right"])
        grasp_reward = 0.20 if pinched else (0.08 if touched else 0.0)

        flip_reward = float(task_eval["num_upright"]) + (2.0 if task_eval["success"] else 0.0)
        return float(reach_reward + grasp_reward + orient_reward + flip_reward)

    def _apply_task_randomization(self, rng: np.random.Generator) -> dict[str, Any]:
        # 1. Mug XY jitter (kept safely inside tray without mug-mug overlap) + full yaw
        placed_xys: list[np.ndarray] = []
        mugs_record: dict[str, list[float]] = {}
        for name in MUG_BODY_NAMES:
            adr = self._mug_jnt_qpos_adr[name]
            base_xy = self.data.qpos[adr : adr + 2].copy()
            new_xy = base_xy.copy()
            for _ in range(30):
                cand = base_xy + rng.uniform(-0.012, 0.012, size=2)
                cand[0] = float(np.clip(cand[0], 0.565, 0.730))
                cand[1] = float(np.clip(cand[1], -0.068, 0.072))
                if all(np.linalg.norm(cand - prev) >= 0.098 for prev in placed_xys):
                    new_xy = cand
                    break
            self.data.qpos[adr : adr + 2] = new_xy
            placed_xys.append(new_xy)

            yaw = float(rng.uniform(-math.pi, math.pi))
            self._apply_world_yaw_to_freejoint(adr, yaw)
            mugs_record[name] = [float(new_xy[0]), float(new_xy[1]), yaw]

        # 2. Mug mass & friction DR
        phys_dr = self._scale_bodies_mass_and_friction(
            rng, self._mug_body_ids, self._mug_geom_ids
        )
        return {"mugs_xy_yaw": mugs_record, **phys_dr}

    def run_predicate_self_test(self) -> dict[str, bool]:
        saved_randomize = self.config.randomize
        self.config.randomize = False
        results: dict[str, bool] = {}
        try:
            self.reset(seed=0)
            ev0 = self.evaluate_task()
            results["reset_is_false"] = (
                (not ev0["success"]) and ev0["num_upright"] == 0 and ev0["progress"] == 0.0
            )

            # Invalid: mugs tilted 45 deg (z_dot = 0.707 < 0.95) -> False
            q_tilt45 = np.array([math.cos(math.pi / 8.0), math.sin(math.pi / 8.0), 0.0, 0.0])
            for name in MUG_BODY_NAMES:
                adr = self._mug_jnt_qpos_adr[name]
                self.data.qpos[adr + 3 : adr + 7] = q_tilt45
            mujoco.mj_forward(self.model, self.data)
            ev_tilt = self.evaluate_task()
            results["tilted_45deg_is_false"] = (
                (not ev_tilt["success"]) and ev_tilt["num_upright"] == 0
            )

            # Invalid: mugs upright but hovering 8 cm above rest_height -> False
            for name in MUG_BODY_NAMES:
                adr = self._mug_jnt_qpos_adr[name]
                self.data.qpos[adr + 2] = self._rest_height + 0.08
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            ev_air = self.evaluate_task()
            results["upright_midair_is_false"] = (
                (not ev_air["success"]) and ev_air["num_upright"] == 0
            )

            # Partial flip: 2/4 mugs upright at rest -> 0.5 progress
            self.reset(seed=0)
            for name in MUG_BODY_NAMES[:2]:
                adr = self._mug_jnt_qpos_adr[name]
                self.data.qpos[adr + 2] = self._rest_height
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            ev_part = self.evaluate_task()
            results["partial_flipped_progress"] = (
                (not ev_part["success"])
                and ev_part["num_upright"] == 2
                and abs(ev_part["progress"] - 0.5) < 1e-9
            )

            # Valid: all 4 mugs upright at rest -> True
            for name in MUG_BODY_NAMES:
                adr = self._mug_jnt_qpos_adr[name]
                self.data.qpos[adr + 2] = self._rest_height
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            ev_all = self.evaluate_task()
            results["all_upright_at_rest_is_true"] = (
                ev_all["success"] and ev_all["num_upright"] == 4 and ev_all["progress"] == 1.0
            )
        finally:
            self.config.randomize = saved_randomize
            self.reset(seed=0)
        return results


__all__ = ["MUG_BODY_NAMES", "MUG_FLIP_XML_PATH", "TRAY_BODY_NAME", "MugFlipTaskEnv"]
