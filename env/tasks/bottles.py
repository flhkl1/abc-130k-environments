"""ABC-130K task 1: `put_the_plastic_bottles_in_the_bin`."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from env.abc_bottles_env import (
    BIN_BODY_NAME,
    BOTTLE_BODY_NAMES,
    DEFAULT_XML_PATH,
    ABCBottlesEnv,
    SimPhysicsConfig,
)
from env.base_yam_env import make_calibrated_config

BOTTLES_XML_PATH: Path = DEFAULT_XML_PATH


class BottlesTaskEnv(ABCBottlesEnv):
    """Calibrated wrapper/subclass of `ABCBottlesEnv` with unified multi-task API.

    Defaults to our Gate-1 calibrated 30.00 Hz YAM dynamics (`CALIBRATED_YAM_CONFIG`)
    and adds `evaluate_task()`, unified `info["task_eval"]`/`info["success"]`/`info["progress"]`,
    and `run_predicate_self_test()`, while remaining 100% compatible with `ABCBottlesEnv`.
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
        resolved_cfg = (
            dataclasses.replace(config) if config is not None else make_calibrated_config()
        )
        super().__init__(
            config=resolved_cfg,
            xml_path=xml_path if xml_path is not None else BOTTLES_XML_PATH,
            reward_mode=reward_mode,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            render_camera=render_camera,
            render_width=render_width,
            render_height=render_height,
        )

    def evaluate_task(self) -> dict[str, Any]:
        ev = self.evaluate_bottles_in_bin()
        total = int(ev["total_bottles"])
        placed = int(ev["num_in_bin"])
        return {
            **ev,
            "success": bool(ev["all_in_bin"]),
            "progress": float(placed) / float(total) if total > 0 else 0.0,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        task_eval = self.evaluate_task()
        info["task_eval"] = task_eval
        info["success"] = bool(task_eval["success"])
        info["progress"] = float(task_eval["progress"])
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(action)
        task_eval = self.evaluate_task()
        info["task_eval"] = task_eval
        info["success"] = bool(task_eval["success"])
        info["progress"] = float(task_eval["progress"])
        return obs, float(reward), bool(terminated), bool(truncated), info

    def run_predicate_self_test(self) -> dict[str, bool]:
        """Verify geometric bottle-in-bin predicate on nominal, goal, and near-miss states."""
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
            offsets = [(-0.04, -0.04), (0.04, -0.04), (-0.04, 0.04), (0.04, 0.04)]
            inside_z = float(bin_pos[2] + self._bin_floor_z + 0.06)

            # Partial placement: 2/4 bottles inside bin
            for name, (dx, dy) in zip(BOTTLE_BODY_NAMES[:2], offsets[:2]):
                adr = self._bottle_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [bin_pos[0] + dx, bin_pos[1] + dy, inside_z]
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            ev_partial = self.evaluate_task()
            results["partial_placement_progress"] = (
                (not ev_partial["success"])
                and ev_partial["num_in_bin"] == 2
                and abs(ev_partial["progress"] - 0.5) < 1e-9
            )

            # All 4 bottles inside upright bin -> True
            for name, (dx, dy) in zip(BOTTLE_BODY_NAMES, offsets):
                adr = self._bottle_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [bin_pos[0] + dx, bin_pos[1] + dy, inside_z]
                self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self.model, self.data)
            ev_all = self.evaluate_task()
            results["all_placed_is_true"] = (
                ev_all["success"] and ev_all["num_in_bin"] == 4 and ev_all["progress"] == 1.0
            )

            # Near-miss: hovering above bin rim -> False
            above_z = float(bin_pos[2] + self._bin_rim_z + 0.05)
            for name, (dx, dy) in zip(BOTTLE_BODY_NAMES, offsets):
                adr = self._bottle_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [bin_pos[0] + dx, bin_pos[1] + dy, above_z]
            mujoco.mj_forward(self.model, self.data)
            ev_above = self.evaluate_task()
            results["near_miss_above_rim_is_false"] = (
                (not ev_above["success"]) and ev_above["num_in_bin"] == 0
            )

            # Near-miss: just outside bin wall -> False
            outside_r = float(self._bin_inner_radius + 0.05)
            for idx, name in enumerate(BOTTLE_BODY_NAMES):
                adr = self._bottle_jnt_qpos_adr[name]
                angle = idx * (np.pi / 2.0)
                self.data.qpos[adr : adr + 3] = [
                    bin_pos[0] + outside_r * np.cos(angle),
                    bin_pos[1] + outside_r * np.sin(angle),
                    inside_z,
                ]
            mujoco.mj_forward(self.model, self.data)
            ev_out = self.evaluate_task()
            results["near_miss_outside_wall_is_false"] = (
                (not ev_out["success"]) and ev_out["num_in_bin"] == 0
            )

            # Invalid: tipped bin 90 deg even with bottles near bin origin -> False
            self.data.qpos[self._bin_jnt_qpos_adr + 3 : self._bin_jnt_qpos_adr + 7] = [
                np.sqrt(0.5),
                np.sqrt(0.5),
                0.0,
                0.0,
            ]
            for name, (dx, dy) in zip(BOTTLE_BODY_NAMES, offsets):
                adr = self._bottle_jnt_qpos_adr[name]
                self.data.qpos[adr : adr + 3] = [bin_pos[0] + dx, bin_pos[1] + dy, inside_z]
            mujoco.mj_forward(self.model, self.data)
            ev_tipped = self.evaluate_task()
            results["tipped_bin_is_false"] = (
                (not ev_tipped["bin_upright"])
                and (not ev_tipped["success"])
                and ev_tipped["num_in_bin"] == 0
            )
        finally:
            self.config.randomize = saved_randomize
            self.reset(seed=0)
        return results


__all__ = ["BIN_BODY_NAME", "BOTTLE_BODY_NAMES", "BOTTLES_XML_PATH", "BottlesTaskEnv"]
