"""Unified task registry and factory for all 5 ABC-130K rigid-body YAM tasks."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym

from env.abc_bottles_env import BIN_BODY_NAME, BOTTLE_BODY_NAMES, SimPhysicsConfig
from env.base_yam_env import CALIBRATED_YAM_CONFIG, make_calibrated_config
from env.tasks.bottles import BOTTLES_XML_PATH, BottlesTaskEnv
from env.tasks.dishrack import (
    DISHRACK_BODY_NAME,
    DISHRACK_XML_PATH,
    PLATE_BODY_NAMES,
    DishrackTaskEnv,
)
from env.tasks.lego_sorting import (
    LEGO_BIN_NAMES,
    LEGO_BLOCK_NAMES,
    LEGO_SORTING_XML_PATH,
    LegoSortingTaskEnv,
)
from env.tasks.mug_flip import (
    MUG_BODY_NAMES,
    MUG_FLIP_XML_PATH,
    TRAY_BODY_NAME,
    MugFlipTaskEnv,
)
from env.tasks.sweep import (
    SWEEP_BIN_BODY_NAME,
    SWEEP_BRUSH_BODY_NAME,
    SWEEP_DUSTPAN_BODY_NAME,
    SWEEP_SCRAP_BODY_NAMES,
    SWEEP_XML_PATH,
    SweepTaskEnv,
)

TASK_NAMES: tuple[str, ...] = (
    "put_the_plastic_bottles_in_the_bin",
    "sort_the_legos_into_containers_by_color",
    "load_the_plates_into_the_dish_rack",
    "turn_the_mug_right_side_up",
    "sweep_away_the_paper_scraps_from_the_table",
)

TASK_ALIASES: dict[str, str] = {
    "bottles": "put_the_plastic_bottles_in_the_bin",
    "lego_sorting": "sort_the_legos_into_containers_by_color",
    "dishrack": "load_the_plates_into_the_dish_rack",
    "mug_flip": "turn_the_mug_right_side_up",
    "sweep": "sweep_away_the_paper_scraps_from_the_table",
}

TASK_SPECS: dict[str, dict[str, Any]] = {
    "put_the_plastic_bottles_in_the_bin": {
        "canonical_name": "put_the_plastic_bottles_in_the_bin",
        "alias": "bottles",
        "env_cls": BottlesTaskEnv,
        "xml_path": BOTTLES_XML_PATH,
        "real_episodes": 3847,
        "description": (
            "Pick up all 4 plastic water bottles scattered on the tabletop and place them "
            "inside the upright cylindrical recycling bin."
        ),
        "object_bodies": (BIN_BODY_NAME, *BOTTLE_BODY_NAMES),
        "success_predicate": (
            "All 4 bottle CoMs lie inside the upright bin cylinder "
            "(radial <= r_inner, floor_z <= z_local <= rim_z)."
        ),
    },
    "sort_the_legos_into_containers_by_color": {
        "canonical_name": "sort_the_legos_into_containers_by_color",
        "alias": "lego_sorting",
        "env_cls": LegoSortingTaskEnv,
        "xml_path": LEGO_SORTING_XML_PATH,
        "real_episodes": None,
        "description": (
            "Sort 9 colored LEGO bricks (3 red, 3 yellow, 3 blue) into their matching "
            "color-coded tabletop sorting bins."
        ),
        "object_bodies": (*LEGO_BIN_NAMES.values(), *LEGO_BLOCK_NAMES),
        "success_predicate": (
            "All 9 brick CoMs lie within their color-matched upright bin goal region "
            "(`*_lego_bin_goal_region` OBB)."
        ),
    },
    "load_the_plates_into_the_dish_rack": {
        "canonical_name": "load_the_plates_into_the_dish_rack",
        "alias": "dishrack",
        "env_cls": DishrackTaskEnv,
        "xml_path": DISHRACK_XML_PATH,
        "real_episodes": None,
        "description": (
            "Pick up 3 ceramic plates lying flat on the table and load each plate upright "
            "into the slotted tabletop dishrack."
        ),
        "object_bodies": (DISHRACK_BODY_NAME, *PLATE_BODY_NAMES),
        "success_predicate": (
            "All 3 plate CoMs are inside the upright dishrack XY bounds, elevated above table "
            "(z >= 0.805 m, z_local <= 0.165 m), standing upright (|n_z| <= 0.55), and released."
        ),
    },
    "turn_the_mug_right_side_up": {
        "canonical_name": "turn_the_mug_right_side_up",
        "alias": "mug_flip",
        "env_cls": MugFlipTaskEnv,
        "xml_path": MUG_FLIP_XML_PATH,
        "real_episodes": None,
        "description": (
            "Flip all 4 upside-down mugs seated in the tabletop tray so they rest upright."
        ),
        "object_bodies": (TRAY_BODY_NAME, *MUG_BODY_NAMES),
        "success_predicate": (
            "All 4 mugs have local +Z aligned upright (local_z_world_z >= 0.95) and "
            "rest at surface height (TABLE_SURFACE_Z <= z <= rest_height + 0.03 m)."
        ),
    },
    "sweep_away_the_paper_scraps_from_the_table": {
        "canonical_name": "sweep_away_the_paper_scraps_from_the_table",
        "alias": "sweep",
        "env_cls": SweepTaskEnv,
        "xml_path": SWEEP_XML_PATH,
        "real_episodes": None,
        "description": (
            "Use the brush and dustpan to sweep all 7 crumpled paper scraps from the table "
            "into the upright tabletop waste bin."
        ),
        "object_bodies": (
            SWEEP_BIN_BODY_NAME,
            SWEEP_BRUSH_BODY_NAME,
            SWEEP_DUSTPAN_BODY_NAME,
            *SWEEP_SCRAP_BODY_NAMES,
        ),
        "success_predicate": (
            "All 7 paper scrap CoMs lie inside the upright waste bin interior cylinder "
            "(radial_xz <= r_inner, floor_y <= y_local <= rim_y)."
        ),
    },
}


def resolve_task_name(task_name: str) -> str:
    """Resolve a canonical ABC-130K task slug or short alias to its canonical task name."""
    key = task_name.strip()
    if key in TASK_SPECS:
        return key
    if key in TASK_ALIASES:
        return TASK_ALIASES[key]
    valid = list(TASK_NAMES) + list(TASK_ALIASES.keys())
    raise ValueError(f"Unknown task {task_name!r}. Valid task names/aliases: {valid}")


def _maybe_ensure_task_assets(canonical_name: str) -> None:
    try:
        from scripts.download_assets import ensure_task_assets
    except ImportError:
        import sys

        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from scripts.download_assets import ensure_task_assets

    ensure_task_assets(canonical_name)


def make_env(
    task_name: str,
    *,
    randomize: bool = False,
    reward_mode: Literal["dense", "sparse"] = "dense",
    calibrated: bool = True,
    auto_download_assets: bool = True,
    config: SimPhysicsConfig | None = None,
    **kwargs: Any,
) -> gym.Env:
    """Instantiate any of the 5 ABC-130K bimanual YAM Gymnasium environments.

    Args:
        task_name: Canonical ABC-130K task slug or short alias
            (`"bottles"`, `"lego_sorting"`, `"dishrack"`, `"mug_flip"`, `"sweep"`).
        randomize: Enable Bucket 1 (motor/delay) + Bucket 2 (object layout/mass/friction) DR.
        reward_mode: `"dense"` (staged shaping + terminal bonus) or `"sparse"` (progress in [0, 1]).
        calibrated: When `config` is None, use Gate-1 calibrated 30.00 Hz YAM dynamics (`True`)
            or uncalibrated baseline defaults (`False`).
        auto_download_assets: If True, automatically verify/fetch missing mesh archives via
            `scripts.download_assets.ensure_task_assets`.
        config: Optional explicit `SimPhysicsConfig` overriding `calibrated`.
        **kwargs: Forwarded to the task environment constructor (e.g. `max_episode_steps`,
            `render_mode`, `render_camera`, `render_width`, `render_height`).
    """
    canonical = resolve_task_name(task_name)
    if auto_download_assets:
        _maybe_ensure_task_assets(canonical)

    if config is not None:
        resolved_cfg = dataclasses.replace(config, randomize=bool(config.randomize or randomize))
    elif calibrated:
        resolved_cfg = make_calibrated_config(randomize=randomize)
    else:
        resolved_cfg = SimPhysicsConfig(randomize=randomize)

    env_cls = TASK_SPECS[canonical]["env_cls"]
    return env_cls(config=resolved_cfg, reward_mode=reward_mode, **kwargs)


__all__ = [
    "CALIBRATED_YAM_CONFIG",
    "TASK_ALIASES",
    "TASK_NAMES",
    "TASK_SPECS",
    "make_env",
    "resolve_task_name",
]
