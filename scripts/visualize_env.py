#!/usr/bin/env python3
"""Clean multi-mode visualizer for all 5 ABC-130K bimanual YAM MuJoCo tasks.

Works cleanly on any machine (macOS / Linux / Windows with GUI OR headless
server / SSH / sandbox without OpenGL):

Modes (`--mode`):
  - `interactive`: Launches MuJoCo's native interactive 3D viewer
                   (`mujoco.viewer.launch_passive`) with real-time stepping
                   (`--policy hold | sine | random`) and live terminal status.
  - `snapshot`:    Headless-safe, zero-OpenGL publication-grade Matplotlib
                   visualization:
                     * Single task -> 2-panel (Top-Down XY Tabletop Map +
                       3D Isometric View) with live arm chains, object
                       footprints/orientations, and task predicate badge.
                     * `--task all` -> 2x5 overview gallery across all 5 tasks.
  - `rgb`:         Offscreen `mujoco.Renderer` 2x2 camera mosaic
                   (`top`, `overhead`, `left`, `right`) saved to PNG (and
                   optional MP4/GIF rollout if `--steps > 1`), gracefully
                   falling back to `snapshot` mode if OpenGL offscreen context
                   is unavailable.
  - `auto`:        Uses `interactive` if `--interactive` or GUI available for
                   a single task (without explicit `--out`), otherwise tries
                   `rgb` -> `snapshot` cleanly.

Examples:
    python scripts/visualize_env.py --task all --mode snapshot
    python scripts/visualize_env.py --task bottles --mode snapshot
    python scripts/visualize_env.py --task lego_sorting --mode rgb
    mjpython scripts/visualize_env.py --task dishrack --mode interactive --policy sine
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

# Ensure repository root is importable regardless of current working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Tabletop workspace bounds matching all 5 ABC-130K YAM scenes
TABLE_X_MIN: float = 0.30
TABLE_X_MAX: float = 0.90
TABLE_Y_MIN: float = -0.65
TABLE_Y_MAX: float = 0.65
TABLE_Z: float = 0.75

# Kinematic chain body names for both i2rt YAM arms
LEFT_ARM_CHAIN: tuple[str, ...] = (
    "left_arm",
    "left_link_1",
    "left_link_2",
    "left_link_3",
    "left_link_4",
    "left_link_5",
    "left_link_6",
)
RIGHT_ARM_CHAIN: tuple[str, ...] = (
    "right_arm",
    "right_link_1",
    "right_link_2",
    "right_link_3",
    "right_link_4",
    "right_link_5",
    "right_link_6",
)

# Built-in task alias keywords -> substring match against canonical TASK_NAMES
_ALIAS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "bottles": ("bottle",),
    "bottle": ("bottle",),
    "put_bottles": ("bottle",),
    "lego_sorting": ("lego",),
    "lego": ("lego",),
    "legos": ("lego",),
    "sort_legos": ("lego",),
    "dishrack": ("dish", "plate"),
    "dish_rack": ("dish", "plate"),
    "plates": ("plate", "dish"),
    "plate": ("plate", "dish"),
    "mug_flip": ("mug",),
    "mug": ("mug",),
    "mugs": ("mug",),
    "flip_mug": ("mug",),
    "sweep": ("sweep", "paper", "scrap"),
    "paper": ("sweep", "paper", "scrap"),
    "scraps": ("sweep", "paper", "scrap"),
}

_PRETTY_TITLES: tuple[tuple[str, str, str], ...] = (
    ("bottle", "bottles", "Plastic Bottles -> Bin"),
    ("lego", "lego_sorting", "Color Lego Sorting"),
    ("dish", "dishrack", "Load Plates into Dish Rack"),
    ("plate", "dishrack", "Load Plates into Dish Rack"),
    ("mug", "mug_flip", "Flip Mugs Right-Side Up"),
    ("sweep", "sweep", "Sweep Paper Scraps"),
    ("paper", "sweep", "Sweep Paper Scraps"),
)


# ---------------------------------------------------------------------------
# Registry helpers (lazy import so script compiles even before registry loads)
# ---------------------------------------------------------------------------


def _load_registry() -> tuple[tuple[str, ...], dict[str, Any], Any]:
    from env.registry import TASK_NAMES, TASK_SPECS, make_env

    return tuple(TASK_NAMES), dict(TASK_SPECS), make_env


def short_task_slug(task_name: str) -> str:
    low = task_name.lower()
    for needle, slug, _ in _PRETTY_TITLES:
        if needle in low:
            return slug
    return low.replace(" ", "_")


def pretty_task_title(task_name: str) -> str:
    low = task_name.lower()
    for needle, _, title in _PRETTY_TITLES:
        if needle in low:
            return title
    return task_name.replace("_", " ").title()


def resolve_task_name(name: str, task_names: Sequence[str], task_specs: dict[str, Any]) -> str:
    """Resolve a canonical task name or short alias into a canonical TASK_NAMES entry."""
    key = name.strip()
    if key in task_names:
        return key

    key_low = key.lower()
    for canonical in task_names:
        if canonical.lower() == key_low:
            return canonical

    # Check aliases / short names declared in TASK_SPECS (dict or dataclass)
    for canonical in task_names:
        spec = task_specs.get(canonical)
        if spec is None:
            continue
        candidates: list[str] = []
        if isinstance(spec, dict):
            for field in ("alias", "short_name", "slug"):
                if isinstance(spec.get(field), str):
                    candidates.append(spec[field].lower())
            aliases = spec.get("aliases")
            if isinstance(aliases, (list, tuple, set)):
                candidates.extend(str(a).lower() for a in aliases)
        else:
            for field in ("alias", "short_name", "slug"):
                val = getattr(spec, field, None)
                if isinstance(val, str):
                    candidates.append(val.lower())
            aliases = getattr(spec, "aliases", None)
            if isinstance(aliases, (list, tuple, set)):
                candidates.extend(str(a).lower() for a in aliases)
        if key_low in candidates:
            return canonical

    # Built-in alias table
    if key_low in _ALIAS_KEYWORDS:
        needles = _ALIAS_KEYWORDS[key_low]
        for canonical in task_names:
            c_low = canonical.lower()
            if any(n in c_low for n in needles):
                return canonical

    # Unambiguous substring match
    matches = [c for c in task_names if key_low in c.lower()]
    if len(matches) == 1:
        return matches[0]

    valid_hint = ", ".join([*task_names, "bottles", "lego_sorting", "dishrack", "mug_flip", "sweep"])
    raise ValueError(f"Unknown task {name!r}. Valid tasks / aliases: {valid_hint}")


# ---------------------------------------------------------------------------
# Policy & task introspection helpers
# ---------------------------------------------------------------------------


def _get_base_env(env: Any) -> Any:
    return getattr(env, "unwrapped", env)


def _safe_evaluate_task(env: Any) -> dict[str, Any]:
    base = _get_base_env(env)
    if hasattr(base, "evaluate_task"):
        res = base.evaluate_task()
        if isinstance(res, dict):
            return res
    if hasattr(base, "evaluate_bottles_in_bin"):
        be = base.evaluate_bottles_in_bin()
        n_in = int(be.get("num_in_bin", 0))
        tot = max(int(be.get("total_bottles", 4)), 1)
        return {
            "success": bool(be.get("all_in_bin", False)),
            "progress": float(n_in) / float(tot),
            "num_in_bin": n_in,
            "total_bottles": tot,
        }
    return {"success": False, "progress": 0.0}


def _policy_action(
    policy: str,
    step_idx: int,
    init_arm_state: np.ndarray,
    action_space: Any,
    rng: np.random.Generator,
    control_hz: float,
) -> np.ndarray:
    low = np.asarray(action_space.low, dtype=np.float64)
    high = np.asarray(action_space.high, dtype=np.float64)

    if policy == "hold":
        act = init_arm_state.copy()
    elif policy == "sine":
        t = float(step_idx) / max(control_hz, 1.0)
        act = init_arm_state.copy()
        # Smooth, collision-safe bimanual wave motion around home pose
        if act.shape[0] >= 14:
            act[0] += 0.18 * math.sin(1.2 * t)
            act[1] += 0.12 * math.sin(1.2 * t + 0.6)
            act[2] += 0.10 * math.sin(1.8 * t)
            act[3] += 0.14 * math.sin(1.5 * t)
            act[6] = 0.5 + 0.45 * math.sin(2.0 * t)
            act[7] -= 0.18 * math.sin(1.2 * t)
            act[8] += 0.12 * math.sin(1.2 * t + 0.6)
            act[9] += 0.10 * math.sin(1.8 * t)
            act[10] += 0.14 * math.sin(1.5 * t)
            act[13] = 0.5 + 0.45 * math.cos(2.0 * t)
        else:
            act += 0.12 * math.sin(1.5 * t)
    elif policy == "random":
        act = rng.uniform(low, high)
    else:
        raise ValueError(f"Unknown policy: {policy!r}")

    return np.clip(act, low, high).astype(action_space.dtype, copy=False)


def _count_active_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> int:
    return int(data.ncon)


def _format_eval_details(eval_res: dict[str, Any]) -> str:
    """Extract a concise human-readable metric summary from evaluate_task()."""
    parts: list[str] = []
    # Common structured count keys across the 5 tasks
    pair_keys = (
        ("num_in_bin", "total_bottles", "in_bin"),
        ("num_sorted", "total_blocks", "sorted"),
        ("num_sorted", "total_legos", "sorted"),
        ("num_correct", "total_legos", "sorted"),
        ("num_in_rack", "total_plates", "racked"),
        ("num_loaded", "total_plates", "racked"),
        ("num_upright", "total_mugs", "upright"),
        ("num_swept", "total_scraps", "swept"),
        ("num_in_bin", "total_scraps", "swept"),
        ("num_in_bin", "total_trash", "swept"),
        ("num_collected", "total_trash", "swept"),
    )
    for k_num, k_tot, label in pair_keys:
        if k_num in eval_res and k_tot in eval_res:
            parts.append(f"{label}={int(eval_res[k_num])}/{int(eval_res[k_tot])}")
            break
    else:
        # Fallback: inspect any compact int/float metric besides progress/success
        for k, v in eval_res.items():
            if k in ("success", "progress"):
                continue
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                parts.append(f"{k}={int(v)}")
                if len(parts) >= 2:
                    break
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# MuJoCo scene geometry extraction (for pure-Matplotlib snapshot rendering)
# ---------------------------------------------------------------------------


def _collect_subtree_ids(model: mujoco.MjModel, root_names: Sequence[str]) -> set[int]:
    roots: set[int] = set()
    for name in root_names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            roots.add(int(bid))
    members: set[int] = set(roots)
    for bid in range(model.nbody):
        cur = bid
        while cur > 0:
            if cur in roots:
                members.add(bid)
                break
            cur = int(model.body_parentid[cur])
    return members


def _get_arm_chain_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    chain_names: Sequence[str],
    grasp_site_name: str,
    finger_names: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray | None, list[np.ndarray]]:
    pts: list[np.ndarray] = []
    for name in chain_names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            pts.append(data.xpos[bid].copy())

    tcp: np.ndarray | None = None
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, grasp_site_name)
    if sid >= 0:
        tcp = data.site_xpos[sid].copy()
        pts.append(tcp.copy())

    fingers: list[np.ndarray] = []
    for fname in finger_names:
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fname)
        if fid >= 0:
            fingers.append(data.xpos[fid].copy())

    arr = np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
    return arr, tcp, fingers


def _is_container_name(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in ("bin", "tray", "rack", "garbage", "can", "container", "basket"))


def _is_orientable_name(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in ("bottle", "mug", "plate", "brush", "dustpan"))


def _short_body_label(name: str) -> str:
    low = name.lower()
    if low.startswith("bottle_"):
        return f"B{low.split('_')[-1]}"
    if low.startswith("red_lego_") and "bin" not in low:
        return f"R{low.split('_')[-1]}"
    if low.startswith("yellow_lego_") and "bin" not in low:
        return f"Y{low.split('_')[-1]}"
    if low.startswith("blue_lego_") and "bin" not in low:
        return f"B{low.split('_')[-1]}"
    if "red" in low and "bin" in low:
        return "Red Bin"
    if "yellow" in low and "bin" in low:
        return "Yel Bin"
    if "blue" in low and "bin" in low:
        return "Blu Bin"
    if low.startswith("plate_"):
        return f"P{low.split('_')[-1]}"
    if low.startswith("mug_"):
        return f"M{low.split('_')[-1]}"
    if low.startswith("trash_") or low.startswith("paper_"):
        return f"t{low.split('_')[-1]}"
    if "bin_container" in low or "garbage" in low:
        return "Bin"
    if "dish" in low or "rack" in low:
        return "Rack"
    if "tray" in low:
        return "Tray"
    if "brush" in low:
        return "Brush"
    if "dustpan" in low:
        return "Pan"
    return name[:10]


def _pick_body_color(name: str, model: mujoco.MjModel, geom_ids: Sequence[int]) -> tuple[str, str]:
    """Return (facecolor, edgecolor) for a task body based on name + MuJoCo RGBA."""
    low = name.lower()
    if "red" in low and ("lego" in low or "bin" in low):
        return ("#EF4444", "#991B1B")
    if "yellow" in low and ("lego" in low or "bin" in low):
        return ("#FACC15", "#A16207")
    if "blue" in low and ("lego" in low or "bin" in low):
        return ("#3B82F6", "#1D4ED8")
    if "bottle" in low:
        return ("#0EA5E9", "#0369A1")
    if "plate" in low:
        return ("#6366F1", "#312E81")
    if "rack" in low or "dish" in low:
        return ("#14B8A6", "#0F766E")
    if "mug" in low:
        return ("#F97316", "#9A3412")
    if "tray" in low:
        return ("#A8A29E", "#57534E")
    if "brush" in low:
        return ("#10B981", "#065F46")
    if "dustpan" in low:
        return ("#8B5CF6", "#5B21B6")
    if "trash" in low or "paper" in low:
        return ("#CBD5E1", "#334155")
    if "bin" in low or "garbage" in low or "container" in low:
        return ("#94A3B8", "#334155")

    # Fallback: use first vivid geom_rgba if present
    for gid in geom_ids:
        rgba = model.geom_rgba[gid]
        if rgba[3] > 0.15 and not (abs(rgba[0] - 0.5) < 0.05 and abs(rgba[1] - 0.5) < 0.05):
            r, g, b = (int(np.clip(c, 0.0, 1.0) * 255) for c in rgba[:3])
            hex_c = f"#{r:02x}{g:02x}{b:02x}"
            return (hex_c, "#1E293B")
    return ("#64748B", "#1E293B")


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull for clean polygon footprints."""
    pts = np.unique(np.round(points, decimals=6), axis=0)
    if len(pts) <= 2:
        return pts

    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64)


def _geom_world_aabb_corners(
    model: mujoco.MjModel, data: mujoco.MjData, gid: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (corners_8x3, half_extents_local) in world coordinates for a MuJoCo geom."""
    gtype = int(model.geom_type[gid])
    gpos = data.geom_xpos[gid]
    gmat = data.geom_xmat[gid].reshape(3, 3)
    size = model.geom_size[gid]

    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
        lo = np.array([-hx, -hy, -hz], dtype=np.float64)
        hi = np.array([hx, hy, hz], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r, hh = float(size[0]), float(size[1])
        lo = np.array([-r, -r, -hh], dtype=np.float64)
        hi = np.array([r, r, hh], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r, hh = float(size[0]), float(size[1]) + float(size[0])
        lo = np.array([-r, -r, -hh], dtype=np.float64)
        hi = np.array([r, r, hh], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(size[0])
        lo = np.array([-r, -r, -r], dtype=np.float64)
        hi = np.array([r, r, r], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if 0 <= mid < model.nmesh and int(model.mesh_vertnum[mid]) > 0:
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            verts = model.mesh_vert[vadr : vadr + vnum]
            lo = verts.min(axis=0).astype(np.float64)
            hi = verts.max(axis=0).astype(np.float64)
        else:
            r = max(float(model.geom_rbound[gid]), 0.015)
            lo = np.array([-r, -r, -r], dtype=np.float64)
            hi = np.array([r, r, r], dtype=np.float64)
    else:
        r = max(float(model.geom_rbound[gid]), 0.015)
        lo = np.array([-r, -r, -r], dtype=np.float64)
        hi = np.array([r, r, r], dtype=np.float64)

    xs = (lo[0], hi[0])
    ys = (lo[1], hi[1])
    zs = (lo[2], hi[2])
    local_corners = np.array(
        [[x, y, z] for x in xs for y in ys for z in zs],
        dtype=np.float64,
    )
    world_corners = (local_corners @ gmat.T) + gpos[None, :]
    return world_corners, 0.5 * (hi - lo)


def _extract_task_bodies(
    model: mujoco.MjModel, data: mujoco.MjData
) -> list[dict[str, Any]]:
    """Extract all non-robot, non-tabletop task bodies & their world geometry."""
    arm_ids = _collect_subtree_ids(model, ["left_arm", "right_arm"])
    ignore_ids = _collect_subtree_ids(
        model,
        [
            "gate_collision",
            "top_bar_center",
            "top_camera_d405",
            "top_camera_frame",
            "overhead_camera",
            "left_side_camera",
            "right_side_camera",
            "play_table",
        ],
    )

    free_body_ids: set[int] = {
        int(model.jnt_bodyid[j])
        for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
    }

    # Map body_id -> direct geoms
    body_geoms: dict[int, list[int]] = {}
    for g in range(model.ngeom):
        bid = int(model.geom_bodyid[g])
        if bid <= 0:
            continue
        body_geoms.setdefault(bid, []).append(g)

    # Identify top-level task bodies (skipping world=0, arms, infrastructure, cameras)
    items: list[dict[str, Any]] = []
    for bid in range(1, model.nbody):
        if bid in arm_ids or bid in ignore_ids:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
        low = name.lower()
        if any(skip in low for skip in ("camera", "gate", "play_table", "wall", "floor", "cage")):
            continue

        # Collect geoms on this body and any unnamed/sub-part child bodies if parent is world
        parent_id = int(model.body_parentid[bid])
        if parent_id != 0 and parent_id not in ignore_ids:
            # Child of another task body: handled under its root task body
            continue

        subtree = _collect_subtree_ids(model, [name])
        gids: list[int] = []
        for sbid in subtree:
            gids.extend(body_geoms.get(sbid, []))
        if not gids:
            continue

        # Prefer visual geoms (group 2 or alpha > 0) if present, else all geoms
        visible_gids = [g for g in gids if float(model.geom_rgba[g, 3]) > 0.02]
        use_gids = visible_gids if visible_gids else gids

        all_corners: list[np.ndarray] = []
        geom_shapes: list[dict[str, Any]] = []
        for g in use_gids:
            corners, half_ext = _geom_world_aabb_corners(model, data, g)
            all_corners.append(corners)
            geom_shapes.append(
                {
                    "gid": g,
                    "type": int(model.geom_type[g]),
                    "pos": data.geom_xpos[g].copy(),
                    "mat": data.geom_xmat[g].reshape(3, 3).copy(),
                    "size": model.geom_size[g].copy(),
                    "corners": corners,
                    "half_ext": half_ext,
                }
            )

        stacked = np.vstack(all_corners)
        world_min = stacked.min(axis=0)
        world_max = stacked.max(axis=0)
        center = 0.5 * (world_min + world_max)
        com = data.xipos[bid].copy()
        if np.linalg.norm(com) < 1e-6:
            com = center.copy()

        # Skip far-away background fixtures outside table/robot vicinity
        if not (0.05 <= center[0] <= 1.25 and -0.95 <= center[1] <= 0.95 and 0.50 <= center[2] <= 1.50):
            continue

        is_free = bool(subtree & free_body_ids)
        is_container = (not is_free) or _is_container_name(name)
        facecolor, edgecolor = _pick_body_color(name, model, use_gids)

        # Orientation vector in world frame (local +Z for bottles/mugs/plates, +X for brush/dustpan)
        xmat = data.xmat[bid].reshape(3, 3).copy()
        if "brush" in low or "dustpan" in low:
            # Longest local axis of body AABB
            spans = world_max - world_min
            axis_vec = xmat[:, 0] if np.linalg.norm(xmat[:2, 0]) > 0.25 else xmat[:, 1]
            if spans[0] < 1e-4 and spans[1] < 1e-4:
                axis_vec = xmat[:, 2]
        else:
            axis_vec = xmat[:, 2].copy()

        items.append(
            {
                "body_id": bid,
                "name": name,
                "label": _short_body_label(name),
                "is_free": is_free,
                "is_container": is_container,
                "is_orientable": _is_orientable_name(name),
                "pos": data.xpos[bid].copy(),
                "com": com,
                "center": center,
                "world_min": world_min,
                "world_max": world_max,
                "hull_xy": _convex_hull_2d(stacked[:, :2]),
                "xmat": xmat,
                "axis_vec": axis_vec,
                "facecolor": facecolor,
                "edgecolor": edgecolor,
                "geoms": geom_shapes,
            }
        )

    # Sort so containers draw first (underneath), then free objects on top
    items.sort(key=lambda d: (0 if d["is_container"] else 1, d["name"]))
    return items


# ---------------------------------------------------------------------------
# Matplotlib Snapshot Rendering (Zero-OpenGL, Publication-Grade)
# ---------------------------------------------------------------------------


def _ensure_agg_backend() -> None:
    if "matplotlib.pyplot" not in sys.modules:
        import matplotlib

        matplotlib.use("Agg")


def _draw_xy_panel(
    ax: Any,
    env: Any,
    task_name: str,
    eval_res: dict[str, Any],
    compact: bool = False,
) -> None:
    """Render Top-Down XY tabletop map onto Matplotlib axes `ax`."""
    from matplotlib import patheffects
    from matplotlib.patches import Circle, Polygon, Rectangle

    base = _get_base_env(env)
    model: mujoco.MjModel = base.model
    data: mujoco.MjData = base.data

    ax.set_facecolor("#F8FAFC")

    # Robot base mounting strip (behind tabletop x=0.30)
    mount_rect = Rectangle(
        (0.18, -0.45),
        0.12,
        0.90,
        facecolor="#E2E8F0",
        edgecolor="#94A3B8",
        linewidth=1.0,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(mount_rect)

    # Exact tabletop bounds: x in [0.30, 0.90], y in [-0.65, 0.65]
    table_rect = Rectangle(
        (TABLE_X_MIN, TABLE_Y_MIN),
        TABLE_X_MAX - TABLE_X_MIN,
        TABLE_Y_MAX - TABLE_Y_MIN,
        facecolor="#F4EDE2",
        edgecolor="#8B7355",
        linewidth=1.8 if not compact else 1.3,
        zorder=2,
    )
    ax.add_patch(table_rect)

    # Subtle tabletop center crosshair
    ax.plot(
        [TABLE_X_MIN, TABLE_X_MAX],
        [0.0, 0.0],
        color="#D6C7B2",
        linestyle=":",
        linewidth=0.9,
        zorder=2,
    )
    ax.plot(
        [0.60, 0.60],
        [TABLE_Y_MIN, TABLE_Y_MAX],
        color="#D6C7B2",
        linestyle=":",
        linewidth=0.9,
        zorder=2,
    )

    # Extract and draw task containers & objects
    items = _extract_task_bodies(model, data)
    text_halo = [patheffects.withStroke(linewidth=2.4, foreground="white", alpha=0.88)]

    for item in items:
        fc = item["facecolor"]
        ec = item["edgecolor"]
        hull = item["hull_xy"]
        cx, cy = float(item["center"][0]), float(item["center"][1])

        if item["is_container"]:
            # Draw container outer footprint cleanly (circle if bin cylinder, else hull/geoms)
            low_name = item["name"].lower()
            is_round_bin = ("bin_container" in low_name or "garbage" in low_name) and len(hull) >= 3
            if is_round_bin:
                rx = 0.5 * float(item["world_max"][0] - item["world_min"][0])
                ry = 0.5 * float(item["world_max"][1] - item["world_min"][1])
                rad = max(0.5 * (rx + ry), 0.04)
                patch = Circle(
                    (cx, cy),
                    radius=rad,
                    facecolor=fc,
                    edgecolor=ec,
                    alpha=0.28,
                    linewidth=2.0 if not compact else 1.5,
                    linestyle="--",
                    zorder=4,
                )
                ax.add_patch(patch)
                ring = Circle(
                    (cx, cy),
                    radius=rad,
                    facecolor="none",
                    edgecolor=ec,
                    linewidth=2.0 if not compact else 1.5,
                    linestyle="--",
                    zorder=4,
                )
                ax.add_patch(ring)
            elif len(hull) >= 3:
                poly = Polygon(
                    hull,
                    closed=True,
                    facecolor=fc,
                    edgecolor=ec,
                    alpha=0.24,
                    linewidth=1.8 if not compact else 1.3,
                    linestyle="--",
                    zorder=4,
                )
                ax.add_patch(poly)
                # For multi-geom fixtures like dish racks, draw individual internal slats/bars lightly
                if "rack" in low_name or "dish" in low_name:
                    for gs in item["geoms"]:
                        gh = _convex_hull_2d(gs["corners"][:, :2])
                        if len(gh) >= 3:
                            ax.add_patch(
                                Polygon(
                                    gh,
                                    closed=True,
                                    facecolor=fc,
                                    edgecolor=ec,
                                    alpha=0.42,
                                    linewidth=0.7,
                                    zorder=4,
                                )
                            )

            # Container label at outer edge so it doesn't hide interior objects
            lbl_y = float(item["world_max"][1]) + (0.025 if not compact else 0.02)
            lbl_y = min(lbl_y, TABLE_Y_MAX - 0.02)
            ax.text(
                cx,
                lbl_y,
                item["label"],
                fontsize=8.0 if not compact else 6.6,
                fontweight="bold",
                color=ec,
                ha="center",
                va="bottom",
                path_effects=text_halo,
                zorder=9,
            )
        else:
            # Free-joint task object
            span_x = float(item["world_max"][0] - item["world_min"][0])
            span_y = float(item["world_max"][1] - item["world_min"][1])
            low_name = item["name"].lower()

            if ("mug" in low_name or "trash" in low_name or "paper" in low_name) and span_x < 0.14:
                rad = max(0.5 * max(span_x, span_y), 0.016)
                ax.add_patch(
                    Circle(
                        (cx, cy),
                        radius=rad,
                        facecolor=fc,
                        edgecolor=ec,
                        alpha=0.88,
                        linewidth=1.4 if not compact else 1.0,
                        zorder=6,
                    )
                )
            elif len(hull) >= 3 and max(span_x, span_y) >= 0.015:
                ax.add_patch(
                    Polygon(
                        hull,
                        closed=True,
                        facecolor=fc,
                        edgecolor=ec,
                        alpha=0.88,
                        linewidth=1.3 if not compact else 1.0,
                        zorder=6,
                    )
                )
            else:
                ax.scatter(
                    [cx],
                    [cy],
                    s=55 if not compact else 32,
                    color=fc,
                    edgecolors=ec,
                    linewidths=1.2,
                    zorder=6,
                )

            # Orientation arrow for orientable objects (bottles, mugs, plates, brush, dustpan)
            if item["is_orientable"]:
                avec = item["axis_vec"]
                xy_norm = math.hypot(float(avec[0]), float(avec[1]))
                arrow_len = 0.065 if not compact else 0.052
                if xy_norm > 0.20:
                    dx = (float(avec[0]) / xy_norm) * arrow_len
                    dy = (float(avec[1]) / xy_norm) * arrow_len
                    ax.annotate(
                        "",
                        xy=(cx + dx, cy + dy),
                        xytext=(cx, cy),
                        arrowprops={
                            "arrowstyle": "-|>",
                            "color": "#0F172A",
                            "lw": 1.4 if not compact else 1.0,
                            "mutation_scale": 10 if not compact else 7,
                        },
                        zorder=8,
                    )
                elif "mug" in low_name:
                    # Mug is vertical: show up (↑) vs inverted (↓) indicator clearly
                    marker_txt = "↑" if float(avec[2]) > 0.0 else "↓"
                    ax.text(
                        cx,
                        cy,
                        marker_txt,
                        fontsize=9.5 if not compact else 7.5,
                        fontweight="bold",
                        color="white",
                        ha="center",
                        va="center",
                        zorder=9,
                    )

            # Object label
            lbl_offset_y = max(0.5 * span_y, 0.018) + (0.016 if not compact else 0.012)
            ax.text(
                cx,
                cy - lbl_offset_y,
                item["label"],
                fontsize=7.3 if not compact else 5.8,
                fontweight="bold",
                color="#0F172A",
                ha="center",
                va="top",
                path_effects=text_halo,
                zorder=9,
            )

    # Draw Left & Right YAM dual-arm kinematic chains from live data.xpos
    arm_specs = (
        ("Left Arm", LEFT_ARM_CHAIN, "left_grasp_site", ("left_lf_down", "left_rf_down"), "#1D4ED8"),
        ("Right Arm", RIGHT_ARM_CHAIN, "right_grasp_site", ("right_lf_down", "right_rf_down"), "#DC2626"),
    )
    for arm_label, chain_names, site_name, finger_names, color in arm_specs:
        pts, tcp, fingers = _get_arm_chain_points(model, data, chain_names, site_name, finger_names)
        if len(pts) >= 2:
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color=color,
                linewidth=3.0 if not compact else 2.1,
                solid_capstyle="round",
                zorder=10,
                label=arm_label,
            )
            ax.scatter(
                pts[:-1, 0],
                pts[:-1, 1],
                s=36 if not compact else 18,
                facecolor="white",
                edgecolor=color,
                linewidths=1.6 if not compact else 1.1,
                zorder=11,
            )
            # Base marker
            ax.scatter(
                [pts[0, 0]],
                [pts[0, 1]],
                s=65 if not compact else 35,
                marker="s",
                facecolor=color,
                edgecolor="white",
                linewidths=1.0,
                zorder=12,
            )
        if tcp is not None:
            for fpos in fingers:
                ax.plot(
                    [tcp[0], fpos[0]],
                    [tcp[1], fpos[1]],
                    color=color,
                    linewidth=1.5 if not compact else 1.1,
                    alpha=0.85,
                    zorder=11,
                )
            ax.scatter(
                [tcp[0]],
                [tcp[1]],
                s=95 if not compact else 55,
                marker="*",
                facecolor=color,
                edgecolor="white",
                linewidths=0.8,
                zorder=13,
            )

    # Task predicate status badge
    cfg = getattr(base, "config", None)
    hz = float(getattr(cfg, "control_hz", 30.0)) if cfg is not None else 30.0
    is_dr = bool(getattr(cfg, "randomize", False)) if cfg is not None else False
    arm_kp = getattr(cfg, "arm_kp", None) if cfg is not None else None
    is_cal = arm_kp is not None and abs(float(arm_kp[0]) - 44.384) < 1.0
    cal_str = f"calibrated θ* {hz:.1f} Hz" if is_cal else f"uncalibrated {hz:.1f} Hz"
    dr_str = "DR: ON" if is_dr else "DR: OFF"

    prog = float(eval_res.get("progress", 0.0))
    succ = bool(eval_res.get("success", False))
    extra = _format_eval_details(eval_res)
    if extra:
        line1 = f"prog={prog:.2f} | succ={succ} | {extra}"
    else:
        line1 = f"prog={prog:.2f} | success={succ}"
    badge_text = f"{line1}\n{cal_str} | {dr_str}"

    badge_edge = "#16A34A" if succ else "#475569"
    badge_bg = "#DCFCE7" if succ else "#FFFFFF"
    ax.text(
        0.025,
        0.985,
        badge_text,
        transform=ax.transAxes,
        fontsize=6.9 if not compact else 5.7,
        fontfamily="monospace",
        color="#0F172A",
        va="top",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": badge_bg,
            "edgecolor": badge_edge,
            "linewidth": 1.1,
            "alpha": 0.92,
        },
        zorder=20,
    )

    ax.set_xlim(0.12, 0.96)
    ax.set_ylim(-0.70, 0.72)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.7)
    ax.set_xlabel("X (m) [forward]", fontsize=9.0 if not compact else 7.5)
    ax.set_ylabel("Y (m) [left + / right −]", fontsize=9.0 if not compact else 7.5)
    ax.tick_params(labelsize=8.0 if not compact else 6.8)
    if not compact:
        ax.set_title("Top-Down XY Tabletop Map", fontsize=11.0, fontweight="bold", pad=8)
        ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    else:
        ax.set_title(pretty_task_title(task_name), fontsize=10.0, fontweight="bold", pad=6)


def _draw_3d_box_wireframe(
    ax: Any, world_min: np.ndarray, world_max: np.ndarray, color: str, alpha: float = 0.65, lw: float = 1.0
) -> None:
    x0, y0, z0 = world_min
    x1, y1, z1 = world_max
    edges = [
        ((x0, y0, z0), (x1, y0, z0)),
        ((x1, y0, z0), (x1, y1, z0)),
        ((x1, y1, z0), (x0, y1, z0)),
        ((x0, y1, z0), (x0, y0, z0)),
        ((x0, y0, z1), (x1, y0, z1)),
        ((x1, y0, z1), (x1, y1, z1)),
        ((x1, y1, z1), (x0, y1, z1)),
        ((x0, y1, z1), (x0, y0, z1)),
        ((x0, y0, z0), (x0, y0, z1)),
        ((x1, y0, z0), (x1, y0, z1)),
        ((x1, y1, z0), (x1, y1, z1)),
        ((x0, y1, z0), (x0, y1, z1)),
    ]
    for p0, p1 in edges:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=color, alpha=alpha, linewidth=lw)


def _draw_3d_panel(
    ax: Any,
    env: Any,
    compact: bool = False,
) -> None:
    """Render 3D isometric dual-arm + tabletop + object pose view onto 3D Matplotlib axes."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    base = _get_base_env(env)
    model: mujoco.MjModel = base.model
    data: mujoco.MjData = base.data

    ax.set_facecolor("#F8FAFC")

    # Tabletop 3D plane at z = TABLE_Z
    table_quad = [
        [
            (TABLE_X_MIN, TABLE_Y_MIN, TABLE_Z),
            (TABLE_X_MAX, TABLE_Y_MIN, TABLE_Z),
            (TABLE_X_MAX, TABLE_Y_MAX, TABLE_Z),
            (TABLE_X_MIN, TABLE_Y_MAX, TABLE_Z),
        ]
    ]
    ax.add_collection3d(
        Poly3DCollection(
            table_quad,
            facecolor="#F4EDE2",
            edgecolor="#8B7355",
            linewidths=1.2,
            alpha=0.55,
        )
    )

    # Robot mount bar at z = TABLE_Z
    mount_quad = [
        [
            (0.18, -0.45, TABLE_Z),
            (TABLE_X_MIN, -0.45, TABLE_Z),
            (TABLE_X_MIN, 0.45, TABLE_Z),
            (0.18, 0.45, TABLE_Z),
        ]
    ]
    ax.add_collection3d(
        Poly3DCollection(
            mount_quad,
            facecolor="#CBD5E1",
            edgecolor="#64748B",
            linewidths=0.8,
            alpha=0.40,
        )
    )

    # Draw task containers (wireframes) & free objects (3D markers + height stems + orientations)
    items = _extract_task_bodies(model, data)
    for item in items:
        fc = item["facecolor"]
        ec = item["edgecolor"]
        com = item["com"]
        if item["is_container"]:
            _draw_3d_box_wireframe(
                ax,
                item["world_min"],
                item["world_max"],
                color=ec,
                alpha=0.72,
                lw=1.3 if not compact else 0.9,
            )
            # Translucent base polygon at bottom of container
            x0, y0, z0 = item["world_min"]
            x1, y1, _ = item["world_max"]
            base_quad = [[(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]]
            ax.add_collection3d(
                Poly3DCollection(base_quad, facecolor=fc, edgecolor="none", alpha=0.22)
            )
        else:
            # Drop stem to table surface so object height is immediately clear
            ax.plot(
                [com[0], com[0]],
                [com[1], com[1]],
                [TABLE_Z, com[2]],
                color="#94A3B8",
                linestyle=":",
                linewidth=0.9,
            )
            span = float(np.linalg.norm(item["world_max"] - item["world_min"]))
            msize = float(np.clip(span * 550.0, 28.0, 120.0)) if not compact else float(np.clip(span * 320.0, 18.0, 68.0))
            ax.scatter(
                [com[0]],
                [com[1]],
                [com[2]],
                s=msize,
                color=fc,
                edgecolors=ec,
                linewidths=1.0,
                depthshade=True,
            )
            if item["is_orientable"]:
                avec = item["axis_vec"]
                norm = float(np.linalg.norm(avec))
                if norm > 1e-6:
                    u = (avec / norm) * (0.075 if not compact else 0.06)
                    ax.quiver(
                        com[0],
                        com[1],
                        com[2],
                        u[0],
                        u[1],
                        u[2],
                        color="#0F172A",
                        linewidth=1.3 if not compact else 0.9,
                        arrow_length_ratio=0.35,
                    )

    # Draw 3D Left & Right YAM dual-arm chains
    arm_specs = (
        (LEFT_ARM_CHAIN, "left_grasp_site", ("left_lf_down", "left_rf_down"), "#1D4ED8"),
        (RIGHT_ARM_CHAIN, "right_grasp_site", ("right_lf_down", "right_rf_down"), "#DC2626"),
    )
    for chain_names, site_name, finger_names, color in arm_specs:
        pts, tcp, fingers = _get_arm_chain_points(model, data, chain_names, site_name, finger_names)
        if len(pts) >= 2:
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                color=color,
                linewidth=3.0 if not compact else 2.0,
            )
            ax.scatter(
                pts[:-1, 0],
                pts[:-1, 1],
                pts[:-1, 2],
                s=28 if not compact else 14,
                facecolor="white",
                edgecolor=color,
                linewidths=1.3,
            )
        if tcp is not None:
            # Drop line from TCP to table surface
            ax.plot(
                [tcp[0], tcp[0]],
                [tcp[1], tcp[1]],
                [TABLE_Z, tcp[2]],
                color=color,
                linestyle="--",
                linewidth=0.9,
                alpha=0.55,
            )
            for fpos in fingers:
                ax.plot(
                    [tcp[0], fpos[0]],
                    [tcp[1], fpos[1]],
                    [tcp[2], fpos[2]],
                    color=color,
                    linewidth=1.4 if not compact else 1.0,
                )
            ax.scatter(
                [tcp[0]],
                [tcp[1]],
                [tcp[2]],
                s=80 if not compact else 42,
                marker="*",
                facecolor=color,
                edgecolor="white",
                linewidths=0.7,
            )

    ax.set_xlim(0.12, 0.95)
    ax.set_ylim(-0.68, 0.68)
    ax.set_zlim(0.72, 1.32)
    try:
        ax.set_box_aspect((0.83, 1.36, 0.60))
    except Exception:
        pass
    ax.view_init(elev=27, azim=-132)
    ax.set_xlabel("X (m)", fontsize=8.5 if not compact else 7.0, labelpad=3)
    ax.set_ylabel("Y (m)", fontsize=8.5 if not compact else 7.0, labelpad=4)
    ax.set_zlabel("Z (m)", fontsize=8.5 if not compact else 7.0, labelpad=3)
    ax.tick_params(labelsize=7.5 if not compact else 6.2)
    if not compact:
        ax.set_title("3D Isometric Dual-Arm & Tabletop View", fontsize=11.0, fontweight="bold", pad=8)


def render_task_snapshot(
    env: Any,
    task_name: str,
    out_path: Path,
    dpi: int = 180,
) -> Path:
    """Render a 2-panel (Top-Down XY + 3D Isometric) headless-safe PNG for a single task."""
    _ensure_agg_backend()
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_res = _safe_evaluate_task(env)

    fig = plt.figure(figsize=(14.5, 6.4), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.14)
    ax_xy = fig.add_subplot(gs[0, 0])
    ax_3d = fig.add_subplot(gs[0, 1], projection="3d")

    _draw_xy_panel(ax_xy, env, task_name, eval_res, compact=False)
    _draw_3d_panel(ax_3d, env, compact=False)

    fig.suptitle(
        f"ABC-130K Bimanual YAM — {pretty_task_title(task_name)} ({task_name})",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.09, top=0.89)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def render_all5_overview(
    out_path: Path,
    randomize: bool = False,
    seed: int = 0,
    calibrated: bool = True,
    auto_download_assets: bool = True,
    dpi: int = 180,
) -> Path:
    """Render a 2x5 publication-grade gallery (XY Top-Down + 3D Isometric) for all 5 tasks.

    Importable helper used directly by `scripts/verify_all_envs.py`.
    """
    _ensure_agg_backend()
    import matplotlib.pyplot as plt

    task_names, _, make_env = _load_registry()
    n_tasks = len(task_names)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(4.6 * n_tasks, 9.6), facecolor="white")
    gs = fig.add_gridspec(2, n_tasks, height_ratios=[1.08, 1.0], wspace=0.18, hspace=0.16)

    for col, task_name in enumerate(task_names):
        env = make_env(
            task_name,
            randomize=randomize,
            reward_mode="dense",
            calibrated=calibrated,
            auto_download_assets=auto_download_assets,
        )
        try:
            env.reset(seed=seed)
            eval_res = _safe_evaluate_task(env)
            ax_xy = fig.add_subplot(gs[0, col])
            ax_3d = fig.add_subplot(gs[1, col], projection="3d")
            _draw_xy_panel(ax_xy, env, task_name, eval_res, compact=True)
            _draw_3d_panel(ax_3d, env, compact=True)
            if col > 0:
                ax_xy.set_ylabel("")
        finally:
            env.close()

    dr_tag = f"DR ON (seed={seed})" if randomize else f"Nominal (seed={seed})"
    cal_tag = "Calibrated θ* (30.0 Hz)" if calibrated else "Uncalibrated"
    fig.suptitle(
        f"ABC-130K 5-Task Bimanual YAM Suite — Top-Down XY Maps (Row 1) & 3D Isometric Views (Row 2)  |  {cal_tag} · {dr_tag}",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.04, top=0.925)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Offscreen MuJoCo RGB Camera Mosaic (with graceful OpenGL fallback)
# ---------------------------------------------------------------------------


def _select_cameras(model: mujoco.MjModel, preferred: Sequence[str]) -> list[str]:
    avail = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        for i in range(model.ncam)
    ]
    avail_clean = [c for c in avail if c]
    selected = [c for c in preferred if c in avail_clean]
    for c in avail_clean:
        if len(selected) >= 4:
            break
        if c not in selected:
            selected.append(c)
    return selected[:4]


def _render_mosaic_frame(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    cameras: Sequence[str],
) -> np.ndarray:
    tiles: list[np.ndarray] = []
    for cam in cameras:
        renderer.update_scene(data, camera=cam)
        tiles.append(renderer.render().copy())

    if not tiles:
        renderer.update_scene(data)
        return renderer.render().copy()

    h, w, c = tiles[0].shape
    while len(tiles) < 4:
        tiles.append(np.zeros((h, w, c), dtype=np.uint8))

    top_row = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot_row = np.concatenate([tiles[2], tiles[3]], axis=1)
    return np.concatenate([top_row, bot_row], axis=0)


def _save_rgb_mosaic_png(
    mosaic: np.ndarray,
    cameras: Sequence[str],
    task_name: str,
    eval_res: dict[str, Any],
    step_idx: int,
    out_path: Path,
    dpi: int = 160,
) -> Path:
    _ensure_agg_backend()
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = mosaic.shape
    half_h, half_w = h // 2, w // 2

    fig, ax = plt.subplots(figsize=(10.5, 8.2), facecolor="#0F172A")
    ax.imshow(mosaic)
    ax.axis("off")

    cam_labels = list(cameras) + [""] * (4 - len(cameras))
    positions = [(12, 24), (half_w + 12, 24), (12, half_h + 24), (half_w + 12, half_h + 24)]
    for lbl, (px, py) in zip(cam_labels, positions):
        if lbl:
            ax.text(
                px,
                py,
                f"cam: {lbl}",
                color="white",
                fontsize=10.5,
                fontweight="bold",
                fontfamily="monospace",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#0F172A", "alpha": 0.72, "edgecolor": "#94A3B8"},
            )

    prog = float(eval_res.get("progress", 0.0))
    succ = bool(eval_res.get("success", False))
    extra = _format_eval_details(eval_res)
    extra_str = f" ({extra})" if extra else ""
    fig.suptitle(
        f"{pretty_task_title(task_name)}  |  step={step_idx}  |  progress={prog:.2f}{extra_str}  |  success={succ}",
        color="white",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="#0F172A")
    plt.close(fig)
    return out_path


def _save_video_frames(frames: list[np.ndarray], out_video: Path, fps: float) -> Path | None:
    """Save RGB frame list as MP4 (ffmpeg / imageio) or GIF fallback."""
    out_video.parent.mkdir(parents=True, exist_ok=True)

    # Try imageio first if installed
    try:
        import imageio.v2 as imageio  # type: ignore[import-not-found]

        imageio.mimsave(str(out_video), frames, fps=fps)
        return out_video
    except Exception:
        pass

    # Try matplotlib FFMpegWriter -> PillowWriter GIF fallback
    _ensure_agg_backend()
    import matplotlib.pyplot as plt
    from matplotlib import animation

    fig, ax = plt.subplots(figsize=(8.0, 6.0), facecolor="black")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    im = ax.imshow(frames[0])

    def _update(i: int) -> list[Any]:
        im.set_data(frames[i])
        return [im]

    ani = animation.FuncAnimation(fig, _update, frames=len(frames), interval=1000.0 / max(fps, 1.0), blit=True)
    try:
        if out_video.suffix.lower() == ".mp4":
            writer = animation.FFMpegWriter(fps=int(round(fps)))
            ani.save(str(out_video), writer=writer)
            plt.close(fig)
            return out_video
    except Exception:
        pass

    try:
        gif_path = out_video.with_suffix(".gif")
        writer = animation.PillowWriter(fps=min(int(round(fps)), 20))
        ani.save(str(gif_path), writer=writer)
        plt.close(fig)
        return gif_path
    except Exception:
        plt.close(fig)
        return None


def render_task_rgb(
    env: Any,
    task_name: str,
    out_path: Path,
    policy: str = "hold",
    steps: int = 1,
    seed: int = 0,
    width: int = 480,
    height: int = 360,
    fps: float = 30.0,
    dpi: int = 160,
) -> tuple[bool, Path | None, str]:
    """Render a 2x2 MuJoCo RGB camera mosaic (and optional MP4 rollout if steps > 1).

    Returns (success, saved_path, message). On OpenGL failure returns (False, None, reason).
    """
    base = _get_base_env(env)
    cameras = _select_cameras(base.model, ("top", "overhead", "left", "right"))
    renderer: mujoco.Renderer | None = None

    try:
        renderer = mujoco.Renderer(base.model, height=height, width=width)
        init_arm = base.get_arm_state().copy()
        rng = np.random.default_rng(seed)
        cfg = getattr(base, "config", None)
        ctrl_hz = float(getattr(cfg, "control_hz", 30.0)) if cfg is not None else 30.0

        frames: list[np.ndarray] = []
        n_steps = max(int(steps), 1)
        frames.append(_render_mosaic_frame(renderer, base.data, cameras))

        for s in range(1, n_steps):
            act = _policy_action(policy, s, init_arm, env.action_space, rng, ctrl_hz)
            env.step(act)
            frames.append(_render_mosaic_frame(renderer, base.data, cameras))

        eval_res = _safe_evaluate_task(env)
        png_path = out_path if out_path.suffix.lower() == ".png" else out_path.with_suffix(".png")
        _save_rgb_mosaic_png(frames[-1], cameras, task_name, eval_res, n_steps - 1, png_path, dpi=dpi)

        if n_steps > 1:
            vid_target = out_path if out_path.suffix.lower() in (".mp4", ".gif") else out_path.with_suffix(".mp4")
            saved_vid = _save_video_frames(frames, vid_target, fps=fps)
            if saved_vid is not None:
                return True, saved_vid, f"Saved RGB mosaic PNG ({png_path}) and rollout video ({saved_vid})"
            return True, png_path, f"Saved RGB mosaic PNG ({png_path}); video encoder unavailable"

        return True, png_path, f"Saved 2x2 RGB camera mosaic ({cameras}) -> {png_path}"
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass


def render_all5_rgb_overview(
    out_path: Path,
    randomize: bool = False,
    seed: int = 0,
    calibrated: bool = True,
    auto_download_assets: bool = True,
    width: int = 420,
    height: int = 315,
    dpi: int = 160,
) -> tuple[bool, Path | None, str]:
    """Render a 2x5 RGB overview (top + overhead cameras) for all 5 tasks; returns False if OpenGL fails."""
    _ensure_agg_backend()
    import matplotlib.pyplot as plt

    task_names, _, make_env = _load_registry()
    n_tasks = len(task_names)
    top_imgs: list[np.ndarray] = []
    ovh_imgs: list[np.ndarray] = []
    evals: list[dict[str, Any]] = []

    for task_name in task_names:
        env = make_env(
            task_name,
            randomize=randomize,
            reward_mode="dense",
            calibrated=calibrated,
            auto_download_assets=auto_download_assets,
        )
        renderer: mujoco.Renderer | None = None
        try:
            env.reset(seed=seed)
            base = _get_base_env(env)
            cams = _select_cameras(base.model, ("top", "overhead", "left", "right"))
            renderer = mujoco.Renderer(base.model, height=height, width=width)
            renderer.update_scene(base.data, camera=cams[0] if cams else -1)
            top_imgs.append(renderer.render().copy())
            cam2 = cams[1] if len(cams) > 1 else (cams[0] if cams else -1)
            renderer.update_scene(base.data, camera=cam2)
            ovh_imgs.append(renderer.render().copy())
            evals.append(_safe_evaluate_task(env))
        except Exception as exc:
            return False, None, f"{type(exc).__name__}: {exc}"
        finally:
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass
            env.close()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, n_tasks, figsize=(4.2 * n_tasks, 7.2), facecolor="#0F172A")
    for col, task_name in enumerate(task_names):
        axes[0, col].imshow(top_imgs[col])
        axes[0, col].axis("off")
        axes[0, col].set_title(
            f"{pretty_task_title(task_name)}\n(top cam | prog={evals[col].get('progress', 0.0):.2f})",
            color="white",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[1, col].imshow(ovh_imgs[col])
        axes[1, col].axis("off")
        axes[1, col].set_title("overhead cam", color="#CBD5E1", fontsize=8.5)

    fig.suptitle(
        f"ABC-130K 5-Task RGB Camera Overview  |  seed={seed} · DR={'ON' if randomize else 'OFF'}",
        color="white",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.89, wspace=0.04, hspace=0.14)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="#0F172A")
    plt.close(fig)
    return True, out_path, f"Saved 5-task RGB camera overview -> {out_path}"


# ---------------------------------------------------------------------------
# Native Interactive MuJoCo 3D Viewer
# ---------------------------------------------------------------------------


def _gui_likely_available() -> bool:
    """Heuristic check for whether a native GUI window can be opened."""
    if sys.platform == "darwin":
        # On macOS, launch_passive requires mjpython & an interactive session (not SSH/sandbox)
        if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
            return False
        exe_name = Path(sys.executable).name.lower()
        return "mjpython" in exe_name and sys.stdout.isatty()
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    # Windows desktop
    return sys.stdout.isatty()


def run_interactive_viewer(
    env: Any,
    task_name: str,
    policy: str = "hold",
    steps: int = 0,
    seed: int = 0,
    fps: float = 30.0,
) -> tuple[bool, str]:
    """Launch MuJoCo native interactive passive viewer with live terminal telemetry."""
    import mujoco.viewer

    base = _get_base_env(env)
    init_arm = base.get_arm_state().copy()
    rng = np.random.default_rng(seed)
    cfg = getattr(base, "config", None)
    ctrl_hz = float(getattr(cfg, "control_hz", 30.0)) if cfg is not None else 30.0
    step_dt = 1.0 / max(fps, 1.0)

    print(
        f"[visualize] Launching native MuJoCo viewer for '{task_name}' "
        f"(policy={policy}, steps={'∞' if steps <= 0 else steps}, {ctrl_hz:.1f} Hz)..."
    )
    try:
        with mujoco.viewer.launch_passive(base.model, base.data) as viewer:
            step_idx = 0
            try:
                while viewer.is_running():
                    if steps > 0 and step_idx >= steps:
                        break
                    t0 = time.perf_counter()
                    act = _policy_action(policy, step_idx, init_arm, env.action_space, rng, ctrl_hz)
                    _, reward, terminated, truncated, _ = env.step(act)
                    viewer.sync()

                    eval_res = _safe_evaluate_task(env)
                    ncon = _count_active_contacts(base.model, base.data)
                    extra = _format_eval_details(eval_res)
                    extra_str = f" | {extra}" if extra else ""
                    status = (
                        f"\rstep={step_idx + 1:04d} | t={float(base.data.time):6.2f}s | "
                        f"progress={float(eval_res.get('progress', 0.0)):.2f} | "
                        f"success={bool(eval_res.get('success', False))} | "
                        f"reward={float(reward):+7.3f} | contacts={ncon:2d}{extra_str}   "
                    )
                    print(status, end="", flush=True)

                    step_idx += 1
                    if terminated or truncated:
                        print()
                        print(f"[visualize] Episode ended at step {step_idx} (terminated={terminated}, truncated={truncated}); resetting...")
                        env.reset(seed=seed + step_idx)
                        init_arm = base.get_arm_state().copy()

                    elapsed = time.perf_counter() - t0
                    sleep_s = step_dt - elapsed
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
            except KeyboardInterrupt:
                pass
            print()
        return True, "Interactive viewer closed cleanly."
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if sys.platform == "darwin" and "mjpython" in msg.lower():
            msg += (
                "\n  Tip (macOS): run with `.venv/bin/mjpython scripts/visualize_env.py "
                f"--task {short_task_slug(task_name)} --mode interactive`"
            )
        return False, msg


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-mode visualizer for the 5 ABC-130K bimanual YAM MuJoCo tasks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        help="Task canonical name, alias (bottles, lego_sorting, dishrack, mug_flip, sweep), or 'all'.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "interactive", "snapshot", "rgb"),
        default="auto",
        help="Visualization mode.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Shortcut to prefer interactive MuJoCo 3D viewer in `--mode auto`.",
    )
    parser.add_argument(
        "--policy",
        choices=("hold", "sine", "random"),
        default="hold",
        help="Action policy for stepping the environment.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of steps (default: 0/unlimited for interactive, 1 for snapshot/rgb).",
    )
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="Enable Bucket 1 + Bucket 2 domain randomization.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for environment reset and policy.",
    )
    parser.add_argument(
        "--reward-mode",
        choices=("dense", "sparse"),
        default="dense",
        help="Reward shaping mode passed to make_env().",
    )
    parser.add_argument(
        "--uncalibrated",
        action="store_true",
        help="Use uncalibrated raw XML physics instead of calibrated theta*.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image/video path (default: results/viz_<task>.png or results/all5_scenes_overview.png).",
    )
    parser.add_argument("--width", type=int, default=480, help="RGB camera tile width in pixels.")
    parser.add_argument("--height", type=int, default=360, help="RGB camera tile height in pixels.")
    parser.add_argument("--dpi", type=int, default=180, help="Output DPI for Matplotlib PNGs.")
    parser.add_argument("--fps", type=float, default=30.0, help="Target FPS for interactive / RGB rollout.")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic SHA-256 asset downloads if meshes are missing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    task_names, task_specs, make_env = _load_registry()
    calibrated = not args.uncalibrated
    auto_download = not args.no_download

    # ------------------------------------------------------------------
    # Gallery mode: `--task all`
    # ------------------------------------------------------------------
    if args.task.strip().lower() == "all":
        out_path = args.out if args.out is not None else Path("results/all5_scenes_overview.png")
        if args.mode == "interactive":
            print("[visualize] `--mode interactive` requires a single task; rendering 5-task snapshot gallery instead.")
            saved = render_all5_overview(
                out_path,
                randomize=args.randomize,
                seed=args.seed,
                calibrated=calibrated,
                auto_download_assets=auto_download,
                dpi=args.dpi,
            )
            print(f"[visualize] Saved 5-task overview gallery -> {saved}")
            return 0

        if args.mode == "rgb":
            ok, saved, msg = render_all5_rgb_overview(
                out_path,
                randomize=args.randomize,
                seed=args.seed,
                calibrated=calibrated,
                auto_download_assets=auto_download,
                width=args.width,
                height=args.height,
                dpi=args.dpi,
            )
            if ok:
                print(f"[visualize] {msg}")
                return 0
            print(f"[visualize] Offscreen OpenGL RGB renderer unavailable ({msg}); falling back to headless snapshot gallery.")

        saved = render_all5_overview(
            out_path,
            randomize=args.randomize,
            seed=args.seed,
            calibrated=calibrated,
            auto_download_assets=auto_download,
            dpi=args.dpi,
        )
        print(f"[visualize] Saved 5-task overview gallery -> {saved}")
        return 0

    # ------------------------------------------------------------------
    # Single-task mode
    # ------------------------------------------------------------------
    task_name = resolve_task_name(args.task, task_names, task_specs)
    slug = short_task_slug(task_name)
    out_path = args.out if args.out is not None else Path(f"results/viz_{slug}.png")

    env = make_env(
        task_name,
        randomize=args.randomize,
        reward_mode=args.reward_mode,
        calibrated=calibrated,
        auto_download_assets=auto_download,
    )
    try:
        env.reset(seed=args.seed)
        base = _get_base_env(env)
        cfg = getattr(base, "config", None)
        ctrl_hz = float(getattr(cfg, "control_hz", 30.0)) if cfg is not None else 30.0

        # Decide effective mode
        mode = args.mode
        if mode == "auto":
            if args.interactive or (_gui_likely_available() and args.out is None):
                mode = "interactive"
            else:
                mode = "rgb"

        if mode == "interactive":
            n_steps = 0 if args.steps is None else int(args.steps)
            ok, msg = run_interactive_viewer(
                env,
                task_name=task_name,
                policy=args.policy,
                steps=n_steps,
                seed=args.seed,
                fps=args.fps,
            )
            if ok:
                print(f"[visualize] {msg}")
                return 0
            print(f"[visualize] Interactive viewer unavailable: {msg}")
            if args.mode == "interactive":
                return 1
            print("[visualize] Falling back cleanly to RGB -> snapshot mode...")
            env.reset(seed=args.seed)
            mode = "rgb"

        if mode == "rgb":
            n_steps = 1 if args.steps is None else int(args.steps)
            ok, saved, msg = render_task_rgb(
                env,
                task_name=task_name,
                out_path=out_path,
                policy=args.policy,
                steps=n_steps,
                seed=args.seed,
                width=args.width,
                height=args.height,
                fps=args.fps,
                dpi=args.dpi,
            )
            if ok:
                print(f"[visualize] {msg}")
                return 0
            print(f"[visualize] Offscreen OpenGL RGB renderer unavailable ({msg}); falling back to headless snapshot mode.")
            env.reset(seed=args.seed)
            mode = "snapshot"

        # Snapshot mode (always succeeds, zero OpenGL required)
        n_steps = 1 if args.steps is None else int(args.steps)
        if n_steps > 1:
            init_arm = base.get_arm_state().copy()
            rng = np.random.default_rng(args.seed)
            for s in range(n_steps):
                act = _policy_action(args.policy, s, init_arm, env.action_space, rng, ctrl_hz)
                env.step(act)

        png_out = out_path if out_path.suffix.lower() == ".png" else out_path.with_suffix(".png")
        saved = render_task_snapshot(env, task_name=task_name, out_path=png_out, dpi=args.dpi)
        eval_res = _safe_evaluate_task(env)
        print(
            f"[visualize] Saved 2-panel snapshot ({task_name} | progress={float(eval_res.get('progress', 0.0)):.2f} "
            f"| success={bool(eval_res.get('success', False))}) -> {saved}"
        )
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
