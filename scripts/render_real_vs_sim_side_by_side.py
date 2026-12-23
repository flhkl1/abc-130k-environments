#!/usr/bin/env python3
"""Render 1:1 frame-synchronized REAL ABC-130K vs. Calibrated MuJoCo SIM side-by-side video.

Reads the real `combined_camera-images-rgb.mp4` (`top` camera crop = top 224x224 tile)
and replays the exact recorded `actions[t]` strictly OPEN-LOOP in our Gate-1 calibrated
30.00 Hz MuJoCo simulator rendered from the matching `top` camera.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env.abc_bottles_env import ABCBottlesEnv, TABLE_SURFACE_Z
from scripts.validate_object_interaction import (
    axis_to_lying_bottle_quat,
    check_bin_clear_of_trajectory,
    configure_bottle_and_bin,
    extract_grasp_cycles,
    load_episodes,
    make_calibrated_cfg,
)

PREVIEW_ROOT = Path(
    "/Users/jack/.gemini/antigravity-cli/brain/7baec680-f98e-4504-aa1b-115a26ebf7f1/scratch/bottles_preview"
)
OUT_DIR = REPO_ROOT / "results" / "videos"

TILE = 448
HDR_H = 44
FULL_W = TILE * 2
FULL_H = TILE + HDR_H
FPS = 30


def _load_font(size: int, bold: bool = False):
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


FONT_TITLE = _load_font(19, bold=True)
FONT_PILL = _load_font(14, bold=True)


def _decode_top_camera_frames(mp4_path: Path) -> list[np.ndarray]:
    """Decode `combined_camera-images-rgb.mp4` (224x672) and return top 224x224 RGB frames."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-vf", "crop=224:224:0:0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = 224 * 224 * 3
    n_frames = len(raw) // frame_bytes
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, 224, 224, 3)
    return [arr[i].copy() for i in range(n_frames)]


def _compose(real_rgb_224: np.ndarray, sim_rgb: np.ndarray, title: str) -> np.ndarray:
    canvas = Image.new("RGB", (FULL_W, FULL_H), (15, 23, 42))
    real_up = Image.fromarray(real_rgb_224).resize((TILE, TILE), Image.Resampling.LANCZOS)
    sim_im = Image.fromarray(sim_rgb).resize((TILE, TILE), Image.Resampling.LANCZOS)
    canvas.paste(real_up, (0, HDR_H))
    canvas.paste(sim_im, (TILE, HDR_H))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, FULL_W, HDR_H], fill=(15, 23, 42))
    draw.rounded_rectangle([12, 9, 136, 35], radius=6, fill=(37, 99, 235))
    draw.text((22, 13), "REAL DEMO", font=FONT_PILL, fill=(255, 255, 255))

    draw.rounded_rectangle([FULL_W - 142, 9, FULL_W - 12, 35], radius=6, fill=(22, 101, 52))
    draw.text((FULL_W - 132, 13), "SIM REPLAY", font=FONT_PILL, fill=(255, 255, 255))

    bb = draw.textbbox((0, 0), title, font=FONT_TITLE)
    tw = bb[2] - bb[0]
    draw.text(((FULL_W - tw) // 2, 11), title, font=FONT_TITLE, fill=(248, 250, 252))
    draw.rectangle([TILE - 1, HDR_H, TILE + 1, FULL_H], fill=(15, 23, 42))
    return np.asarray(canvas, dtype=np.uint8)


def _encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = FPS) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{FULL_W}x{FULL_H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-400:]}")


def main() -> None:
    cfg = make_calibrated_cfg()
    env = ABCBottlesEnv(config=cfg)
    episodes = load_episodes()
    cycles, _ = extract_grasp_cycles(episodes, env)
    renderer = mujoco.Renderer(env.model, height=TILE, width=TILE)

    frames_out: list[np.ndarray] = []

    # 1. Full held-out validation episode `episode_63d58f2b` with bottles placed at its 4 reconstructed real spots!
    ep_id = "episode_63d58f2b-eb63-4410-831a-18acf1aa411c"
    mp4_path = PREVIEW_ROOT / "val" / ep_id / "combined_camera-images-rgb.mp4"
    real_frames = _decode_top_camera_frames(mp4_path)
    ep = episodes[ep_id]
    states, actions = ep["states"], ep["actions"]
    ep_cycles = [c for c in cycles if c.episode_id == ep_id]

    print(f"Rendering full real-vs-sim episode {ep_id} ({len(real_frames)} frames, {len(ep_cycles)} cycles)...", flush=True)
    env._restore_configured_model_params()
    env.reset(seed=0, options={"init_arm_state": states[0]})

    # Place the 4 sim bottles at the first 4 real grasp spots & bin at median release XY
    rel_xys = np.array([c.pad_release_pos[:2] for c in ep_cycles])
    bin_xy = np.median(rel_xys, axis=0)
    bin_adr = env._bin_jnt_qpos_adr
    env.data.qpos[bin_adr : bin_adr + 3] = [float(bin_xy[0]), float(bin_xy[1]), 0.76]
    env.data.qpos[bin_adr + 3 : bin_adr + 7] = [1.0, 0.0, 0.0, 0.0]

    # Pick non-overlapping real grasp spots for the 4 bottles
    chosen_cycles = []
    for c in sorted(ep_cycles, key=lambda x: x.t_grasp):
        if len(chosen_cycles) >= 4:
            break
        if all(np.linalg.norm(c.pad_grasp_pos[:2] - prev.pad_grasp_pos[:2]) > 0.055 for prev in chosen_cycles):
            chosen_cycles.append(c)
    for b_idx, bname in enumerate(("bottle_1", "bottle_2", "bottle_3", "bottle_4")):
        adr = env._bottle_jnt_qpos_adr[bname]
        if b_idx < len(chosen_cycles):
            c = chosen_cycles[b_idx]
            r_m = float(np.clip(c.stall_median_mm / 2000.0, 0.022, 0.033))
            gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, f"b{b_idx+1}_body")
            if gid >= 0:
                env.model.geom_size[gid, 0] = r_m
            env.data.qpos[adr : adr + 3] = [float(c.pad_grasp_pos[0]), float(c.pad_grasp_pos[1]), TABLE_SURFACE_Z + r_m + 0.001]
            env.data.qpos[adr + 3 : adr + 7] = axis_to_lying_bottle_quat(c.bottle_axis_xy)
        else:
            env.data.qpos[adr : adr + 3] = [0.40, 2.0, 0.78]
    env.data.qvel[:] = 0.0
    mujoco.mj_setConst(env.model, env._fk_data)
    mujoco.mj_forward(env.model, env.data)

    n_steps = min(len(real_frames), len(actions))
    for t in range(n_steps):
        renderer.update_scene(env.data, camera="top")
        sim_rgb = renderer.render().copy()
        frames_out.append(_compose(real_frames[t], sim_rgb, "Held-Out Val Episode 1 (1x Real-Time)"))
        env.step(actions[t])
    frames_out.extend([frames_out[-1]] * 12)

    # 2. Second held-out validation episode `episode_c23c6368` (345 frames = 11.5s)!
    ep2_id = "episode_c23c6368-ca82-4a91-babc-6a0ed7650ff9"
    mp4_path2 = PREVIEW_ROOT / "val" / ep2_id / "combined_camera-images-rgb.mp4"
    real_frames2 = _decode_top_camera_frames(mp4_path2)
    ep2 = episodes[ep2_id]
    states2, actions2 = ep2["states"], ep2["actions"]
    ep2_cycles = [c for c in cycles if c.episode_id == ep2_id]

    print(f"Rendering full real-vs-sim episode {ep2_id} ({len(real_frames2)} frames, {len(ep2_cycles)} cycles)...", flush=True)
    env._restore_configured_model_params()
    env.reset(seed=0, options={"init_arm_state": states2[0]})
    if ep2_cycles:
        bin_xy2 = np.median([c.pad_release_pos[:2] for c in ep2_cycles], axis=0)
        env.data.qpos[bin_adr : bin_adr + 3] = [float(bin_xy2[0]), float(bin_xy2[1]), 0.76]
        env.data.qpos[bin_adr + 3 : bin_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    chosen2 = []
    for c in sorted(ep2_cycles, key=lambda x: x.t_grasp):
        if len(chosen2) >= 4:
            break
        if all(np.linalg.norm(c.pad_grasp_pos[:2] - prev.pad_grasp_pos[:2]) > 0.055 for prev in chosen2):
            chosen2.append(c)
    for b_idx, bname in enumerate(("bottle_1", "bottle_2", "bottle_3", "bottle_4")):
        adr = env._bottle_jnt_qpos_adr[bname]
        if b_idx < len(chosen2):
            c = chosen2[b_idx]
            r_m = float(np.clip(c.stall_median_mm / 2000.0, 0.022, 0.033))
            gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, f"b{b_idx+1}_body")
            if gid >= 0:
                env.model.geom_size[gid, 0] = r_m
            env.data.qpos[adr : adr + 3] = [float(c.pad_grasp_pos[0]), float(c.pad_grasp_pos[1]), TABLE_SURFACE_Z + r_m + 0.001]
            env.data.qpos[adr + 3 : adr + 7] = axis_to_lying_bottle_quat(c.bottle_axis_xy)
        else:
            env.data.qpos[adr : adr + 3] = [0.40, 2.0, 0.78]
    env.data.qvel[:] = 0.0
    mujoco.mj_setConst(env.model, env._fk_data)
    mujoco.mj_forward(env.model, env.data)

    n_steps2 = min(len(real_frames2), len(actions2))
    for t in range(n_steps2):
        renderer.update_scene(env.data, camera="top")
        sim_rgb = renderer.render().copy()
        frames_out.append(_compose(real_frames2[t], sim_rgb, "Held-Out Val Episode 2 (1x Real-Time)"))
        env.step(actions2[t])

    renderer.close()
    env.close()

    out_path = OUT_DIR / "real_vs_sim_side_by_side.mp4"
    _encode_mp4(frames_out, out_path)
    print(f"DONE -> {out_path} ({len(frames_out)/FPS:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
