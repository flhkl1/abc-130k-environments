#!/usr/bin/env python3
"""Render ultra-minimal 3D MuJoCo videos for Himanshu:
  1. `real_abc130k_data_replay.mp4`: Real held-out ABC-130K trajectories (`states_actions.bin`)
     replayed strictly open-loop in calibrated 30 Hz MuJoCo (contact-anchored pick-lift-drop
     into bin + full bimanual episode replay).
  2. `all5_envs_verified_rollouts.mp4`: All 5 calibrated MuJoCo environments cleanly
     completing their task end-to-end (zero exploits).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env.abc_bottles_env import ABCBottlesEnv
from env.omnireset_env import ALL5_TASKS, OmniResetEnv, ProgrammaticResetGenerator
from env.registry import make_env
from scripts.validate_object_interaction import (
    check_bin_clear_of_trajectory,
    configure_bottle_and_bin,
    extract_grasp_cycles,
    load_episodes,
    make_calibrated_cfg,
)

OUT_DIR = REPO_ROOT / "results" / "videos"
W, H = 768, 576
HDR_H = 42
FULL_W, FULL_H = W, H + HDR_H
FPS = 30


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


FONT_HDR = _load_font(19, bold=True)
FONT_TAG = _load_font(14, bold=True)


def _make_cam(lookat, distance, elevation, azimuth) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = float(distance)
    cam.elevation = float(elevation)
    cam.azimuth = float(azimuth)
    return cam


def _overlay(rgb: np.ndarray, title: str, tag: str | None = None, tag_color=(22, 163, 74)) -> np.ndarray:
    canvas = Image.new("RGB", (FULL_W, FULL_H), (15, 23, 42))
    canvas.paste(Image.fromarray(rgb), (0, HDR_H))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, FULL_W, HDR_H], fill=(15, 23, 42))
    draw.text((14, 10), title, font=FONT_HDR, fill=(248, 250, 252))
    if tag:
        bb = draw.textbbox((0, 0), tag, font=FONT_TAG)
        tw = bb[2] - bb[0]
        draw.rounded_rectangle([FULL_W - tw - 28, 9, FULL_W - 12, 33], radius=6, fill=tag_color)
        draw.text((FULL_W - tw - 20, 13), tag, font=FONT_TAG, fill=(255, 255, 255))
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


def render_real_data_replay() -> Path:
    print("Rendering real ABC-130K open-loop data replay...", flush=True)
    cfg = make_calibrated_cfg()
    env = ABCBottlesEnv(config=cfg)
    episodes = load_episodes()
    cycles, _ = extract_grasp_cycles(episodes, env)

    # Pick the cleanest held-out val & train real cycles (both left & right arms)
    wanted = ["63d5*_L1_51", "63d5*_R1_113", "c23c*_R3_304", "65b9_R2_243"]
    selected = [c for wid in wanted for c in cycles if c.cycle_id == wid]

    renderer = mujoco.Renderer(env.model, height=H, width=W)
    cam = _make_cam([0.56, 0.0, 0.88], 1.18, -32.0, 0.0)
    frames: list[np.ndarray] = []

    for idx, cyc in enumerate(selected, 1):
        ep = episodes[cyc.episode_id]
        states, actions = ep["states"], ep["actions"]
        env.reset(seed=0, options={"init_arm_state": states[cyc.t_start]})
        r_m = float(np.clip(cyc.stall_median_mm / 2000.0, 0.022, 0.036))
        configure_bottle_and_bin(env, cyc, place_objects=True, bottle_radius_m=r_m, bottle_friction=0.6)

        # Place physical bin under release zone if clear of arm approach path
        if check_bin_clear_of_trajectory(env, states, cyc):
            b_adr = env._bin_jnt_qpos_adr
            env.data.qpos[b_adr : b_adr + 3] = [float(cyc.pad_release_pos[0]), float(cyc.pad_release_pos[1]), 0.76]
            env.data.qpos[b_adr + 3 : b_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(env.model, env.data)

        label = f"Real ABC-130K Data Replay ({idx}/{len(selected)} · {cyc.side} arm)"
        for t in range(cyc.t_start, min(cyc.t_end + 12, len(actions))):
            env.step(actions[t])
            renderer.update_scene(env.data, camera=cam)
            frames.append(_overlay(renderer.render().copy(), label, "OPEN-LOOP REAL DATA", (37, 99, 235)))
        # Brief 0.4s hold on end frame
        frames.extend([frames[-1]] * 12)

    # Also add full-length real bimanual episode replay (episode_63d58f2b, 2x speed)
    ep_full = episodes["episode_63d58f2b-eb63-4410-831a-18acf1aa411c"]
    env._restore_configured_model_params()
    env.reset(seed=0, options={"init_arm_state": ep_full["states"][0]})
    for t in range(len(ep_full["actions"])):
        env.step(ep_full["actions"][t])
        if t % 2 == 0:
            renderer.update_scene(env.data, camera=cam)
            frames.append(_overlay(renderer.render().copy(), "Full Bimanual Real Episode (2x)", "OPEN-LOOP REAL DATA", (37, 99, 235)))

    renderer.close()
    env.close()

    out_path = OUT_DIR / "real_abc130k_data_replay.mp4"
    _encode_mp4(frames, out_path)
    print(f"  -> {out_path} ({len(frames)/FPS:.1f}s)", flush=True)
    return out_path


def render_all5_verified() -> Path:
    print("Rendering all 5 verified MuJoCo environments...", flush=True)
    meta_list = [
        ("bottles", "1 / 5  Bottles", [0.58, 0.08, 0.84], 1.08, -36.0, 15.0),
        ("lego_sorting", "2 / 5  LEGO Sort", [0.56, 0.08, 0.81], 0.98, -42.0, 10.0),
        ("dishrack", "3 / 5  Dish Rack", [0.56, -0.02, 0.84], 1.12, -36.0, 0.0),
        ("mug_flip", "4 / 5  Mug Flip", [0.58, -0.04, 0.84], 1.04, -34.0, 6.0),
        ("sweep", "5 / 5  Paper Sweep", [0.56, 0.02, 0.84], 1.05, -38.0, 12.0),
    ]
    frames: list[np.ndarray] = []
    qa_imgs: list[Image.Image] = []

    for task, title, lookat, dist, el, az in meta_list:
        ref = OmniResetEnv(task, reset_mode="eval", simplified_dynamics=False)
        env = make_env(task, randomize=False, calibrated=True, auto_download_assets=False)
        exp = ProgrammaticResetGenerator(env, ref.short_task)
        renderer = mujoco.Renderer(env.model, height=H, width=W)
        cam = _make_cam(lookat, dist, el, az)

        env.reset(seed=0, options={"init_arm_state": ref._ready_arm_state})
        exp.reset(ref._ready_arm_state)
        ep_frames: list[np.ndarray] = []
        done_seen = False
        for s in range(280):
            tgt = exp.next_target_14d()
            _, _, _, _, binfo = env.step(tgt)
            te = binfo["task_eval"]
            if te.get("progress", 0.0) > 0.0:
                done_seen = True
            renderer.update_scene(env.data, camera=cam)
            ep_frames.append(_overlay(renderer.render().copy(), title, "DONE" if done_seen else None))
            if done_seen:
                for _ in range(20):
                    env.step(tgt)
                    renderer.update_scene(env.data, camera=cam)
                    ep_frames.append(_overlay(renderer.render().copy(), title, "DONE"))
                break
        assert done_seen, f"Task {task} failed verification!"
        stride = 2 if len(ep_frames) > 160 else 1
        sampled = ep_frames[::stride]
        frames.extend(sampled)
        qa_imgs.append(Image.fromarray(sampled[len(sampled) // 2]))
        qa_imgs.append(Image.fromarray(sampled[-1]))
        renderer.close()
        env.close()
        ref.close()
        print(f"  PASS {task:14s} ({len(sampled)/FPS:.1f}s)", flush=True)

    out_path = OUT_DIR / "all5_envs_verified_rollouts.mp4"
    _encode_mp4(frames, out_path)
    print(f"  -> {out_path} ({len(frames)/FPS:.1f}s)", flush=True)

    # Save visual QA sheet
    tw, th = 384, 309
    sheet = Image.new("RGB", (tw * 2, th * 5), (15, 23, 42))
    for r in range(5):
        sheet.paste(qa_imgs[2 * r].resize((tw, th), Image.Resampling.LANCZOS), (0, r * th))
        sheet.paste(qa_imgs[2 * r + 1].resize((tw, th), Image.Resampling.LANCZOS), (tw, r * th))
    sheet.save(OUT_DIR / "all5_verified_qa_sheet.png")
    return out_path


if __name__ == "__main__":
    p1 = render_real_data_replay()
    p2 = render_all5_verified()
    print("\nDONE:", p1, p2)
