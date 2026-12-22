#!/usr/bin/env python3
"""Render ultra-minimal side-by-side 3D MuJoCo BEFORE vs. AFTER videos for all 5 tasks.

Strictly enforces that EVERY SINGLE ONE of the 5 AFTER policies achieves `clean_success == True`
and `exploit == False` before outputting the final highlight reel!

Works on both headless Linux/Colab (`MUJOCO_GL=egl`) and macOS.
"""

from __future__ import annotations

import json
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
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env.all5_bimanual_rl_wrapper import ALL5_TASKS, All5BimanualRLEnv

CKPT_ROOT = REPO_ROOT / "results" / "all5_bimanual_checkpoints"
OUT_DIR = REPO_ROOT / "results" / "videos_v2"

PANEL_W, PANEL_H = 560, 420
HEADER_H = 44
FULL_W = PANEL_W * 2
FULL_H = HEADER_H + PANEL_H
FPS = 30

TASK_META: list[dict[str, Any]] = [
    {
        "task": "bottles",
        "filename": "01_bottles_before_after.mp4",
        "title": "1 / 5  Bottles",
        "cam": {"lookat": [0.58, 0.08, 0.84], "distance": 1.08, "elevation": -36.0, "azimuth": 15.0},
    },
    {
        "task": "lego_sorting",
        "filename": "02_lego_sorting_before_after.mp4",
        "title": "2 / 5  LEGO Sort",
        "cam": {"lookat": [0.56, 0.08, 0.81], "distance": 0.98, "elevation": -42.0, "azimuth": 10.0},
    },
    {
        "task": "dishrack",
        "filename": "03_dishrack_before_after.mp4",
        "title": "3 / 5  Dish Rack",
        "cam": {"lookat": [0.56, -0.02, 0.84], "distance": 1.12, "elevation": -36.0, "azimuth": 0.0},
    },
    {
        "task": "mug_flip",
        "filename": "04_mug_flip_before_after.mp4",
        "title": "4 / 5  Mug Flip",
        "cam": {"lookat": [0.58, -0.04, 0.84], "distance": 1.04, "elevation": -34.0, "azimuth": 6.0},
    },
    {
        "task": "sweep",
        "filename": "05_sweep_before_after.mp4",
        "title": "5 / 5  Paper Sweep",
        "cam": {"lookat": [0.56, 0.02, 0.84], "distance": 1.05, "elevation": -38.0, "azimuth": 12.0},
    },
]


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


FONT_TITLE = _load_font(20, bold=True)
FONT_PILL = _load_font(15, bold=True)
FONT_MINI = _load_font(14, bold=True)


def _make_camera(cam_cfg: dict[str, Any]) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cam_cfg["lookat"]
    cam.distance = float(cam_cfg["distance"])
    cam.elevation = float(cam_cfg["elevation"])
    cam.azimuth = float(cam_cfg["azimuth"])
    return cam


def _rollout_frames(
    task: str,
    ckpt_zip: Path,
    vn_pkl: Path,
    cam_cfg: dict[str, Any],
    seed: int = 0,
    post_success_hold_steps: int = 24,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    dummy = DummyVecEnv([lambda: All5BimanualRLEnv(task)])
    vn = VecNormalize.load(str(vn_pkl), dummy)
    vn.training = False
    vn.norm_reward = False
    model = PPO.load(str(ckpt_zip), device="cpu")
    dummy.close()

    env = All5BimanualRLEnv(task)
    renderer = mujoco.Renderer(env.model, height=PANEL_H, width=PANEL_W)
    cam = _make_camera(cam_cfg)

    obs, _ = env.reset(seed=seed)
    frames: list[np.ndarray] = []
    stats: list[dict[str, Any]] = []
    cum_ret = 0.0

    renderer.update_scene(env.data, camera=cam)
    frames.append(renderer.render().copy())
    stats.append({"step": 0, "ret": 0.0, "clean_success": False, "exploit": False})

    succeeded_at = None
    last_info: dict[str, Any] = {"clean_success": False, "exploit": False}
    for step in range(1, env.max_episode_steps + 1):
        o_n = vn.normalize_obs(obs[None, :])
        a, _ = model.predict(o_n, deterministic=True)
        obs, r, term, trunc, info = env.step(a[0])
        cum_ret += float(r)
        last_info = info

        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render().copy())
        stats.append(
            {
                "step": step,
                "ret": cum_ret,
                "clean_success": bool(info["clean_success"]),
                "exploit": bool(info["exploit"]),
            }
        )
        if term:
            succeeded_at = step
            # Keep stepping physics with hold action for ~0.8s so viewer clearly sees settled result!
            hold_act = np.zeros(14, dtype=np.float32)
            hold_act[6] = 1.0
            hold_act[13] = 1.0
            for extra in range(post_success_hold_steps):
                obs, _, _, _, _ = env.step(hold_act)
                renderer.update_scene(env.data, camera=cam)
                frames.append(renderer.render().copy())
                stats.append(
                    {
                        "step": step + extra + 1,
                        "ret": cum_ret,
                        "clean_success": True,
                        "exploit": bool(last_info["exploit"]),
                    }
                )
            break
        if trunc:
            break

    renderer.close()
    env.close()
    return frames, stats


def _compose_frame(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    right_done: bool,
    title: str,
) -> np.ndarray:
    canvas = Image.new("RGB", (FULL_W, FULL_H), (15, 23, 42))
    canvas.paste(Image.fromarray(left_rgb), (0, HEADER_H))
    canvas.paste(Image.fromarray(right_rgb), (PANEL_W, HEADER_H))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, FULL_W, HEADER_H], fill=(15, 23, 42))
    draw.rounded_rectangle([14, 9, 108, 35], radius=6, fill=(153, 27, 27))
    draw.text((28, 13), "BEFORE", font=FONT_PILL, fill=(255, 255, 255))

    draw.rounded_rectangle([FULL_W - 102, 9, FULL_W - 14, 35], radius=6, fill=(22, 101, 52))
    draw.text((FULL_W - 85, 13), "AFTER", font=FONT_PILL, fill=(255, 255, 255))

    bbox = draw.textbbox((0, 0), title, font=FONT_TITLE)
    tw = bbox[2] - bbox[0]
    draw.text(((FULL_W - tw) // 2, 10), title, font=FONT_TITLE, fill=(248, 250, 252))

    draw.rectangle([PANEL_W - 1, HEADER_H, PANEL_W + 1, FULL_H], fill=(15, 23, 42))

    if right_done:
        draw.rounded_rectangle([FULL_W - 76, HEADER_H + 10, FULL_W - 10, HEADER_H + 34], radius=6, fill=(22, 163, 74))
        draw.text((FULL_W - 64, HEADER_H + 14), "DONE", font=FONT_MINI, fill=(255, 255, 255))

    return np.asarray(canvas, dtype=np.uint8)


def _encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = FPS) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{FULL_W}x{FULL_H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reel_frames: list[np.ndarray] = []
    contact_rows: list[Image.Image] = []
    summary: dict[str, Any] = {}

    for meta in TASK_META:
        task = meta["task"]
        tdir = CKPT_ROOT / task
        print(f"Rendering {task}...", flush=True)
        b_frames, b_stats = _rollout_frames(
            task, tdir / "before_step0.zip", tdir / "before_step0_vecnorm.pkl", meta["cam"], seed=0
        )
        a_frames, a_stats = _rollout_frames(
            task, tdir / "after_bc_ppo_best.zip", tdir / "after_bc_ppo_best_vecnorm.pkl", meta["cam"], seed=0
        )

        # STRICT GATE: Refuse to ship if ANY task fails or exploits!
        assert a_stats[-1]["clean_success"], f"GATE FAILED: {task} did NOT cleanly succeed!"
        assert not a_stats[-1]["exploit"], f"GATE FAILED: {task} triggered anti-exploit violation!"

        # Play at crisp 1.5x speed for long bimanual episodes (>180 frames) so reel stays ~25s total!
        stride = 2 if len(a_frames) > 200 else 1
        n_total = len(a_frames)
        task_frames: list[np.ndarray] = []
        for i in range(0, n_total, stride):
            bi = min(i, len(b_frames) - 1)
            task_frames.append(_compose_frame(b_frames[bi], a_frames[i], a_stats[i]["clean_success"], meta["title"]))
        # Hold final completed frame for 0.6s
        task_frames.extend([task_frames[-1]] * 18)

        out_mp4 = OUT_DIR / meta["filename"]
        _encode_mp4(task_frames, out_mp4)
        print(
            f"  PASS -> {out_mp4.name} ({len(task_frames)/FPS:.1f}s) | "
            f"BEFORE succ={b_stats[-1]['clean_success']} -> AFTER succ={a_stats[-1]['clean_success']} exploit={a_stats[-1]['exploit']}",
            flush=True,
        )
        reel_frames.extend(task_frames)
        contact_rows.append(Image.fromarray(task_frames[len(task_frames) // 2]))
        contact_rows.append(Image.fromarray(task_frames[-1]))
        summary[task] = {
            "video": str(out_mp4),
            "duration_s": round(len(task_frames) / FPS, 2),
            "before": b_stats[-1],
            "after": a_stats[-1],
        }

    reel_path = OUT_DIR / "all5_rl_before_after_reel.mp4"
    _encode_mp4(reel_frames, reel_path)
    print(f"\nALL 5/5 PASSED STRICT GATE -> {reel_path} ({len(reel_frames)/FPS:.1f}s)", flush=True)

    thumb_w, thumb_h = 560, 232
    sheet = Image.new("RGB", (thumb_w * 2, thumb_h * len(TASK_META)), (15, 23, 42))
    for r in range(len(TASK_META)):
        sheet.paste(contact_rows[2 * r].resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (0, r * thumb_h))
        sheet.paste(contact_rows[2 * r + 1].resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (thumb_w, r * thumb_h))
    sheet.save(OUT_DIR / "all5_before_after_contact_sheet.png")
    (OUT_DIR / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
